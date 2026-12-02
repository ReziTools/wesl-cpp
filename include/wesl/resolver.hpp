// Module resolution: the Resolver interface and its implementations.
// Ported from wesl-rs crates/wesl/src/resolver.rs.
#pragma once

#include <algorithm>
#include <expected>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "wesl/error.hpp"   // for ResolveError
#include "wesl/syntax.hpp"  // for ModulePath, PathOrigin

namespace wesl {

/// A ResolveError signalling that a resolver does not support filesystem
/// paths. The C++ ResolveError has no dedicated variant for this (unlike
/// Rust's `FilesystemNotSupported`), so it is reported as an I/O error.
[[nodiscard]] inline auto filesystem_not_supported() -> ResolveError {
	return ResolveError{.kind = ResolveError::Kind::Io,
	                    .path = "the resolver does not support file system paths",
	                    .context = ""};
}

/// Whether a module path origin refers to the virtual `constants` package,
/// either directly (`constants::...`) or as a sub-dependency
/// (`some_pkg/constants::...`).
[[nodiscard]] inline auto is_constants_origin(PathOrigin const &origin)
    -> bool {
	auto const *pkg = std::get_if<PackageOrigin>(&origin);
	if (pkg == nullptr) {
		return false;
	}
	std::string const &name = pkg->package;
	return name == "constants" || name.ends_with("/constants");
}

/// Strict-weak-ordering comparator for ModulePath, so it can be used as a
/// key in ordered associative containers (mirrors Rust's `derive(Ord)`:
/// origin variant first, then origin payload, then components).
struct ModulePathLess {
	auto operator()(ModulePath const &a, ModulePath const &b) const -> bool {
		if (a.origin.index() != b.origin.index()) {
			return a.origin.index() < b.origin.index();
		}
		if (auto const *pa = std::get_if<PackageOrigin>(&a.origin)) {
			auto const *pb = std::get_if<PackageOrigin>(&b.origin);
			if (pa->package != pb->package) {
				return pa->package < pb->package;
			}
		} else if (auto const *ra = std::get_if<RelativeOrigin>(&a.origin)) {
			auto const *rb = std::get_if<RelativeOrigin>(&b.origin);
			if (ra->levels != rb->levels) {
				return ra->levels < rb->levels;
			}
		}
		return a.components < b.components;
	}
};

/// A Resolver implements the module resolution algorithm: it returns the
/// module source associated with a module path.
///
/// Typically, implementations only override `resolve_source`; the other
/// hooks have defaults.
///
/// Calls to Resolver functions must respect these preconditions:
/// * the import path must not be relative.
struct Resolver {
	Resolver() = default;
	Resolver(Resolver const &) = default;
	Resolver &operator=(Resolver const &) = default;
	Resolver(Resolver &&) = default;
	Resolver &operator=(Resolver &&) = default;
	virtual ~Resolver() = default;

	/// Try to resolve a source file identified by a module path.
	[[nodiscard]] virtual auto resolve_source(ModulePath const &path) const
	    -> std::expected<std::string, ResolveError> = 0;

	/// Get the display name of the module path. Optional.
	[[nodiscard]] virtual auto display_name(ModulePath const & /*path*/) const
	    -> std::optional<std::string> {
		return std::nullopt;
	}

	/// Get the filesystem path of the module path. Optional.
	[[nodiscard]] virtual auto fs_path(ModulePath const & /*path*/) const
	    -> std::expected<std::filesystem::path, ResolveError> {
		return std::unexpected(filesystem_not_supported());
	}

	/// Get the module path of a filesystem path. Optional.
	[[nodiscard]] virtual auto module_path(
	    std::filesystem::path const & /*fs_path*/) const
	    -> std::expected<ModulePath, ResolveError> {
		return std::unexpected(filesystem_not_supported());
	}

	/// Get the canonical form of a module path.
	[[nodiscard]] virtual auto canonical_path(ModulePath const &path) const
	    -> ModulePath {
		return path;
	}
};

/// A resolver that never resolves anything.
///
/// Returns `ModuleNotFound` when calling `resolve_source`.
class NoResolver : public Resolver {
 public:
	[[nodiscard]] auto resolve_source(ModulePath const &path) const
	    -> std::expected<std::string, ResolveError> override {
		return std::unexpected(ResolveError{
		    .kind = ResolveError::Kind::ModuleNotFound,
		    .path = to_string(path),
		    .context = "no module resolver, imports are effectively disabled "
		               "here"});
	}
};

/// A resolver that looks for files in the filesystem.
///
/// It simply translates module paths to file paths: the components of a
/// `package::` path map to directories under the package root, the last
/// component maps to `<seg>.wesl` (falling back to `<seg>.wgsl`), and the
/// root module maps to `package.wesl` (or `package.wgsl`) in the root.
class FileResolver : public Resolver {
 public:
	/// Default package root directory, matching the Rust `Default` impl.
	FileResolver() : FileResolver("./shaders") { }

	/// Create a new resolver.
	///
	/// `pkg_root_dir` is the package root directory which `package::` paths
	/// refer to.
	explicit FileResolver(std::filesystem::path pkg_root_dir)
	    : pkg_root_dir_(std::move(pkg_root_dir)) { }

	/// Set the package root directory which `package::` paths refer to.
	void set_root(std::filesystem::path pkg_root_dir) {
		pkg_root_dir_ = std::move(pkg_root_dir);
	}

	/// Look for files that end with a different extension. Default: "wesl".
	void set_extension(std::string extension) {
		extension_ = std::move(extension);
	}

	/// The configured package root directory.
	[[nodiscard]] auto root() const -> std::filesystem::path const & {
		return pkg_root_dir_;
	}

	/// Translate a module path to a filesystem path, preferring the
	/// configured extension (`.wesl`) and falling back to `.wgsl`.
	[[nodiscard]] auto file_path(ModulePath const &path) const
	    -> std::expected<std::filesystem::path, ResolveError> {
		if (std::holds_alternative<PackageOrigin>(path.origin)) {
			return std::unexpected(ResolveError{
			    .kind = ResolveError::Kind::ModuleNotFound,
			    .path = to_string(path),
			    .context = "this is an external package import, not a file "
			               "import. Use `package::` or `super::` for file "
			               "imports."});
		}
		std::filesystem::path fs_path = pkg_root_dir_;
		for (auto const &component : path.components) {
			fs_path /= component;
		}
		if (path.is_root()) {
			// the root module path (package) corresponds to the special file
			// `package.wesl` in the root directory.
			fs_path /= "package";
		}
		fs_path.replace_extension(extension_);
		std::error_code ec;
		if (std::filesystem::exists(fs_path, ec)) {
			return fs_path;
		}
		auto wgsl_fs_path = fs_path;
		wgsl_fs_path.replace_extension("wgsl");
		if (std::filesystem::exists(wgsl_fs_path, ec)) {
			return wgsl_fs_path;
		}
		return std::unexpected(
		    ResolveError{.kind = ResolveError::Kind::FileNotFound,
				             .path = fs_path.generic_string(),
				             .context = "physical file"});
	}

	[[nodiscard]] auto resolve_source(ModulePath const &path) const
	    -> std::expected<std::string, ResolveError> override {
		auto fs_path = file_path(path);
		if (!fs_path) {
			return std::unexpected(fs_path.error());
		}
		std::ifstream const in(*fs_path, std::ios::binary);
		if (!in) {
			return std::unexpected(
			    ResolveError{.kind = ResolveError::Kind::FileNotFound,
					             .path = fs_path->generic_string(),
					             .context = "physical file"});
		}
		std::ostringstream contents;
		contents << in.rdbuf();
		return contents.str();
	}

	[[nodiscard]] auto display_name(ModulePath const &path) const
	    -> std::optional<std::string> override {
		auto fs_path = file_path(path);
		if (!fs_path) {
			return std::nullopt;
		}
		return fs_path->generic_string();
	}

	[[nodiscard]] auto fs_path(ModulePath const &path) const
	    -> std::expected<std::filesystem::path, ResolveError> override {
		return file_path(path);
	}

	[[nodiscard]] auto module_path(std::filesystem::path const &path) const
	    -> std::expected<ModulePath, ResolveError> override {
		std::error_code ec;
		auto const abs_root = std::filesystem::absolute(pkg_root_dir_, ec);
		if (ec) {
			return std::unexpected(ResolveError{
			    .kind = ResolveError::Kind::Io, .path = ec.message(), .context = ""});
		}
		auto const abs_path = std::filesystem::absolute(path, ec);
		if (ec) {
			return std::unexpected(ResolveError{
			    .kind = ResolveError::Kind::Io, .path = ec.message(), .context = ""});
		}
		auto const rel_path = abs_path.lexically_relative(abs_root);
		if (!rel_path.empty() && *rel_path.begin() == std::filesystem::path("..")) {
			return std::unexpected(
			    ResolveError{.kind = ResolveError::Kind::FileEscapesRoot,
					             .path = abs_path.generic_string(),
					             .context = abs_root.generic_string()});
		}
		if (rel_path.empty() || rel_path == std::filesystem::path(".")) {
			return ModulePath::new_root();
		}
		try {
			return ModulePath::from_path(rel_path.generic_string());
		} catch (std::exception const &e) {
			return std::unexpected(ResolveError{
			    .kind = ResolveError::Kind::Io, .path = e.what(), .context = ""});
		}
	}

 private:
	std::filesystem::path pkg_root_dir_;
	std::string extension_ = "wesl";
};

/// A resolver that resolves in-memory modules added with `add_module`.
///
/// Use-cases are platforms that lack a filesystem (e.g. WASM), tests or
/// runtime-generated files.
class VirtualResolver : public Resolver {
 public:
	VirtualResolver() = default;

	/// Resolve imports of `path` with the given WESL source string.
	///
	/// The path must not be relative.
	void add_module(ModulePath path, std::string source) {
		files_[std::move(path)] = std::move(source);
	}

	/// Get a module registered with `add_module`.
	[[nodiscard]] auto get_module(ModulePath const &path) const
	    -> std::expected<std::string, ResolveError> {
		auto const it = files_.find(path);
		if (it == files_.end()) {
			return std::unexpected(
			    ResolveError{.kind = ResolveError::Kind::ModuleNotFound,
					             .path = to_string(path),
					             .context = "virtual module"});
		}
		return it->second;
	}

	/// All registered modules, sorted by module path.
	[[nodiscard]] auto modules() const
	    -> std::vector<std::pair<ModulePath, std::string const *>> {
		std::vector<std::pair<ModulePath, std::string const *>> result;
		result.reserve(files_.size());
		for (auto const &[path, source] : files_) {
			result.emplace_back(path, &source);
		}
		return result;
	}

	[[nodiscard]] auto resolve_source(ModulePath const &path) const
	    -> std::expected<std::string, ResolveError> override {
		return get_module(path);
	}

 private:
	std::map<ModulePath, std::string, ModulePathLess> files_;
};

/// A resolver that can dispatch imports to several sub-resolvers based on
/// the import path prefix. Mount sub-resolvers with `mount_resolver`; the
/// longest matching prefix wins, and a fallback resolver handles paths that
/// match no mount point.
class Router : public Resolver {
 public:
	Router() = default;

	/// Mount a resolver at a given path prefix.
	///
	/// All import paths starting with `prefix` will be dispatched to the
	/// resolver with the suffix of the path. The prefix path must have an
	/// `Absolute` or `Package` origin and the suffix path will be given an
	/// `Absolute` origin.
	///
	/// If none of the prefixes match, the fallback resolver will be used.
	void mount_resolver(ModulePath prefix, std::unique_ptr<Resolver> resolver) {
		check_prefix(prefix);
		mount_points_.emplace_back(std::move(prefix), std::move(resolver));
	}

	/// Convenience overload taking a resolver by value.
	template <typename R>
	  requires std::is_base_of_v<Resolver, R>
	void mount_resolver(ModulePath prefix, R resolver) {
		mount_resolver(std::move(prefix), std::make_unique<R>(std::move(resolver)));
	}

	/// Mount a fallback resolver that is used when no other prefix matches.
	void mount_fallback_resolver(std::unique_ptr<Resolver> resolver) {
		fallback_ = std::move(resolver);
	}

	/// Convenience overload taking a resolver by value.
	template <typename R>
	  requires std::is_base_of_v<Resolver, R>
	void mount_fallback_resolver(R resolver) {
		fallback_ = std::make_unique<R>(std::move(resolver));
	}

	/// Dispatch resolution of a module path to a sub-resolver: returns the
	/// sub-resolver and the path in that resolver's namespace.
	[[nodiscard]] auto route(ModulePath const &path) const
	    -> std::expected<std::pair<Resolver const *, ModulePath>, ResolveError> {
		Resolver const *best_resolver = nullptr;
		ModulePath const *best_prefix = nullptr;
		for (auto const &[prefix, resolver] : mount_points_) {
			if (path.starts_with(prefix) &&
			    (best_prefix == nullptr ||
			     prefix.components.size() >= best_prefix->components.size())) {
				best_resolver = resolver.get();
				best_prefix = &prefix;
			}
		}
		if (best_resolver != nullptr) {
			auto const begin =
			    path.components.begin() +
			    static_cast<std::ptrdiff_t>(best_prefix->components.size());
			return std::pair{
			    best_resolver,
			    ModulePath(AbsoluteOrigin{},
					           std::vector<std::string>(begin, path.components.end())),
			};
		}
		if (fallback_ != nullptr) {
			return std::pair{fallback_.get(), path};
		}
		return std::unexpected(
		    ResolveError{.kind = ResolveError::Kind::ModuleNotFound,
				             .path = to_string(path),
				             .context = "no mount point"});
	}

	[[nodiscard]] auto resolve_source(ModulePath const &path) const
	    -> std::expected<std::string, ResolveError> override {
		auto routed = route(path);
		if (!routed) {
			return std::unexpected(routed.error());
		}
		return routed->first->resolve_source(routed->second);
	}

	[[nodiscard]] auto display_name(ModulePath const &path) const
	    -> std::optional<std::string> override {
		auto routed = route(path);
		if (!routed) {
			return std::nullopt;
		}
		return routed->first->display_name(routed->second);
	}

	[[nodiscard]] auto fs_path(ModulePath const &path) const
	    -> std::expected<std::filesystem::path, ResolveError> override {
		auto routed = route(path);
		if (!routed) {
			return std::unexpected(routed.error());
		}
		return routed->first->fs_path(routed->second);
	}

	[[nodiscard]] auto canonical_path(ModulePath const &path) const
	    -> ModulePath override {
		// a rewritten path is in the sub-resolver's namespace
		auto routed = route(path);
		if (routed && routed->second == path) {
			return routed->first->canonical_path(path);
		}
		return path;
	}

 private:
	static void check_prefix(ModulePath const &prefix) {
		if (std::holds_alternative<RelativeOrigin>(prefix.origin)) {
			throw std::invalid_argument(
			    "Router::mount_resolver: prefix must have an Absolute or "
			    "Package origin");
		}
	}

	std::vector<std::pair<ModulePath, std::unique_ptr<Resolver>>> mount_points_;
	std::unique_ptr<Resolver> fallback_;
};

/// Numeric constants of the virtual `constants` package, mapping constant
/// names to their WGSL literal source (e.g. `"3.14159"`, `"-2i"`, `"1u"`,
/// `"false"`).
using Constants = std::map<std::string, std::string>;

/// The resolver that implements the WESL standard.
///
/// It resolves modules in the local package with the filesystem (like
/// [`FileResolver`]) and additionally provides the virtual `constants`
/// package, whose module source is generated from the registered constants.
class StandardResolver : public Resolver {
 public:
	/// Create a new resolver.
	///
	/// `pkg_root_dir` is the package root directory which `package::` paths
	/// refer to.
	explicit StandardResolver(std::filesystem::path pkg_root_dir)
	    : files(std::move(pkg_root_dir)) { }

	/// Filesystem resolver for the local package.
	FileResolver files;
	/// Registered numeric constants of the virtual `constants` package.
	Constants constants;

	/// Add (or overwrite) a numeric constant. `literal_source` is the WGSL
	/// literal assigned to the constant, e.g. `"1.5"` or `"-2i"`.
	void set(std::string name, std::string literal_source) {
		constants[std::move(name)] = std::move(literal_source);
	}

	/// Alias for `set`, matching the Rust `StandardResolver::add_constant`.
	void add_constant(std::string name, std::string literal_source) {
		set(std::move(name), std::move(literal_source));
	}

	/// Generate a module with all declared virtual constants.
	[[nodiscard]] auto generate_constant_module() const -> std::string {
		std::string module;
		for (auto const &[name, literal] : constants) {
			if (!module.empty()) {
				module += '\n';
			}
			module += "public const ";
			module += name;
			module += " = ";
			module += literal;
			module += ';';
		}
		return module;
	}

	[[nodiscard]] auto resolve_source(ModulePath const &path) const
	    -> std::expected<std::string, ResolveError> override {
		// a special case to handle the constants virtual module. For now,
		// this module is shared for all sub-dependencies.
		if (is_constants_origin(path.origin)) {
			return generate_constant_module();
		}
		if (std::holds_alternative<PackageOrigin>(path.origin)) {
			return std::unexpected(
			    ResolveError{.kind = ResolveError::Kind::ModuleNotFound,
					             .path = to_string(path),
					             .context = "resolver can only resolve package imports"});
		}
		return files.resolve_source(path);
	}

	[[nodiscard]] auto display_name(ModulePath const &path) const
	    -> std::optional<std::string> override {
		if (std::holds_alternative<PackageOrigin>(path.origin)) {
			return std::nullopt;
		}
		return files.display_name(path);
	}

	[[nodiscard]] auto fs_path(ModulePath const &path) const
	    -> std::expected<std::filesystem::path, ResolveError> override {
		if (std::holds_alternative<PackageOrigin>(path.origin)) {
			return std::unexpected(filesystem_not_supported());
		}
		return files.fs_path(path);
	}

	[[nodiscard]] auto module_path(std::filesystem::path const &path) const
	    -> std::expected<ModulePath, ResolveError> override {
		return files.module_path(path);
	}

	[[nodiscard]] auto canonical_path(ModulePath const &path) const
	    -> ModulePath override {
		// the constants module is shared for all sub-dependencies
		if (is_constants_origin(path.origin)) {
			return ModulePath(PackageOrigin{"constants"}, path.components);
		}
		return path;
	}
};

}  // namespace wesl
