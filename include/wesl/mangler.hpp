// Name manglers: the `Mangler` interface and its implementations.
// Ported from wesl-rs crates/wesl/src/mangler.rs and
// crates/wesl/src/pass/mangle.rs.
//
// A name mangler is responsible for renaming import-qualified identifiers into
// valid WGSL identifiers.
//
// `Mangler` implementations must respect the following constraints:
// * A pair {path, item} (aka. fully-qualified name) must be associated with a
//   unique mangled name.
// * A mangled name must be associated with a unique pair {path, item} (or at
//   least, the risk of a collision must be negligible).
// * The mangled name must be a valid WGSL identifier.
//
// Calls to `Mangler::mangle` must respect these preconditions:
// * the item must be a valid WGSL identifier.
//
// WESL Reference: spec NameMangling.md
// (https://github.com/webgpu-tools/wesl-spec/blob/main/NameMangling.md)
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "wesl/display.hpp"  // for operator<< on LiteralExpression (UnicodeMangler)
#include "wesl/options.hpp"  // for ManglerKind (canonical definition)
#include "wesl/syntax.hpp"  // for ModulePath, PathOrigin, Ident, TranslationUnit

namespace wesl {

// -----------------------
// Mangler interface
// -----------------------

/// Abstract name mangler. Turns an import path and item name into a mangled
/// WGSL identifier. Mirrors the Rust `Mangler` trait.
struct Mangler {
	Mangler() = default;
	Mangler(Mangler const &) = default;
	Mangler(Mangler &&) = default;
	Mangler &operator=(Mangler const &) = default;
	Mangler &operator=(Mangler &&) = default;
	virtual ~Mangler() = default;

	/// Turn an import path and item name into a mangled WGSL identifier.
	[[nodiscard]] virtual auto mangle(ModulePath const &path,
	                                  std::string const &item) const
	    -> std::string = 0;

	/// Reverse the `mangle` operation. Implementing this is optional.
	[[nodiscard]] virtual auto unmangle(std::string const & /*mangled*/) const
	    -> std::optional<std::pair<ModulePath, std::string>> {
		return std::nullopt;
	}

	/// Used for generics. Is experimental. Implementing is optional.
	[[nodiscard]] virtual auto mangle_types(
	    std::string const &item,
	    std::uint32_t variant,
	    std::vector<TypeExpression> const &types) const -> std::string {
		(void)types;
		return item + "_" + std::to_string(variant);
	}
};

// -----------------------
// HashMangler
// -----------------------

namespace detail {

/// SipHash-1-3 with zero keys, i.e. Rust's `std::hash::DefaultHasher`
/// (`SipHasher13::new_with_keys(0, 0)`). Ported from
/// `library/core/src/hash/sip.rs`.
///
/// Note: Rust does not guarantee that `DefaultHasher` output is stable across
/// releases or platforms, so the hash values produced here are only
/// "closest-parity" with Rust, not cross-spec. They are, however, fully
/// deterministic within this implementation.
struct SipHasher13 {
	[[nodiscard]] static auto rotl(std::uint64_t x, unsigned b) -> std::uint64_t {
		return (x << b) | (x >> (64U - b));
	}

	static void round(std::uint64_t &v0,
	                  std::uint64_t &v1,
	                  std::uint64_t &v2,
	                  std::uint64_t &v3) {
		v0 += v1;
		v1 = rotl(v1, 13);
		v1 ^= v0;
		v0 = rotl(v0, 32);
		v2 += v3;
		v3 = rotl(v3, 16);
		v3 ^= v2;
		v0 += v3;
		v3 = rotl(v3, 21);
		v3 ^= v0;
		v2 += v1;
		v1 = rotl(v1, 17);
		v1 ^= v2;
		v2 = rotl(v2, 32);
	}

	SipHasher13() {
		std::uint64_t const k0 = 0;
		std::uint64_t const k1 = 0;
		v0 = k0 ^ 0x736f6d6570736575ULL;  // "somepseu"
		v1 = k1 ^ 0x646f72616e646f6dULL;  // "dorandom"
		v2 = k0 ^ 0x6c7967656e657261ULL;  // "lygenera"
		v3 = k1 ^ 0x7465646279746573ULL;  // "tedbytes"
	}

	/// One compression round per 8-byte block (the "1" in SipHash-1-3).
	void compress(std::uint64_t m) {
		v3 ^= m;
		round(v0, v1, v2, v3);
		v0 ^= m;
	}

	void write(std::span<std::uint8_t const> data) {
		std::size_t const len = data.size();
		n += len;
		std::size_t offset = 0;
		while (offset < len) {
			std::size_t const take = std::min(len - offset, std::size_t{8} - nbuf);
			for (std::size_t i = 0; i < take; ++i) {
				buf |= static_cast<std::uint64_t>(data[offset + i])
				       << (8U * static_cast<unsigned>(nbuf));
				++nbuf;
			}
			offset += take;
			if (nbuf == 8) {
				compress(buf);
				buf = 0;
				nbuf = 0;
			}
		}
	}

	void write_u8(std::uint8_t b) { write(std::span{&b, 1}); }

	void write_u64_le(std::uint64_t x) {
		for (unsigned i = 0; i < 8U; ++i) {
			write_u8(static_cast<std::uint8_t>(x >> (8U * i)));
		}
	}

	/// Finalization: one compression round on the last block, then three
	/// finalization rounds (the "1-3" in SipHash-1-3).
	[[nodiscard]] auto finish() const -> std::uint64_t {
		std::uint64_t const b =
		    (static_cast<std::uint64_t>(n & 0xFFU) << 56U) | buf;
		std::uint64_t r0 = v0;
		std::uint64_t r1 = v1;
		std::uint64_t r2 = v2;
		std::uint64_t r3 = v3;
		r3 ^= b;
		round(r0, r1, r2, r3);  // c = 1 compression round
		r0 ^= b;
		r2 ^= 0xFFU;
		round(r0, r1, r2, r3);  // d = 3 finalization rounds
		round(r0, r1, r2, r3);
		round(r0, r1, r2, r3);
		return r0 ^ r1 ^ r2 ^ r3;
	}

 private:
	std::uint64_t v0 = 0;
	std::uint64_t v1 = 0;
	std::uint64_t v2 = 0;
	std::uint64_t v3 = 0;
	std::uint64_t buf = 0;  // partial block, little-endian
	std::size_t nbuf = 0;   // number of valid bytes in buf
	std::size_t n = 0;      // total number of bytes written
};

/// Rust `Hash for str`: raw bytes, then a 0xFF terminator byte.
inline void rust_hash_str(SipHasher13 &h, std::string_view s) {
	for (char const c : s) {
		h.write_u8(static_cast<std::uint8_t>(c));
	}
	h.write_u8(0xff);
}

/// Rust `Hash for usize` / `isize`: 8 little-endian bytes.
inline void rust_hash_u64(SipHasher13 &h, std::uint64_t x) {
	h.write_u64_le(x);
}

/// Rust derived `Hash for ModulePath { origin, components }`:
/// the origin enum discriminant is hashed as an `isize`, then the payload,
/// then the components vector (length as usize, then each string).
inline void rust_hash_module_path(SipHasher13 &h, ModulePath const &path) {
	if (std::holds_alternative<AbsoluteOrigin>(path.origin)) {
		rust_hash_u64(h, 0);  // discriminant of PathOrigin::Absolute
	} else if (auto const *rel = std::get_if<RelativeOrigin>(&path.origin)) {
		rust_hash_u64(h, 1);  // discriminant of PathOrigin::Relative
		rust_hash_u64(h, static_cast<std::uint64_t>(rel->levels));
	} else {
		auto const &pkg = std::get<PackageOrigin>(path.origin).package;
		rust_hash_u64(h, 2);  // discriminant of PathOrigin::Package
		rust_hash_str(h, pkg);
	}
	rust_hash_u64(h, path.components.size());
	for (auto const &comp : path.components) {
		rust_hash_str(h, comp);
	}
}

}  // namespace detail

/// A mangler that hashes the module path.
/// e.g. `foo::bar::baz item => item_32938483840293402930392`
///
/// The hash is SipHash-1-3 with zero keys over the Rust `Hash` encoding of
/// `{path, item}` (see `detail::SipHasher13`). Rust's `DefaultHasher` is not
/// cross-spec stable, so the numeric suffix matches Rust only when Rust uses
/// the same SipHash-1-3 encoding; it is always deterministic here.
struct HashMangler : Mangler {
	[[nodiscard]] auto mangle(ModulePath const &path,
	                          std::string const &item) const
	    -> std::string override {
		detail::SipHasher13 hasher;
		detail::rust_hash_module_path(hasher, path);
		detail::rust_hash_str(hasher, item);
		std::uint64_t const hash = hasher.finish();
		return item + "_" + std::to_string(hash);
	}
};

// -----------------------
// EscapeMangler (default)
// -----------------------

namespace detail {

/// A forward iterator over the parts of a string split on a separator,
/// mirroring Rust's `str::split(...).peekable()`.
struct SplitParts {
	static auto split(std::string_view s, char sep) -> SplitParts {
		SplitParts result;
		std::size_t p = 0;
		while (true) {
			auto const next = s.find(sep, p);
			if (next == std::string_view::npos) {
				result.parts.push_back(s.substr(p));
				break;
			}
			result.parts.push_back(s.substr(p, next - p));
			p = next + 1;
		}
		return result;
	}

	[[nodiscard]] auto next() -> std::optional<std::string_view> {
		if (pos >= parts.size()) {
			return std::nullopt;
		}
		return parts.at(pos++);
	}

	[[nodiscard]] auto peek() const -> std::optional<std::string_view> {
		if (pos >= parts.size()) {
			return std::nullopt;
		}
		return parts.at(pos);
	}

 private:
	std::vector<std::string_view> parts;
	std::size_t pos = 0;
};

}  // namespace detail

/// A mangler that replaces `::` with `_` and prefixes components with the
/// number of `_` they contain.
/// e.g. `foo::bar_baz item => foo__1bar_baz_item`
///
/// This is WESL's default mangler.
///
/// If a component contains `_`, it is prefixed by `_`, followed by the number
/// of `_`. This scheme guarantees that paths can be unambiguously mangled and
/// unmangled.
struct EscapeMangler : Mangler {
	/// Escape a single path component. A component containing `/` (only
	/// possible for dependencies of dependencies, see `ModulePath::join_path`)
	/// becomes `import_{n}_{parts joined by _}` with `n` = number of `/` + 1,
	/// escaping each part recursively. A component with `k > 0` underscores
	/// becomes `_{k}{component}`. Otherwise the component is unchanged.
	[[nodiscard]] static auto escape_component(std::string_view comp)
	    -> std::string {
		if (comp.contains('/')) {
			auto const slashes =
			    static_cast<std::size_t>(std::count(comp.begin(), comp.end(), '/'));
			std::string result = "import_" + std::to_string(slashes + 1) + "_";
			bool first = true;
			std::size_t pos = 0;
			while (true) {
				auto const next = comp.find('/', pos);
				auto const part = comp.substr(pos, next == std::string_view::npos
				                                       ? std::string_view::npos
				                                       : next - pos);
				if (!first) {
					result += '_';
				}
				result += escape_component(part);
				first = false;
				if (next == std::string_view::npos) {
					break;
				}
				pos = next + 1;
			}
			return result;
		}
		auto const underscores =
		    static_cast<std::size_t>(std::count(comp.begin(), comp.end(), '_'));
		if (underscores > 0) {
			return "_" + std::to_string(underscores) + std::string(comp);
		}
		return std::string(comp);
	}

	/// Extract a leading decimal count from `part`: returns {count, rest}.
	/// Mirrors the nested `extract_count` in Rust's `unescape_component`.
	[[nodiscard]] static auto extract_count(std::string_view part)
	    -> std::optional<std::pair<std::size_t, std::string_view>> {
		std::size_t digits = 0;
		while (digits < part.size() &&
		       std::isdigit(static_cast<unsigned char>(part.at(digits))) != 0) {
			++digits;
		}
		if (digits == 0) {
			return std::nullopt;
		}
		std::size_t count = 0;
		for (std::size_t i = 0; i < digits; ++i) {
			auto const d = static_cast<std::size_t>(part.at(i) - '0');
			if (count > (std::numeric_limits<std::size_t>::max() - d) / 10) {
				return std::nullopt;  // Rust's parse::<usize>() fails on overflow
			}
			count = (count * 10) + d;
		}
		return std::make_pair(count, part.substr(digits));
	}

	/// Inverse of `escape_component` for one `_`-separated part. An empty
	/// part means the next part carries an escape count `_n`: the following
	/// `n` parts are joined with `_` after the remainder.
	[[nodiscard]] static auto unescape_component(std::string_view part,
	                                             detail::SplitParts &parts)
	    -> std::optional<std::string> {
		if (part.empty()) {
			auto const first = parts.next();
			if (!first) {
				return std::nullopt;
			}
			auto const ec = extract_count(*first);
			if (!ec) {
				return std::nullopt;
			}
			auto [n, rem] = *ec;
			std::string result(rem);
			for (std::size_t i = 0; i < n; ++i) {
				auto const p = parts.next();
				if (!p) {
					return std::nullopt;
				}
				result += '_';
				result += *p;
			}
			return result;
		}
		return std::string(part);
	}

	[[nodiscard]] auto mangle(ModulePath const &path,
	                          std::string const &item) const
	    -> std::string override {
		std::string origin;
		if (std::holds_alternative<AbsoluteOrigin>(path.origin)) {
			origin = "package";
		} else if (auto const *rel = std::get_if<RelativeOrigin>(&path.origin)) {
			if (rel->levels == 0) {
				origin = "self";
			} else {
				for (int i = 0; i < rel->levels; ++i) {
					if (i > 0) {
						origin += '_';
					}
					origin += "super";
				}
			}
		} else {
			origin = escape_component(std::get<PackageOrigin>(path.origin).package);
		}

		std::string const esc_item = escape_component(item);

		if (path.components.empty()) {
			return origin + "_" + esc_item;
		}
		std::string escaped_path;
		bool first = true;
		for (auto const &comp : path.components) {
			if (!first) {
				escaped_path += '_';
			}
			escaped_path += escape_component(comp);
			first = false;
		}
		return origin + "_" + escaped_path + "_" + esc_item;
	}

	/// This function does not check that the module names are valid.
	/// Unmangling invalid names (or names not mangled with the EscapeMangler)
	/// may produce erroneous results.
	[[nodiscard]] auto unmangle(std::string const &mangled) const
	    -> std::optional<std::pair<ModulePath, std::string>> override {
		detail::SplitParts parts = detail::SplitParts::split(mangled, '_');
		std::vector<std::string> components;

		auto const first = parts.next();
		if (!first) {
			return std::nullopt;
		}

		PathOrigin origin;
		if (*first == "package") {
			origin = AbsoluteOrigin{};
		} else if (*first == "self") {
			origin = RelativeOrigin{0};
		} else if (*first == "super") {
			int n = 1;
			while (auto const p = parts.peek()) {
				if (*p != "super") {
					break;
				}
				++n;
				static_cast<void>(parts.next());
			}
			origin = RelativeOrigin{n};
		} else if (*first == "import") {
			auto const count_part = parts.next();
			if (!count_part) {
				return std::nullopt;
			}
			auto const count = parse_u32(*count_part);
			if (!count) {
				return std::nullopt;
			}
			std::vector<std::string> segments;
			for (std::uint32_t i = 0; i < *count; ++i) {
				auto const p = parts.next();
				if (!p) {
					return std::nullopt;
				}
				auto comp = unescape_component(*p, parts);
				if (!comp) {
					return std::nullopt;
				}
				segments.push_back(std::move(*comp));
			}
			std::string pkg_name;
			bool first_seg = true;
			for (auto const &seg : segments) {
				if (!first_seg) {
					pkg_name += '/';
				}
				pkg_name += seg;
				first_seg = false;
			}
			origin = PackageOrigin{std::move(pkg_name)};
		} else {
			auto comp = unescape_component(*first, parts);
			if (!comp) {
				return std::nullopt;
			}
			origin = PackageOrigin{std::move(*comp)};
		}

		while (auto const part = parts.next()) {
			auto comp = unescape_component(*part, parts);
			if (!comp) {
				return std::nullopt;
			}
			components.push_back(std::move(*comp));
		}

		if (components.empty()) {
			return std::nullopt;
		}
		std::string item = std::move(components.back());
		components.pop_back();

		return std::make_pair(ModulePath(origin, std::move(components)),
		                      std::move(item));
	}

 private:
	/// Parse a whole string as a u32, like Rust's `str::parse::<u32>()`.
	[[nodiscard]] static auto parse_u32(std::string_view s)
	    -> std::optional<std::uint32_t> {
		if (s.empty()) {
			return std::nullopt;
		}
		std::uint64_t value = 0;
		for (char const c : s) {
			if (std::isdigit(static_cast<unsigned char>(c)) == 0) {
				return std::nullopt;
			}
			value = (value * 10) + static_cast<std::uint64_t>(c - '0');
			if (value > 0xffffffffULL) {
				return std::nullopt;
			}
		}
		return static_cast<std::uint32_t>(value);
	}
};

// -----------------------
// NoMangler
// -----------------------

/// A mangler that just returns the identifier as-is (no mangling).
/// e.g. `foo::bar::baz item => item`
///
/// Warning: this mangler is not spec-compliant. It can cause name collisions.
struct NoMangler : Mangler {
	[[nodiscard]] auto mangle(ModulePath const &path,
	                          std::string const &item) const
	    -> std::string override {
		(void)path;
		return item;
	}
};

// -----------------------
// CacheMangler
// -----------------------

/// A mangler that remembers and can unmangle. Mirrors Rust's `CacheMangler`.
template <typename T>
struct CacheMangler : Mangler {
	T const *mangler;
	mutable std::unordered_map<std::string, std::pair<ModulePath, std::string>>
	    cache;

	explicit CacheMangler(T const &m) : mangler(&m) { }

	[[nodiscard]] auto mangle(ModulePath const &path,
	                          std::string const &item) const
	    -> std::string override {
		std::string const res = mangler->mangle(path, item);
		cache.emplace(res, std::make_pair(path, item));
		return res;
	}

	[[nodiscard]] auto unmangle(std::string const &mangled) const
	    -> std::optional<std::pair<ModulePath, std::string>> override {
		if (auto const it = cache.find(mangled); it != cache.end()) {
			return it->second;
		}
		return mangler->unmangle(mangled);
	}

	[[nodiscard]] auto mangle_types(
	    std::string const &item,
	    std::uint32_t variant,
	    std::vector<TypeExpression> const &types) const -> std::string override {
		return mangler->mangle_types(item, variant, types);
	}
};

// -----------------------
// UnicodeMangler
// -----------------------

/// A mangler that uses cryptic unicode symbols that look like :, < and >
/// e.g. `foo::bar::baz array<f32,2>` => `foo::bar::baz::arrayᐸf32ˏ2ᐳ`
/// (where `::` is U+02D0 U+02D0, `ᐸ` is U+1438 and `ˏ`/`ᐳ` is U+02CF).
///
/// Very unlikely to collide unless using U+02D0 characters.
///
/// `mangle_types` throws std::runtime_error (Rust panics) if a type argument
/// is not normalized (i.e. contains only identifiers and literals).
struct UnicodeMangler : Mangler {
	static constexpr char32_t LT = 0x1438;      // ᐸ
	static constexpr char32_t GT = 0x02CF;      // ᐳ
	static constexpr char32_t TY_SEP = 0x02CF;  // ˏ

	/// The path separator: NOT colons, but U+02D0 U+02D0.
	[[nodiscard]] static auto sep() -> std::string const & {
		static std::string const s = "\u02D0\u02D0";
		return s;
	}

	/// Format a type expression for `mangle_types`: the ident followed by its
	/// template arguments wrapped in LT/GT and separated by TY_SEP.
	[[nodiscard]] static auto display_ty(TypeExpression const &ty)
	    -> std::string {
		std::string out = ty.ident.name();
		if (ty.template_args) {
			// Rust: `ty.template_args.iter()` iterates the Option, yielding
			// the inner Vec once.
			out += to_utf8(LT);
			bool first = true;
			for (auto const &tplt : *ty.template_args) {
				if (!first) {
					out += to_utf8(TY_SEP);
				}
				first = false;
				std::visit(
				    [&](auto const &expr) -> void {
					    using E = std::decay_t<decltype(expr)>;
					    if constexpr (std::is_same_v<E, LiteralExpression>) {
						    std::ostringstream oss;
						    oss << expr;
						    out += oss.str();
					    } else if constexpr (std::is_same_v<E, TypeExpression>) {
						    out += display_ty(expr);
					    } else {
						    throw std::runtime_error("only type names can be mangled");
					    }
				    },
				    tplt.expression.node_ref());
			}
			out += to_utf8(GT);
		}
		return out;
	}

	[[nodiscard]] auto mangle(ModulePath const &path,
	                          std::string const &item) const
	    -> std::string override {
		std::string const &sep = UnicodeMangler::sep();
		std::string origin;
		if (std::holds_alternative<AbsoluteOrigin>(path.origin)) {
			origin = "package" + sep;
		} else if (auto const *rel = std::get_if<RelativeOrigin>(&path.origin)) {
			if (rel->levels == 0) {
				origin = "self" + sep;
			} else {
				// (1..n) supers joined by sep, then a trailing sep
				for (int i = 1; i < rel->levels; ++i) {
					if (i > 1) {
						origin += sep;
					}
					origin += "super";
				}
				origin += sep;
			}
		} else {
			origin = std::get<PackageOrigin>(path.origin).package + sep;
		}
		std::string escaped_path;
		bool first = true;
		for (auto const &comp : path.components) {
			if (!first) {
				escaped_path += sep;
			}
			escaped_path += comp;
			first = false;
		}
		return origin + escaped_path + sep + item;
	}

	[[nodiscard]] auto unmangle(std::string const &mangled) const
	    -> std::optional<std::pair<ModulePath, std::string>> override {
		// split on sep() (U+02D0 U+02D0)
		std::string const &sep = UnicodeMangler::sep();
		std::vector<std::string> components;
		std::size_t pos = 0;
		while (true) {
			auto const next = mangled.find(sep, pos);
			if (next == std::string::npos) {
				components.push_back(mangled.substr(pos));
				break;
			}
			components.push_back(mangled.substr(pos, next - pos));
			pos = next + sep.size();
		}
		PathOrigin origin = AbsoluteOrigin{};
		std::size_t i = 0;
		while (i < components.size()) {
			auto const &comp = components.at(i);
			if (comp == "package") {
				++i;
				origin = AbsoluteOrigin{};
				break;
			}
			if (comp == "self") {
				++i;
				origin = RelativeOrigin{0};
				break;
			}
			if (comp == "super") {
				++i;
				if (auto const *rel = std::get_if<RelativeOrigin>(&origin)) {
					origin = RelativeOrigin{rel->levels + 1};
				} else {
					origin = RelativeOrigin{1};
				}
				continue;
			}
			break;
		}
		std::vector<std::string> rest(
		    components.begin() + static_cast<std::ptrdiff_t>(i), components.end());
		if (rest.empty()) {
			return std::nullopt;
		}
		std::string name = std::move(rest.back());
		rest.pop_back();
		return std::make_pair(ModulePath(origin, std::move(rest)), std::move(name));
	}

	[[nodiscard]] auto mangle_types(
	    std::string const &item,
	    std::uint32_t variant,
	    std::vector<TypeExpression> const &types) const -> std::string override {
		(void)variant;
		// the separators are NOT chevrons and comma
		std::string out = item + to_utf8(LT);
		bool first = true;
		for (auto const &ty : types) {
			if (!first) {
				out += to_utf8(TY_SEP);
			}
			first = false;
			out += display_ty(ty);
		}
		out += to_utf8(GT);
		return out;
	}

 private:
	[[nodiscard]] static auto to_utf8(char32_t cp) -> std::string {
		auto const u = static_cast<std::uint32_t>(cp);
		std::string s;
		if (u < 0x80) {
			s += static_cast<char>(u);
		} else if (u < 0x800) {
			s += static_cast<char>(0xC0U | (u >> 6U));
			s += static_cast<char>(0x80U | (u & 0x3FU));
		} else if (u < 0x10000) {
			s += static_cast<char>(0xE0U | (u >> 12U));
			s += static_cast<char>(0x80U | ((u >> 6U) & 0x3FU));
			s += static_cast<char>(0x80U | (u & 0x3FU));
		} else {
			s += static_cast<char>(0xF0U | (u >> 18U));
			s += static_cast<char>(0x80U | ((u >> 12U) & 0x3FU));
			s += static_cast<char>(0x80U | ((u >> 6U) & 0x3FU));
			s += static_cast<char>(0x80U | (u & 0x3FU));
		}
		return s;
	}
};

// -----------------------
// Mangler factory
// -----------------------

// `ManglerKind` itself is defined canonically in wesl/options.hpp (included
// above); this header only provides the factory below.

/// The default mangler kind (WESL's default is the escape mangler).
inline constexpr ManglerKind default_mangler_kind = ManglerKind::Escape;

/// Create a mangler of the given kind. Mirrors `From<ManglerKind> for
/// Box<dyn Mangler>` in wesl-rs frontend.rs.
[[nodiscard]] inline auto make_mangler(ManglerKind kind = default_mangler_kind)
    -> std::unique_ptr<Mangler> {
	switch (kind) {
		case ManglerKind::Escape:
			return std::make_unique<EscapeMangler>();
		case ManglerKind::Hash:
			return std::make_unique<HashMangler>();
		case ManglerKind::Unicode:
			return std::make_unique<UnicodeMangler>();
		case ManglerKind::None:
			return std::make_unique<NoMangler>();
	}
	return std::make_unique<EscapeMangler>();
}

// -----------------------
// mangle_module (pass/mangle.rs)
// -----------------------

/// The identifier of a global declaration, if it is a declaration.
/// Mirrors `SyntaxNode::ident()` for `GlobalDeclaration` in wgsl-parse.
[[nodiscard]] inline auto global_declaration_ident(GlobalDeclaration &decl)
    -> std::optional<Ident> {
	if (auto *d = std::get_if<Declaration>(&decl)) {
		return d->ident;
	}
	if (auto *t = std::get_if<TypeAlias>(&decl)) {
		return t->ident;
	}
	if (auto *s = std::get_if<Struct>(&decl)) {
		return s->ident;
	}
	if (auto *f = std::get_if<Function>(&decl)) {
		return f->ident;
	}
	return std::nullopt;  // Void, ConstAssert, CompoundGlobalDeclaration
}

/// Mangle all declarations in a module. Should be called after
/// `retarget_idents`. Ported from wesl-rs `pass::mangle`.
///
/// Renaming is done via `Ident::rename`, so all references to the declaration
/// (which share the same `Ident`) follow the rename.
inline void mangle_module(TranslationUnit &module,
                          ModulePath const &path,
                          Mangler const &mangler) {
	for (auto &decl : module.global_declarations) {
		if (auto ident = global_declaration_ident(*decl.node)) {
			ident->rename(mangler.mangle(path, ident->name()));
		}
	}
}

}  // namespace wesl
