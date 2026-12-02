// WESL compiler frontend: the compilation pipeline driver.
// Ported from wesl-rs crates/wesl/src/frontend.rs (`CompilationPass`,
// `Compiler`, `compile`, `CompileResult`) and the fixpoint driver in
// crates/wesl/src/pass/{driver.rs,compile.rs}.
//
// The pipeline for a compilation is:
//   1. load the main module (resolve -> parse -> condcomp? ->
//      retarget_idents -> validate_wesl?);
//   2. run the usage-analysis fixpoint over all transitively imported
//      modules (the same fixpoint as `analyze_usage` in pass_usage.hpp, but
//      driven here so that every loaded module goes through the full
//      per-module pipeline of step 1);
//   3. retarget_modules, mangle every module (except the main module unless
//      `mangle_main`), then link the modules into a single translation unit
//      (stripping unused declarations when `strip` is set);
//   4. validate_wgsl on the final output (when `validate` is set).
//
// The `lower` pass (eval engine) is out of scope: if `options.lower` is set,
// compilation fails with a clean `ErrorKind::Custom` error. The `sourcemap`
// option is accepted but currently ignored (no source map is produced).
#pragma once

#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "wesl/display.hpp"        // for to_string
#include "wesl/error.hpp"          // for Diagnostic, Error, ErrorKind
#include "wesl/mangler.hpp"        // for Mangler, make_mangler, mangle_module
#include "wesl/options.hpp"        // for CompileOptions, StrippingOptions
#include "wesl/parser.hpp"         // for parse_translation_unit
#include "wesl/pass_condcomp.hpp"  // for condcomp
#include "wesl/pass_link.hpp"      // for link, validate_wesl, validate_wgsl
#include "wesl/pass_usage.hpp"     // for Module, UsedItems, usage analysis,
                                   // retarget_idents, retarget_modules
#include "wesl/resolver.hpp"       // for Resolver, StandardResolver
#include "wesl/syntax.hpp"         // for TranslationUnit, ModulePath

namespace wesl {

/// The result of a successful compilation (`CompileResult` in
/// pass/driver.rs). The sourcemap field of the Rust version is omitted for
/// now (the `sourcemap` option is a no-op).
struct CompileResult {
	/// The final, linked and mangled WGSL translation unit.
	TranslationUnit syntax;
	/// All loaded modules (main module first), before linking.
	std::vector<Module> modules;
	/// The declarations used by the main module, computed by usage analysis.
	UsedItems used_items;
};

namespace frontend_detail {

/// Wrap an [`Error`] into a [`Diagnostic`].
[[nodiscard]] inline auto to_diagnostic(Error err) -> Diagnostic {
	Diagnostic diag;
	diag.error = std::move(err);
	return diag;
}

/// Load one module: `resolver.resolve_source` -> `parse_translation_unit`
/// -> (if `options.condcomp`) `condcomp` -> `retarget_idents` -> (if
/// `options.validate`) `validate_wesl`. Mirrors `CompilationPass::load_module`
/// in frontend.rs.
[[nodiscard]] inline auto load_module(ModulePath const &path,
                                      Resolver const &resolver,
                                      CompileOptions const &options)
    -> std::expected<TranslationUnit, Diagnostic> {
	auto source = resolver.resolve_source(path);
	if (!source.has_value()) {
		return std::unexpected(
		    to_diagnostic(source.error().to_error())
		        .with_module_path(to_string(path),
						                  resolver.display_name(path).value_or("")));
	}
	auto parsed = parse_translation_unit(*source);
	if (!parsed.has_value()) {
		return std::unexpected(
		    std::move(parsed.error())
		        .with_module_path(to_string(path),
						                  resolver.display_name(path).value_or(""))
		        .with_source(*source));
	}
	TranslationUnit module = std::move(*parsed);

	if (options.condcomp) {
		if (auto res = condcomp(module, options.features); !res.has_value()) {
			return std::unexpected(to_diagnostic(res.error()));
		}
	}

	retarget_idents(module);

	if (options.validate) {
		if (auto res = validate_wesl(module); !res.has_value()) {
			return std::unexpected(std::move(res.error()));
		}
	}

	return module;
}

}  // namespace frontend_detail

/// One run of the compilation pipeline over a main module.
/// Mirrors `CompilationPass` in frontend.rs: it customizes the generic
/// fixpoint driver with the per-module load pipeline, the stripping-based
/// entry points, and the final retarget/mangle/link assembly.
class CompilationPass {
 public:
	CompilationPass(ModulePath main_path,
	                CompileOptions const &options,
	                Resolver const &resolver,
	                Mangler const &mangler)
	    : main_path_(std::move(main_path)),
	      options_(options),
	      resolver_(resolver),
	      mangler_(mangler) { }

	/// Run the whole pipeline. Mirrors `CompilerDriver::compile` (the
	/// default implementation in pass/compile.rs).
	[[nodiscard]] auto compile() const
	    -> std::expected<CompileResult, Diagnostic> {
		auto main_module = load_module(main_path_);
		if (!main_module.has_value()) {
			return std::unexpected(std::move(main_module.error()));
		}
		auto main_entrypoints = main_entry_points(*main_module);
		if (!main_entrypoints.has_value()) {
			return std::unexpected(std::move(main_entrypoints.error()));
		}

		std::vector<Module> modules;
		modules.push_back(Module::create(main_path_, std::move(*main_module)));

		bool const ignore_visibility = !options_.visibility;

		UsedItems used_items;
		UsedItems to_analyze;
		(void)to_analyze.insert_module(main_path_, std::move(*main_entrypoints));

		// Usage-analysis fixpoint: analyze the requested items of each
		// module, load the modules they import, and repeat until nothing
		// new is found. Same loop as `analyze_usage` in pass_usage.hpp.
		while (true) {
			UsedItems next_to_analyze;

			for (auto const &[path, items_to_analyze] : to_analyze.used_items) {
				ModulePath const canonical = resolver_.canonical_path(path);
				Module const *module = nullptr;
				for (auto const &m : modules) {
					if (m.path == canonical) {
						module = &m;
						break;
					}
				}
				if (module == nullptr) {
					auto tu = load_module(canonical);
					if (!tu.has_value()) {
						return std::unexpected(std::move(tu.error()));
					}
					modules.push_back(Module::create(canonical, std::move(*tu)));
					module = &modules.back();
				}

				if (auto res = module_usage_analysis(
				        *module, used_items, next_to_analyze, ignore_visibility);
				    !res.has_value()) {
					return std::unexpected(
					    frontend_detail::to_diagnostic(res.error().to_error()));
				}

				// When strip is disabled, all declarations in the module
				// are included, so they must all be usage-analyzed.
				if (!options_.strip.has_value()) {
					for (auto const &decl : module->syntax.global_declarations) {
						if (auto ident = detail::global_decl_ident(decl.node_ref())) {
							if (auto res = usage_analysis(
							        *module, ident->name(),
							        detail::global_decl_visibility(decl.node_ref()),
							        used_items, next_to_analyze, ignore_visibility);
							    !res.has_value()) {
								return std::unexpected(
								    frontend_detail::to_diagnostic(res.error().to_error()));
							}
						}
					}
				}

				for (auto const &[item, min_vis] : items_to_analyze) {
					if (auto res =
					        usage_analysis(*module, item.name(), min_vis, used_items,
					                       next_to_analyze, ignore_visibility);
					    !res.has_value()) {
						return std::unexpected(
						    frontend_detail::to_diagnostic(res.error().to_error()));
					}
				}
			}

			if (next_to_analyze.is_empty()) {
				break;
			}
			to_analyze = std::move(next_to_analyze);
		}

		auto final_module = link_modules(modules, used_items);
		if (!final_module.has_value()) {
			return std::unexpected(std::move(final_module.error()));
		}

		return CompileResult{
		    .syntax = std::move(*final_module),
		    .modules = std::move(modules),
		    .used_items = std::move(used_items),
		};
	}

 private:
	/// The declarations of the main module serving as entry points of the
	/// usage analysis, determined by `options.strip`. Mirrors
	/// `CompilationPass::main_entry_points`.
	[[nodiscard]] auto main_entry_points(TranslationUnit const &main_module) const
	    -> std::expected<std::unordered_map<Ident, Visibility>, Diagnostic> {
		std::unordered_map<Ident, Visibility> result;
		if (!options_.strip.has_value() ||
		    std::holds_alternative<KeepMainModule>(*options_.strip)) {
			for (auto const &decl : main_module.global_declarations) {
				if (auto ident = detail::global_decl_ident(decl.node_ref())) {
					result.emplace(*ident, Visibility::Private);
				}
			}
		} else if (std::holds_alternative<KeepPipelineVisible>(*options_.strip)) {
			for (auto const &ident : detail::entry_points(main_module)) {
				result.emplace(ident, Visibility::Private);
			}
		} else {
			for (auto const &name :
			     std::get<std::vector<std::string>>(*options_.strip)) {
				auto ident = detail::decl_ident(main_module, name);
				if (!ident.has_value()) {
					return std::unexpected(
					    frontend_detail::to_diagnostic(UsageError{
					        .kind = UsageError::Kind::NotFound,
					        .module = to_string(main_path_),
					        .name = name,
					        .detail = "",
					    }
							                                   .to_error()));
				}
				result.emplace(*ident, Visibility::Private);
			}
		}
		return result;
	}

	/// Load a module with the full per-module pipeline (see
	/// `frontend_detail::load_module`).
	[[nodiscard]] auto load_module(ModulePath const &path) const
	    -> std::expected<TranslationUnit, Diagnostic> {
		return frontend_detail::load_module(path, resolver_, options_);
	}

	/// Assemble the loaded modules into the final translation unit:
	/// `retarget_modules`, mangle every module (except the main module unless
	/// `mangle_main`), `link` (stripping when `strip` is set), and (if
	/// `validate`) `validate_wgsl` on the result. Mirrors
	/// `CompilationPass::link` in frontend.rs.
	[[nodiscard]] auto link_modules(std::vector<Module> &modules,
	                                UsedItems const &used_items) const
	    -> std::expected<TranslationUnit, Diagnostic> {
		retarget_modules(modules, used_items, resolver_);

		for (auto &module : modules) {
			if (!options_.mangle_main && module.path == main_path_) {
				continue;
			}
			mangle_module(module.syntax, module.path, mangler_);
		}

		std::optional<UsedItems> const strip_items =
		    options_.strip.has_value() ? std::optional<UsedItems>(used_items)
				                           : std::nullopt;

		TranslationUnit result = wesl::link(modules, strip_items);

		if (options_.validate) {
			if (auto res = validate_wgsl(result); !res.has_value()) {
				return std::unexpected(std::move(res.error()));
			}
		}

		return result;
	}

	ModulePath main_path_;
	CompileOptions const &options_;
	Resolver const &resolver_;
	Mangler const &mangler_;
};

/// The WESL compiler: compilation options plus the module resolver.
/// Mirrors `Compiler` in frontend.rs.
class Compiler {
 public:
	CompileOptions options;
	std::shared_ptr<Resolver> resolver;

	Compiler(CompileOptions opts, std::shared_ptr<Resolver> res)
	    : options(std::move(opts)), resolver(std::move(res)) { }

	/// Compile a WESL main module (at `main_path`) into a single WGSL
	/// translation unit. Mirrors `Compiler::compile_module`.
	///
	/// The caller owns `resolver`, so `CompileOptions::constants` are **not**
	/// forwarded here: seed them on the resolver (see `compile_file`, which
	/// does this for you).
	[[nodiscard]] auto compile_module(ModulePath const &main_path) const
	    -> std::expected<CompileResult, Diagnostic> {
		if (!resolver) {
			return std::unexpected(frontend_detail::to_diagnostic(Error{
			    .kind = ErrorKind::Custom,
			    .message = "Compiler::compile_module: no resolver",
			}));
		}
		if (options.lower) {
			// The lowering/eval engine is not ported yet.
			return std::unexpected(frontend_detail::to_diagnostic(Error{
			    .kind = ErrorKind::Custom,
			    .message = "lower not implemented",
			}));
		}
		auto const mangler = make_mangler(options.mangler);
		CompilationPass const pass(main_path, options, *resolver, *mangler);
		return pass.compile();
	}
};

/// Convenience wrapper: compile a shader file with a [`StandardResolver`]
/// rooted at the file's parent directory, with the main module path set to
/// `package::<file_stem>` (an absolute [`ModulePath`] with a single
/// component). Mirrors the file case of `Compiler::compile` in frontend.rs.
[[nodiscard]] inline auto compile_file(std::filesystem::path const &path,
                                       CompileOptions const &options = {})
    -> std::expected<CompileResult, Diagnostic> {
	std::error_code ec;
	auto const abs_path = std::filesystem::absolute(path, ec);
	if (ec) {
		return std::unexpected(frontend_detail::to_diagnostic(Error{
		    .kind = ErrorKind::Resolve,
		    .message = "I/O Error: " + ec.message(),
		}));
	}
	auto const root = abs_path.parent_path();
	auto const stem = abs_path.stem().string();
	ModulePath const main_path(AbsoluteOrigin{}, {stem});

	auto resolver = std::make_shared<StandardResolver>(root);
	for (auto const &[name, literal] : options.constants) {
		resolver->add_constant(name, literal);
	}

	Compiler const compiler(options, std::move(resolver));
	return compiler.compile_module(main_path);
}

}  // namespace wesl
