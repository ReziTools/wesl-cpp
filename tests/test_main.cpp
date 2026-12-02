// wesl-cpp spec-test harness.
//
// Discovers and loads all spec-tests/*.json from the wesl-rs checkout and
// runs real checks per case, ported from
// wesl-rs/crates/wesl-test/tests/testsuite.rs (json_case):
//
//   kind=syntax   : parse code as TranslationUnit / Statement / Expression
//                   (according to the "syntax" field) and compare parse
//                   success against "expect".
//   kind=context  : parse TranslationUnit, run retarget_idents +
//                   validate_wesl, compare against "expect". Cases with
//                   "lower": true are skipped with a warning (lowering is
//                   not supported by this harness).
//   kind=modules  : build a VirtualResolver with the "modules" map, compile
//                   the main (root) module with strip=KeepMainModule by
//                   wiring the passes manually (load + condcomp + retarget +
//                   validate, usage-analysis fixpoint, retarget_modules,
//                   mangle non-main modules, link, validate_wgsl), then
//                   compare sort_declarations + to_string against the parsed
//                   "result" field.
//   kind=eval     : skipped with a printed note (no const evaluator in this
//                   harness yet); counted separately, does not affect the
//                   exit code.
//
// Usage: wesl-test [spec-tests-dir]
//   (default: ../wesl-rs/crates/wesl-test/spec-tests)
// Exit code 0 iff every non-skipped case passes and no file failed to load.

#include <wesl/display.hpp>
#include <wesl/json.hpp>
#include <wesl/mangler.hpp>  // ManglerKind (via options.hpp), make_mangler
#include <wesl/parser.hpp>
#include <wesl/pass_condcomp.hpp>  // pulls in options.hpp (Features, ManglerKind)
#include <wesl/pass_link.hpp>      // link, validate_wesl, validate_wgsl
#include <wesl/pass_usage.hpp>  // Module, UsedItems, retarget_idents, usage analysis
#include <wesl/resolver.hpp>
#include <wesl/syntax.hpp>

#include <algorithm>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// Test case model (mirrors the wesl-rs spec-test JSON schema).
// ---------------------------------------------------------------------------
struct TestCase {
	std::string name;
	std::string desc;
	std::string kind;  // "syntax" | "context" | "eval" | "modules"
	std::string code;
	std::string expect;  // "pass" | "fail"
	bool skip = false;

	// kind-specific optional fields
	std::optional<std::string>
	    syntax;  // syntax kind: "declaration" | "statement" | "expression"
	std::optional<std::string> eval;    // eval kind: expression to evaluate
	std::optional<std::string> result;  // expected result string
	std::optional<std::string> stage;   // eval kind: "const" | ...
	std::optional<bool> lower;          // context kind: run the lowering pass
	std::map<std::string, std::string> modules;  // modules kind: path -> source
	std::optional<std::string> issue;            // reference to a tracker issue
	std::optional<std::string> note;
};

namespace {

using wesl::json::Value;

void require(bool ok, std::string const &what) {
	if (!ok)
		throw std::runtime_error("malformed test case: " + what);
}

std::string get_str(Value const &obj,
                    std::string_view key,
                    std::string fallback = {}) {
	if (obj.contains(key) && obj[key].is_string())
		return obj[key].as_string();
	return fallback;
}

std::optional<std::string> get_opt_str(Value const &obj, std::string_view key) {
	if (obj.contains(key) && obj[key].is_string())
		return obj[key].as_string();
	return std::nullopt;
}

std::optional<bool> get_opt_bool(Value const &obj, std::string_view key) {
	if (obj.contains(key) && obj[key].is_bool())
		return obj[key].as_bool();
	return std::nullopt;
}

TestCase test_case_from_json(Value const &v) {
	require(v.is_object(), "test case is not an object");
	TestCase tc;
	tc.name = get_str(v, "name");
	tc.desc = get_str(v, "desc");
	tc.kind = get_str(v, "kind");
	tc.code = get_str(v, "code");
	tc.expect = get_str(v, "expect");
	tc.skip = get_opt_bool(v, "skip").value_or(false);
	tc.syntax = get_opt_str(v, "syntax");
	tc.eval = get_opt_str(v, "eval");
	tc.result = get_opt_str(v, "result");
	tc.stage = get_opt_str(v, "stage");
	tc.lower = get_opt_bool(v, "lower");
	tc.issue = get_opt_str(v, "issue");
	tc.note = get_opt_str(v, "note");
	if (v.contains("modules")) {
		require(v["modules"].is_object(), "'modules' is not an object");
		for (auto const &[path, src] : v["modules"].as_object()) {
			require(src.is_string(), "module source is not a string");
			tc.modules[path] = src.as_string();
		}
	}
	require(!tc.name.empty(), "missing 'name'");
	require(!tc.kind.empty(), "missing 'kind'");
	require(!tc.expect.empty(), "missing 'expect'");
	return tc;
}

std::expected<std::vector<TestCase>, std::string> load_cases(
    std::filesystem::path const &file) {
	std::ifstream in(file);
	if (!in)
		return std::unexpected("cannot open " + file.string());
	std::ostringstream ss;
	ss << in.rdbuf();
	auto parsed = wesl::json::parse(ss.str());
	if (!parsed) {
		return std::unexpected(file.string() + ": offset " +
		                       std::to_string(parsed.error().offset) + ": " +
		                       parsed.error().message);
	}
	if (!parsed->is_array())
		return std::unexpected(file.string() + ": top level is not an array");
	std::vector<TestCase> cases;
	cases.reserve(parsed->as_array().size());
	for (auto const &item : parsed->as_array())
		cases.push_back(test_case_from_json(item));
	return cases;
}

std::vector<std::filesystem::path> discover_spec_files(
    std::filesystem::path const &dir) {
	std::vector<std::filesystem::path> files;
	std::error_code ec;
	for (auto const &entry : std::filesystem::directory_iterator(dir, ec)) {
		if (entry.is_regular_file() && entry.path().extension() == ".json")
			files.push_back(entry.path());
	}
	std::sort(files.begin(), files.end());
	return files;
}

// ---------------------------------------------------------------------------
// Case runner.
// ---------------------------------------------------------------------------

enum class Outcome { Pass, Fail, Skip };

struct CaseResult {
	Outcome outcome = Outcome::Pass;
	std::string detail;  // failure/skip explanation
};

bool expect_pass(TestCase const &tc) {
	return tc.expect == "pass";
}

/// Parse `a::b::c` into a ModulePath, mirroring Rust's `ModulePath::from_str`:
/// a leading `package` means the absolute (root) origin, leading
/// `self`/`super` components are relative origins, anything else is a
/// package origin.
wesl::ModulePath module_path_from_str(std::string const &s) {
	std::vector<std::string> parts;
	std::size_t pos = 0;
	while (pos <= s.size()) {
		auto const next = s.find("::", pos);
		parts.push_back(s.substr(
		    pos, next == std::string::npos ? std::string::npos : next - pos));
		if (next == std::string::npos)
			break;
		pos = next + 2;
	}
	if (parts.empty() || parts.front().empty())
		throw std::invalid_argument("invalid module path: " + s);
	std::vector<std::string> components(parts.begin() + 1, parts.end());
	wesl::PathOrigin origin;
	if (parts.front() == "package") {
		origin = wesl::AbsoluteOrigin{};
	} else if (parts.front() == "self") {
		origin = wesl::RelativeOrigin{0};
	} else if (parts.front() == "super") {
		std::size_t supers = 0;
		for (auto const &c : components) {
			if (c != "super")
				break;
			++supers;
		}
		components.erase(components.begin(),
		                 components.begin() + static_cast<std::ptrdiff_t>(supers));
		origin = wesl::RelativeOrigin{static_cast<int>(supers) + 1};
	} else {
		origin = wesl::PackageOrigin{parts.front()};
	}
	return wesl::ModulePath(std::move(origin), std::move(components));
}

std::string diag_message(wesl::Diagnostic const &d) {
	return d.error.message;
}

// ---- kind=syntax ----------------------------------------------------------
CaseResult run_syntax_case(TestCase const &tc) {
	std::string const kind = tc.syntax.value_or("declaration");
	bool parsed = false;
	std::string err;
	if (kind == "expression") {
		auto r = wesl::parse_expression(tc.code);
		parsed = r.has_value();
		if (!r)
			err = diag_message(r.error());
	} else if (kind == "statement") {
		auto r = wesl::parse_statement(tc.code);
		parsed = r.has_value();
		if (!r)
			err = diag_message(r.error());
	} else {  // "declaration" parses as a whole translation unit (as in wesl-rs)
		auto r = wesl::parse_translation_unit(tc.code);
		parsed = r.has_value();
		if (!r)
			err = diag_message(r.error());
	}
	if (parsed == expect_pass(tc))
		return {Outcome::Pass, {}};
	if (parsed)
		return {Outcome::Fail, "expected Fail, got Pass"};
	return {Outcome::Fail, "expected Pass, got Fail (" + err + ")"};
}

// ---- kind=context ---------------------------------------------------------
CaseResult run_context_case(TestCase const &tc) {
	if (tc.lower.value_or(false)) {
		return {Outcome::Skip,
		        "warning: lower=true unsupported by this harness, skipping"};
	}
	auto parsed = wesl::parse_translation_unit(tc.code);
	if (!parsed)
		return {Outcome::Fail, "parse failed: " + diag_message(parsed.error())};
	wesl::TranslationUnit module = std::move(*parsed);
	wesl::retarget_idents(module);
	auto valid = wesl::validate_wesl(module);
	bool ok = valid.has_value();
	if (ok == expect_pass(tc))
		return {Outcome::Pass, {}};
	if (ok)
		return {Outcome::Fail, "expected Fail, got Pass"};
	return {Outcome::Fail,
	        "expected Pass, got Fail (" + diag_message(valid.error()) + ")"};
}

// ---- kind=modules ---------------------------------------------------------
/// Manual port of the wesl-rs compile pipeline (pass/compile.rs +
/// CompilationPass in frontend.rs) for a VirtualResolver, with
/// CompileOptions defaults except strip=KeepMainModule.
std::expected<wesl::TranslationUnit, std::string> compile_modules_case(
    TestCase const &tc) {
	wesl::VirtualResolver resolver;
	for (auto const &[path_str, src] : tc.modules)
		resolver.add_module(module_path_from_str(path_str), src);
	wesl::ModulePath const main_path = wesl::ModulePath::new_root();
	resolver.add_module(main_path, tc.code);

	wesl::CompileOptions const options = [] {
		wesl::CompileOptions o;
		o.strip = wesl::KeepMainModule{};
		return o;
	}();

	// CompilationPass::load_module: resolve + parse + condcomp + retarget +
	// validate_wesl.
	auto load_module = [&](wesl::ModulePath const &path)
	    -> std::expected<wesl::TranslationUnit, std::string> {
		auto source = resolver.resolve_source(path);
		if (!source)
			return std::unexpected("resolve " + wesl::to_string(path) + ": " +
			                       source.error().to_error().message);
		auto parsed = wesl::parse_translation_unit(*source);
		if (!parsed)
			return std::unexpected("parse " + wesl::to_string(path) + ": " +
			                       diag_message(parsed.error()));
		wesl::TranslationUnit module = std::move(*parsed);
		if (options.condcomp) {
			if (auto r = wesl::condcomp(module, options.features); !r)
				return std::unexpected("condcomp " + wesl::to_string(path) + ": " +
				                       r.error().message);
		}
		wesl::retarget_idents(module);
		if (options.validate) {
			if (auto r = wesl::validate_wesl(module); !r)
				return std::unexpected("validate " + wesl::to_string(path) + ": " +
				                       diag_message(r.error()));
		}
		return module;
	};

	// pass/compile.rs `compile`: fixpoint usage analysis.
	auto main_tu = load_module(main_path);
	if (!main_tu)
		return std::unexpected(main_tu.error());

	std::vector<wesl::Module> modules;
	modules.push_back(wesl::Module::create(main_path, std::move(*main_tu)));

	std::unordered_map<wesl::Ident, wesl::Visibility> main_entrypoints;
	if (!options.strip.has_value() ||
	    std::holds_alternative<wesl::KeepMainModule>(*options.strip)) {
		for (auto const &decl : modules.front().syntax.global_declarations) {
			if (auto ident = wesl::detail::global_decl_ident(decl.node_ref())) {
				main_entrypoints.emplace(*ident, wesl::Visibility::Private);
			}
		}
	} else if (std::holds_alternative<wesl::KeepPipelineVisible>(
	               *options.strip)) {
		for (auto const &ident : wesl::detail::entry_points(modules.front().syntax))
			main_entrypoints.emplace(ident, wesl::Visibility::Private);
	} else {
		for (auto const &name :
		     std::get<std::vector<std::string>>(*options.strip)) {
			auto ident = wesl::detail::decl_ident(modules.front().syntax, name);
			if (!ident)
				return std::unexpected("strip declaration not found: " + name);
			main_entrypoints.emplace(*ident, wesl::Visibility::Private);
		}
	}

	wesl::UsedItems used_items;
	wesl::UsedItems to_analyze;
	(void)to_analyze.insert_module(main_path, std::move(main_entrypoints));

	bool const ignore_visibility = !options.visibility;
	while (true) {
		wesl::UsedItems next_to_analyze;
		for (auto const &[path, items_to_analyze] : to_analyze.used_items) {
			wesl::ModulePath const canonical = resolver.canonical_path(path);
			wesl::Module *module = nullptr;
			for (auto &m : modules) {
				if (m.path == canonical) {
					module = &m;
					break;
				}
			}
			if (module == nullptr) {
				auto tu = load_module(canonical);
				if (!tu)
					return std::unexpected(tu.error());
				modules.push_back(wesl::Module::create(canonical, std::move(*tu)));
				module = &modules.back();
			}
			if (auto r = wesl::module_usage_analysis(
			        *module, used_items, next_to_analyze, ignore_visibility);
			    !r) {
				return std::unexpected("usage analysis " + wesl::to_string(canonical) +
				                       ": " + r.error().to_error().message);
			}
			if (!options.strip.has_value()) {
				for (auto const &decl : module->syntax.global_declarations) {
					if (auto ident = wesl::detail::global_decl_ident(decl.node_ref())) {
						if (auto r = wesl::usage_analysis(
						        *module, ident->name(),
						        wesl::detail::global_decl_visibility(decl.node_ref()),
						        used_items, next_to_analyze, ignore_visibility);
						    !r) {
							return std::unexpected("usage analysis: " +
							                       r.error().to_error().message);
						}
					}
				}
			}
			for (auto const &[item, min_vis] : items_to_analyze) {
				if (auto r =
				        wesl::usage_analysis(*module, item.name(), min_vis, used_items,
				                             next_to_analyze, ignore_visibility);
				    !r) {
					return std::unexpected("usage analysis " +
					                       wesl::to_string(canonical) + ": " +
					                       r.error().to_error().message);
				}
			}
		}
		if (next_to_analyze.is_empty())
			break;
		to_analyze = std::move(next_to_analyze);
	}

	// CompilationPass::link.
	wesl::retarget_modules(modules, used_items, resolver);
	auto mangler = wesl::make_mangler(options.mangler);
	for (auto &module : modules) {
		if (!options.mangle_main && module.path == main_path)
			continue;
		wesl::mangle_module(module.syntax, module.path, *mangler);
	}
	wesl::TranslationUnit result =
	    wesl::link(modules, options.strip.has_value()
	                            ? std::optional<wesl::UsedItems>(used_items)
	                            : std::nullopt);
	if (options.validate) {
		if (auto r = wesl::validate_wgsl(result); !r)
			return std::unexpected("validate_wgsl: " + diag_message(r.error()));
	}
	return result;
}

CaseResult run_modules_case(TestCase const &tc) {
	auto compiled = compile_modules_case(tc);
	if (!tc.result.has_value()) {
		// expect=fail: pass iff compilation errored.
		if (!compiled.has_value() && !expect_pass(tc))
			return {Outcome::Pass, {}};
		if (!compiled.has_value())
			return {Outcome::Fail, "unexpected compile error: " + compiled.error()};
		return {Outcome::Fail,
		        "expected Fail, got Pass (`" + wesl::to_string(*compiled) + "`)"};
	}
	auto expected = wesl::parse_translation_unit(*tc.result);
	if (!expected)
		return {Outcome::Fail,
		        "cannot parse 'result' field: " + diag_message(expected.error())};
	if (!compiled.has_value()) {
		if (!expect_pass(tc))
			return {Outcome::Pass, {}};
		return {Outcome::Fail,
		        "expected Pass, got compile error (" + compiled.error() + ")"};
	}
	if (!expect_pass(tc))
		return {Outcome::Fail,
		        "expected Fail, got Pass (`" + wesl::to_string(*compiled) + "`)"};
	wesl::sort_declarations(*compiled);
	wesl::sort_declarations(*expected);
	std::string const got = wesl::to_string(*compiled);
	std::string const want = wesl::to_string(*expected);
	if (got == want)
		return {Outcome::Pass, {}};
	return {Outcome::Fail, "expected `" + want + "`, got `" + got + "`"};
}

// ---- kind=eval ------------------------------------------------------------
CaseResult run_eval_case(TestCase const &) {
	return {Outcome::Skip,
	        "note: kind=eval skipped (no const evaluator in this harness)"};
}

CaseResult run_case(TestCase const &tc) {
	if (tc.kind == "syntax")
		return run_syntax_case(tc);
	if (tc.kind == "context")
		return run_context_case(tc);
	if (tc.kind == "modules")
		return run_modules_case(tc);
	if (tc.kind == "eval")
		return run_eval_case(tc);
	return {Outcome::Fail, "unknown kind: " + tc.kind};
}

}  // namespace

int main(int argc, char **argv) {
	namespace fs = std::filesystem;
	// The default corpus lives in the sibling wesl-rs checkout; CMake passes
	// its absolute path so the harness also works when it is run from the
	// build directory (e.g. through ctest).
#ifndef WESL_SPEC_TESTS_DIR
#define WESL_SPEC_TESTS_DIR "../wesl-rs/crates/wesl-test/spec-tests"
#endif
	fs::path const dir =
	    argc > 1 ? fs::path(argv[1]) : fs::path(WESL_SPEC_TESTS_DIR);

	std::error_code ec;
	if (!fs::is_directory(dir, ec)) {
		std::cerr << "error: spec-test directory not found: " << dir << '\n';
		return 2;
	}

	auto const files = discover_spec_files(dir);

	struct LoadedFile {
		fs::path path;
		std::vector<TestCase> cases;
	};
	std::vector<LoadedFile> loaded;
	std::size_t total = 0;
	std::size_t file_errors = 0;
	for (auto const &f : files) {
		auto cases = load_cases(f);
		if (!cases) {
			std::cerr << "PARSE FAIL " << f.filename().string() << ": "
			          << cases.error() << '\n';
			++file_errors;
			continue;
		}
		total += cases->size();
		loaded.push_back({f, std::move(*cases)});
	}
	std::cout << "loaded " << total << " cases from " << loaded.size()
	          << " files\n";

	std::size_t passed = 0, failed = 0, skipped = 0;
	std::map<std::string, std::size_t> per_kind_passed, per_kind_failed,
	    per_kind_skipped;
	for (auto const &lf : loaded) {
		for (auto const &tc : lf.cases) {
			CaseResult r =
			    tc.skip ? CaseResult{Outcome::Skip, "skip flag"} : run_case(tc);
			std::string const file = lf.path.filename().string();
			switch (r.outcome) {
				case Outcome::Pass:
					++passed;
					++per_kind_passed[tc.kind];
					std::cout << "[PASS] " << tc.name << '\n';
					break;
				case Outcome::Skip:
					++skipped;
					++per_kind_skipped[tc.kind];
					std::cout << "[SKIP] " << tc.name << " (" << file << ")"
					          << (r.detail.empty() ? "" : ": " + r.detail) << '\n';
					break;
				case Outcome::Fail:
					++failed;
					++per_kind_failed[tc.kind];
					std::cout << "[FAIL] " << tc.name << " (" << file << ")"
					          << (r.detail.empty() ? "" : ": " + r.detail) << '\n';
					break;
			}
		}
	}

	std::cout << "per-kind:";
	for (auto const &kind : {"syntax", "context", "modules", "eval", "other"}) {
		auto p = per_kind_passed.find(kind);
		auto f = per_kind_failed.find(kind);
		auto s = per_kind_skipped.find(kind);
		if (p == per_kind_passed.end() && f == per_kind_failed.end() &&
		    s == per_kind_skipped.end())
			continue;
		std::cout << " " << kind << "="
		          << (p != per_kind_passed.end() ? p->second : 0) << "p/"
		          << (f != per_kind_failed.end() ? f->second : 0) << "f/"
		          << (s != per_kind_skipped.end() ? s->second : 0) << "s";
	}
	std::cout << "\nsummary: " << passed << " passed, " << failed << " failed, "
	          << skipped << " skipped, " << file_errors << " file parse errors, "
	          << total << " total\n";
	return (failed == 0 && file_errors == 0) ? 0 : 1;
}
