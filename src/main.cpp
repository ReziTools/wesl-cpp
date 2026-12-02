// The wesl-cpp command-line interface: a drop-in replacement for the
// wesl-rs `wesl-cli` binary (ported from
// wesl-rs/crates/wesl-cli/src/main.rs).
//
// Subcommands: check, compile, eval, exec, package.
//
// `check` and `compile` are fully functional (built on wesl/frontend.hpp).
// `eval`, `exec` and `package` parse their arguments exactly like the Rust
// CLI (usage errors exit with code 2), but the WESL const interpreter and
// the package code generator are out of scope for wesl-cpp: they print a
// clean error to stderr and exit 0.
//
// Exit codes: 0 on success and on runtime errors (errors are reported on
// stderr), 2 on usage errors (clap-style messages on stderr).
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <unistd.h>  // for isatty

#include <wesl/display.hpp>     // for to_string
#include <wesl/error.hpp>       // for Diagnostic
#include <wesl/frontend.hpp>    // for Compiler, compile_file
#include <wesl/options.hpp>     // for CompileOptions, Feature, ManglerKind
#include <wesl/parser.hpp>      // for parse_translation_unit, parse_expression
#include <wesl/pass_link.hpp>   // for validate_wesl, validate_wgsl
#include <wesl/pass_usage.hpp>  // for retarget_idents
#include <wesl/resolver.hpp>    // for Router, StandardResolver, VirtualResolver
#include <wesl/syntax.hpp>      // for ModulePath, AbsoluteOrigin

namespace {

constexpr char const *kBinName = "wesl";
constexpr char const *kVersion = "0.1.0";

// ---------------------------------------------------------------------------
// Tiny clap-style argument parser
// ---------------------------------------------------------------------------

/// A usage error: the fully rendered stderr message; exit code 2.
struct UsageError {
	std::string text;
};

/// Cursor over the argument tokens of one subcommand invocation.
struct Cursor {
	std::string usage;  // e.g. "wesl compile [OPTIONS] [file]"
	std::vector<std::string> args;
	std::size_t i = 0;
	bool options_ended = false;  // set after `--`

	[[nodiscard]] bool done() const { return i >= args.size(); }
	[[nodiscard]] std::string const &peek() const { return args.at(i); }
	std::string take() { return args.at(i++); }

	/// Whether the next token can be a positional value (not an option).
	[[nodiscard]] bool at_value() const {
		return !done() && (options_ended || peek() == "-" || peek()[0] != '-');
	}

	[[noreturn]] void fail(std::string const &msg) const {
		throw UsageError{"error: " + msg + "\n\nUsage: " + usage +
		                 "\n\nFor more information, try '--help'.\n"};
	}

	[[noreturn]] void fail_missing_value(std::string const &display) const {
		fail("a value is required for '" + display + "' but none was supplied");
	}

	/// If the next token is `--name` or `--name=value`, consume it and return
	/// the inline value (std::nullopt if the token does not match).
	std::optional<std::optional<std::string>> match_long(
	    std::string const &name) {
		if (done() || !peek().starts_with("--") || peek() == "--") {
			return std::nullopt;
		}
		std::string const body = peek().substr(2);
		std::size_t const eq = body.find('=');
		std::string const key = eq == std::string::npos ? body : body.substr(0, eq);
		if (key != name) {
			return std::nullopt;
		}
		take();
		if (eq == std::string::npos) {
			return std::optional<std::string>{};
		}
		return body.substr(eq + 1);
	}

	/// Value of a value-taking option: the inline value if present, otherwise
	/// the next token. `matched` is the result of `match_long` (already known
	/// to match). `display` is used in error messages (e.g. "--root <root>").
	[[nodiscard]] std::string value_or_next(
	    std::optional<std::optional<std::string>> const &matched,
	    std::string const &display) {
		if (matched.has_value() && matched->has_value()) {
			return **matched;
		}
		if (!at_value()) {
			fail_missing_value(display);
		}
		return take();
	}

	/// Require the next token to be exactly the long flag `--name`.
	bool match_flag(std::string const &name) {
		auto const m = match_long(name);
		if (!m.has_value()) {
			return false;
		}
		if (m->has_value()) {
			fail("unexpected value '" + **m + "' for '--" + name +
			     "' found, but the option does not take a value");
		}
		return true;
	}
};

/// What a processed token asked the caller to do.
enum class Action { Continue, Help, Version, Positional };

// ---------------------------------------------------------------------------
// Shared compile options (CompOptsArgs in wesl-cli main.rs)
// ---------------------------------------------------------------------------

struct CompOptsArgs {
	wesl::ManglerKind mangler = wesl::ManglerKind::Escape;
	bool no_sourcemap = false;
	bool no_imports = false;
	bool no_cond_comp = false;
	bool no_visibility = false;
	bool generics = false;
	bool no_strip = false;
	bool lower = false;
	bool no_validate = false;
	bool mangle_main = false;
	std::vector<std::pair<std::string, wesl::Feature>> features;
	wesl::Feature feature_default = wesl::Feature::Disable;
	std::optional<std::string> root;
	std::vector<std::pair<std::string, std::string>> constants;
};

[[nodiscard]] auto parse_mangler_kind(std::string const &s)
    -> std::optional<wesl::ManglerKind> {
	if (s == "escape") {
		return wesl::ManglerKind::Escape;
	}
	if (s == "hash") {
		return wesl::ManglerKind::Hash;
	}
	if (s == "unicode") {
		return wesl::ManglerKind::Unicode;
	}
	if (s == "none") {
		return wesl::ManglerKind::None;
	}
	return std::nullopt;
}

[[nodiscard]] auto parse_feature(std::string const &s)
    -> std::optional<wesl::Feature> {
	if (s == "enable" || s == "true") {
		return wesl::Feature::Enable;
	}
	if (s == "disable" || s == "false") {
		return wesl::Feature::Disable;
	}
	if (s == "keep") {
		return wesl::Feature::Keep;
	}
	if (s == "error") {
		return wesl::Feature::Error;
	}
	return std::nullopt;
}

/// Split `s` on the first '=' (Rust's `parse_key_val_opt`).
[[nodiscard]] auto split_key_val_opt(std::string const &s)
    -> std::pair<std::string, std::optional<std::string>> {
	auto const pos = s.find('=');
	if (pos == std::string::npos) {
		return {s, std::nullopt};
	}
	return {s.substr(0, pos), s.substr(pos + 1)};
}

/// Split `s` on the first '='; missing '=' is an error (Rust's
/// `parse_key_val`).
[[nodiscard]] auto split_key_val(Cursor &c, std::string const &s)
    -> std::pair<std::string, std::string> {
	auto const pos = s.find('=');
	if (pos == std::string::npos) {
		c.fail("missing equal sign after `" + s + "`");
	}
	return {s.substr(0, pos), s.substr(pos + 1)};
}

/// Parse a `-D`/`--feature` value `NAME[=enable|disable|keep|error]`
/// (Rust's `parse_key_val_opt::<String, ClapFeature>`).
void parse_feature_flag(Cursor &c,
                        std::string const &v,
                        CompOptsArgs &opts,
                        std::string const &display) {
	auto [name, val] = split_key_val_opt(v);
	if (val.has_value() && !parse_feature(*val)) {
		c.fail("invalid value '" + *val + "' for '" + display +
		       "': not a valid feature value, expected `enable`, `disable`, "
		       "`keep` or `error`");
	}
	opts.features.emplace_back(
	    name, val.has_value() ? *parse_feature(*val) : wesl::Feature::Enable);
}

/// Handle one long-option token of the shared compile options. Returns true
/// if the token was recognized and consumed, false if it is not a comp opt.
/// Throws UsageError on invalid values.
bool parse_comp_opt_long(Cursor &c, CompOptsArgs &opts) {
	if (auto m = c.match_long("mangler")) {
		std::string const v = c.value_or_next(m, "--mangler <mangler>");
		auto const kind = parse_mangler_kind(v);
		if (!kind) {
			c.fail("invalid value '" + v +
			       "' for '--mangler <mangler>'"
			       " [possible values: escape, hash, unicode, none]");
		}
		opts.mangler = *kind;
	} else if (c.match_flag("no-sourcemap")) {
		opts.no_sourcemap = true;
	} else if (c.match_flag("no-imports")) {
		opts.no_imports = true;
	} else if (c.match_flag("no-cond-comp")) {
		opts.no_cond_comp = true;
	} else if (c.match_flag("no-visibility")) {
		opts.no_visibility = true;
	} else if (c.match_flag("generics")) {
		opts.generics = true;
	} else if (c.match_flag("no-strip")) {
		opts.no_strip = true;
	} else if (c.match_flag("lower")) {
		opts.lower = true;
	} else if (c.match_flag("no-validate")) {
		opts.no_validate = true;
	} else if (c.match_flag("mangle-main")) {
		opts.mangle_main = true;
	} else if (auto mf = c.match_long("feature")) {
		std::string const v = c.value_or_next(
		    mf, "--feature <NAME | NAME=[enable, disable, keep, error]>");
		parse_feature_flag(
		    c, v, opts, "--feature <NAME | NAME=[enable, disable, keep, error]>");
	} else if (auto mfd = c.match_long("feature-default")) {
		std::string const v =
		    c.value_or_next(mfd, "--feature-default <feature-default>");
		auto const f = parse_feature(v);
		if (!f) {
			c.fail("invalid value '" + v +
			       "' for '--feature-default "
			       "<feature-default>' [possible values: enable, disable, "
			       "keep, error]");
		}
		opts.feature_default = *f;
	} else if (auto mr = c.match_long("root")) {
		opts.root = c.value_or_next(mr, "--root <root>");
	} else if (auto mc = c.match_long("constant")) {
		std::string const v = c.value_or_next(mc, "--constant <NAME=LITERAL>");
		opts.constants.push_back(split_key_val(c, v));
	} else {
		return false;
	}
	return true;
}

/// Handle a `-D...` short option found at char position `k` of token `tok`:
/// consumes the whole token. `tok` must still be the current token.
void parse_short_D(Cursor &c,
                   std::string const &tok,
                   std::size_t k,
                   CompOptsArgs &opts) {
	std::string rest = tok.substr(k + 1);
	if (!rest.empty() && rest[0] == '=') {
		rest = rest.substr(1);
	}
	c.take();  // consume the -D token itself
	std::string v;
	if (rest.empty()) {
		if (!c.at_value()) {
			c.fail_missing_value(
			    "--feature <NAME | NAME=[enable, disable, keep, error]>");
		}
		v = c.take();
	} else {
		v = rest;
	}
	parse_feature_flag(c, v, opts,
	                   "-D <NAME | NAME=[enable, disable, keep, error]>");
}

/// Shared per-token dispatch for the subcommands that take the compile
/// options (compile, eval, exec). Handles `--`, `-h`/`--help`,
/// `-V`/`--version`, `-D` and the comp opts. Returns:
///   Action::Help / Action::Version if one was seen (token consumed),
///   Action::Continue if an option was consumed,
///   Action::Positional if the next token is a positional (not consumed).
/// `extra` is a callback for subcommand-specific long options, returning true
/// if it consumed the token.
template <typename Extra>
Action parse_shared_token(Cursor &c,
                          CompOptsArgs &opts,
                          Extra &&extra,
                          bool allow_short_b,
                          bool &binary) {
	std::string const &tok = c.peek();
	if (tok == "--") {
		c.take();
		c.options_ended = true;
		return Action::Continue;
	}
	if (tok.starts_with("--") && tok.size() > 2) {
		if (c.match_long("help").has_value()) {
			return Action::Help;
		}
		if (c.match_long("version").has_value()) {
			return Action::Version;
		}
		if (extra(c)) {
			return Action::Continue;
		}
		if (parse_comp_opt_long(c, opts)) {
			return Action::Continue;
		}
		c.fail("unexpected argument '" + tok + "' found");
	}
	if (tok.size() >= 2 && tok[0] == '-' && tok != "-") {
		bool consumed_by_D = false;
		for (std::size_t k = 1; k < tok.size(); ++k) {
			char const ch = tok[k];
			if (ch == 'h') {
				c.take();
				return Action::Help;
			}
			if (ch == 'V') {
				c.take();
				return Action::Version;
			}
			if (allow_short_b && ch == 'b') {
				binary = true;
				continue;
			}
			if (ch == 'D') {
				parse_short_D(c, tok, k, opts);
				consumed_by_D = true;
				break;
			}
			c.fail(std::string("unexpected argument '-") + ch + "' found");
		}
		if (!consumed_by_D) {
			c.take();
		}
		return Action::Continue;
	}
	return Action::Positional;
}

/// Convert the parsed CLI options into `wesl::CompileOptions` (mirrors
/// `TryFrom<&CompOptsArgs> for CompileOptions`). Validates `--constant`
/// literals (a runtime error in the Rust CLI, reported on stderr).
[[nodiscard]] auto to_compile_options(CompOptsArgs const &opts,
                                      std::string &error)
    -> wesl::CompileOptions {
	wesl::CompileOptions options;
	options.imports = !opts.no_imports;
	options.condcomp = !opts.no_cond_comp;
	options.visibility = !opts.no_visibility;
	options.generics = opts.generics;
	options.strip =
	    !opts.no_strip
	        ? std::optional<wesl::StrippingOptions>(wesl::KeepPipelineVisible{})
	        : std::nullopt;
	options.lower = opts.lower;
	options.validate = !opts.no_validate;
	options.sourcemap = !opts.no_sourcemap;
	options.mangle_main = opts.mangle_main;
	options.mangler = opts.mangler;
	options.features.default_feature = opts.feature_default;
	for (auto const &[name, value] : opts.features) {
		options.features.set(name, value);
	}
	for (auto const &[name, literal] : opts.constants) {
		// the Rust CLI parses the literal as a `LiteralExpression` here
		auto const parsed = wesl::parse_expression(literal);
		bool const ok =
		    parsed.has_value() &&
		    std::holds_alternative<wesl::LiteralExpression>(parsed->node_ref());
		if (!ok) {
			error = "invalid constant literal `" + literal + "` for constant `" +
			        name + "`";
			return options;
		}
		options.constants[name] = literal;
	}
	return options;
}

// ---------------------------------------------------------------------------
// Help texts (clap-style)
// ---------------------------------------------------------------------------

std::string const kCompOptsHelp =
    R"(      --mangler <mangler>              Name mangling strategy [default: escape] [possible values: escape, hash, unicode, none]
      --no-sourcemap                   Show nicer error messages by computing a sourcemap
      --no-imports                     Disable imports
      --no-cond-comp                   Disable conditional compilation
      --no-visibility                  Disable visibility (public and private keywords)
      --generics                       Enable generics
      --no-strip                       Disable stripping unused declarations
      --lower                          Enable lowering output to compatibility-mode WGSL
      --no-validate                    Disable performing validation checks
      --mangle-main                    Enable mangling of declarations in the main module.
  -D, --feature <NAME | NAME=[enable, disable, keep, error]>
                                       Set a conditional compilation feature flag. Can be repeated
      --feature-default <feature-default>
                                       Default behavior for unspecified conditional compilation features [default: disable] [possible values: enable, disable, keep, error]
      --root <root>                    Package root directory for `package::` imports. Defaults to the parent directory of the main module.
      --constant <NAME=LITERAL>        Literal constants in the `constants` virtual module.
)";

std::string const kTopHelp = R"(CLI for the WESL compiler

Usage: wesl <COMMAND>

Commands:
  check    Check correctness of the source file
  compile  Parse the source and convert it back to code from the syntax tree
  eval     Evaluate a const-expression
  exec     Execute a WGSL shader function on the CPU
  package  Generate a publishable Cargo package from WESL source code
  help     Print this message or the help of the given subcommand(s)

Options:
  -h, --help     Print help
  -V, --version  Print version
)";

std::string const kCheckHelp = R"(Check correctness of the source file

Usage: wesl check [OPTIONS] [file]

Arguments:
  [file]  WGSL file entry point

Options:
      --kind <kind>  Input file type (wgsl or wesl) [default: wesl] [possible values: wgsl, wesl]
  -h, --help         Print help
  -V, --version      Print version
)";

std::string const kCompileHelp =
    std::string(
        R"(Parse the source and convert it back to code from the syntax tree

Usage: wesl compile [OPTIONS] [file]

Arguments:
  [file]  WESL file entry point

Options:
)") +
    kCompOptsHelp + R"(  -h, --help     Print help
  -V, --version  Print version
)";

std::string const kEvalHelp =
    std::string(R"(Evaluate a const-expression

Usage: wesl eval [OPTIONS] <expr>

Arguments:
  <expr>  Const-expression to evaluate

Options:
)") +
    kCompOptsHelp +
    R"(  -b, --binary              Output as binary (WGSL memory representation) for storable types
      --file <file>         Optional WESL entrypoint module to evaluate the expression into
  -h, --help                Print help
  -V, --version             Print version

Note: `eval` is not yet implemented in wesl-cpp (the WESL const interpreter
is out of scope in this port); arguments are parsed, but running the command
prints an error to stderr and exits 0.
)";

std::string const kExecHelp =
    std::string(R"(Execute a WGSL shader function on the CPU

Usage: wesl exec [OPTIONS] [file]

Arguments:
  [file]  WESL entrypoint module to evaluate the expression into

Options:
)") +
    kCompOptsHelp +
    R"(      --resource <resource>              Bound resources. Only buffer bindings are supported at the moment. Syntax: colon-separated group,binding,binding_type,path Example: 0:0:storage:./my_buffer.bin - group and binding are @group and @binding numbers - binding_type is the `GPUBufferBindingType` (uniform, storage, read-only-storage) - path is a path to a binary file of the buffer contents
      --override <NAME=EXPRESSION>       Pipeline-overridable constants.
      --builtin <NAME=EXPRESSION>        Builtin inputs, accessed with `@builtin(name)` in shader entry points.
      --location <INDEX=EXPRESSION>      values for I/O locations, accessed with `@location(id)` in shader entry points.
  -b, --out-binary                       Output as binary (WGSL memory representation) for storable types
      --entrypoint <entrypoint>          Function name to execute [default: main]
  -h, --help                             Print help
  -V, --version                          Print version

Note: `exec` is not yet implemented in wesl-cpp (the WESL const interpreter
is out of scope in this port); arguments are parsed, but running the command
prints an error to stderr and exits 0.
)";

std::string const kPackageHelp =
    R"(Generate a publishable Cargo package from WESL source code

Usage: wesl package <name> <dir>

Arguments:
  <name>  name of the generated crate
  <dir>   directory containing the .wesl shader files

Options:
  -h, --help     Print help
  -V, --version  Print version

Note: `package` is not yet implemented in wesl-cpp (the package code
generator is out of scope in this port); arguments are parsed, but running
the command prints an error to stderr and exits 0.
)";

// ---------------------------------------------------------------------------
// Input handling (file_or_source in wesl-cli main.rs)
// ---------------------------------------------------------------------------

[[nodiscard]] auto read_file(std::string const &path)
    -> std::optional<std::string> {
	std::ifstream in(path, std::ios::binary);
	if (!in) {
		return std::nullopt;
	}
	std::ostringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

[[nodiscard]] auto read_stdin() -> std::string {
	std::ostringstream ss;
	ss << std::cin.rdbuf();
	return ss.str();
}

enum class InputKind { File, Source, Empty };

struct Input {
	InputKind kind = InputKind::Empty;
	std::string file;    // for InputKind::File
	std::string source;  // for InputKind::Source
};

/// `file_or_source`: a positional file if given, stdin when it is not a TTY,
/// otherwise "no input".
[[nodiscard]] auto file_or_source(std::optional<std::string> const &file)
    -> Input {
	if (file.has_value()) {
		return Input{InputKind::File, *file, {}};
	}
	if (isatty(STDIN_FILENO) != 0) {
		return Input{};
	}
	return Input{InputKind::Source, {}, read_stdin()};
}

// ---------------------------------------------------------------------------
// run_compile (wesl-cli main.rs)
// ---------------------------------------------------------------------------

[[nodiscard]] auto run_compile(CompOptsArgs const &cli_opts, Input const &input)
    -> std::expected<wesl::CompileResult, wesl::Diagnostic> {
	std::string error;
	wesl::CompileOptions const options = to_compile_options(cli_opts, error);
	if (!error.empty()) {
		wesl::Diagnostic diag;
		diag.error = wesl::Error{.kind = wesl::ErrorKind::Custom,
		                         .message = std::move(error)};
		return std::unexpected(std::move(diag));
	}

	if (input.kind == InputKind::File) {
		std::filesystem::path const path(input.file);
		std::filesystem::path const base =
		    cli_opts.root.has_value() ? std::filesystem::path(*cli_opts.root)
				                          : path.parent_path();
		std::string const name = path.filename().replace_extension().string();
		wesl::ModulePath const main_path(wesl::AbsoluteOrigin{}, {name});
		auto resolver = std::make_shared<wesl::StandardResolver>(base);
		for (auto const &[name_c, literal] : options.constants) {
			resolver->add_constant(name_c, literal);
		}
		wesl::Compiler const compiler(options, std::move(resolver));
		return compiler.compile_module(main_path);
	}

	if (input.kind == InputKind::Source) {
		std::error_code ec;
		auto const base = std::filesystem::current_path(ec);
		wesl::ModulePath const path(wesl::AbsoluteOrigin{}, {"stdin"});
		wesl::VirtualResolver virtual_resolver;
		virtual_resolver.add_module(wesl::ModulePath::new_root(), input.source);
		wesl::Router router;
		router.mount_resolver(path, std::move(virtual_resolver));
		auto fallback = std::make_unique<wesl::StandardResolver>(base);
		for (auto const &[name_c, literal] : options.constants) {
			fallback->add_constant(name_c, literal);
		}
		router.mount_fallback_resolver(std::move(fallback));
		auto resolver = std::make_shared<wesl::Router>(std::move(router));
		wesl::Compiler const compiler(options, std::move(resolver));
		return compiler.compile_module(path);
	}

	// no input: compile an empty module (Rust: CompileResult::default())
	wesl::VirtualResolver virtual_resolver;
	virtual_resolver.add_module(wesl::ModulePath::new_root(), "");
	wesl::Compiler const compiler(
	    options,
	    std::make_shared<wesl::VirtualResolver>(std::move(virtual_resolver)));
	return compiler.compile_module(wesl::ModulePath::new_root());
}

// ---------------------------------------------------------------------------
// Subcommand implementations
// ---------------------------------------------------------------------------

/// `wesl check`: parse + retarget_idents + validate_wesl/validate_wgsl,
/// print "OK" on success. Runtime errors go to stderr, exit code stays 0.
int cmd_check(std::vector<std::string> args) {
	Cursor c{"wesl check [OPTIONS] [file]", std::move(args)};
	std::string kind = "wesl";
	std::optional<std::string> file;
	while (!c.done()) {
		std::string const &tok = c.peek();
		if (tok == "--") {
			c.take();
			c.options_ended = true;
			continue;
		}
		if (tok.starts_with("--") && tok.size() > 2) {
			if (c.match_long("help").has_value()) {
				std::cout << kCheckHelp;
				return 0;
			}
			if (c.match_long("version").has_value()) {
				std::cout << kBinName << ' ' << kVersion << '\n';
				return 0;
			}
			if (auto m = c.match_long("kind")) {
				kind = c.value_or_next(m, "--kind <kind>");
				if (kind != "wgsl" && kind != "wesl") {
					c.fail("invalid value '" + kind +
					       "' for '--kind <kind>'"
					       " [possible values: wgsl, wesl]");
				}
				continue;
			}
			c.fail("unexpected argument '" + tok + "' found");
		}
		if (tok.size() >= 2 && tok[0] == '-' && tok != "-") {
			for (std::size_t k = 1; k < tok.size(); ++k) {
				char const ch = tok[k];
				if (ch == 'h') {
					std::cout << kCheckHelp;
					return 0;
				}
				if (ch == 'V') {
					std::cout << kBinName << ' ' << kVersion << '\n';
					return 0;
				}
				c.fail(std::string("unexpected argument '-") + ch + "' found");
			}
			c.take();
			continue;
		}
		if (file.has_value()) {
			c.fail("unexpected argument '" + tok + "' found");
		}
		file = c.take();
	}

	std::optional<std::string> source;
	if (file.has_value()) {
		source = read_file(*file);
		if (!source.has_value()) {
			std::cerr << "input file not found\n";
			return 0;
		}
	} else {
		source = read_stdin();
	}

	auto parsed = wesl::parse_translation_unit(*source);
	if (!parsed.has_value()) {
		std::cerr << parsed.error().with_source(*source).render();
		return 0;
	}
	wesl::TranslationUnit module = std::move(*parsed);
	wesl::retarget_idents(module);
	auto const valid = kind == "wgsl" ? wesl::validate_wgsl(module)
	                                  : wesl::validate_wesl(module);
	if (!valid.has_value()) {
		std::cerr << valid.error().with_source(*source).render();
		return 0;
	}
	std::cout << "OK\n";
	return 0;
}

/// `wesl compile`: compile and print the resulting WGSL to stdout.
int cmd_compile(std::vector<std::string> args) {
	Cursor c{"wesl compile [OPTIONS] [file]", std::move(args)};
	CompOptsArgs opts;
	bool binary = false;
	std::optional<std::string> file;
	while (!c.done()) {
		Action const a = parse_shared_token(
		    c, opts, [](Cursor &) { return false; }, false, binary);
		if (a == Action::Help) {
			std::cout << kCompileHelp;
			return 0;
		}
		if (a == Action::Version) {
			std::cout << kBinName << ' ' << kVersion << '\n';
			return 0;
		}
		if (a == Action::Positional) {
			if (file.has_value()) {
				c.fail("unexpected argument '" + c.peek() + "' found");
			}
			file = c.take();
		}
	}

	auto const result = run_compile(opts, file_or_source(file));
	if (!result.has_value()) {
		std::cerr << result.error().render();
		return 0;
	}
	std::cout << wesl::to_string(result->syntax) << '\n';
	return 0;
}

int cmd_eval(std::vector<std::string> args) {
	Cursor c{"wesl eval [OPTIONS] <expr>", std::move(args)};
	CompOptsArgs opts;
	bool binary = false;
	std::optional<std::string> file;
	auto const extra = [&](Cursor &cur) -> bool {
		if (cur.match_flag("binary")) {
			binary = true;
			return true;
		}
		if (auto m = cur.match_long("file")) {
			file = cur.value_or_next(m, "--file <file>");
			return true;
		}
		return false;
	};
	std::optional<std::string> expr;
	while (!c.done()) {
		Action const a = parse_shared_token(c, opts, extra, true, binary);
		if (a == Action::Help) {
			std::cout << kEvalHelp;
			return 0;
		}
		if (a == Action::Version) {
			std::cout << kBinName << ' ' << kVersion << '\n';
			return 0;
		}
		if (a == Action::Positional) {
			if (expr.has_value()) {
				c.fail("unexpected argument '" + c.peek() + "' found");
			}
			expr = c.take();
		}
	}
	if (!expr.has_value()) {
		throw UsageError{
		    "error: the following required arguments were not "
		    "provided:\n  <expr>\n\nUsage: wesl eval [OPTIONS] "
		    "<expr>\n\nFor more information, try '--help'.\n"};
	}
	static_cast<void>(binary);
	static_cast<void>(file);
	static_cast<void>(opts);
	std::cerr << "error: the `eval` subcommand is not yet implemented in "
	             "wesl-cpp (the WESL const interpreter is out of scope in this "
	             "port)\n";
	return 0;
}

/// Validate a `--resource` value (group:binding:type:path), mirroring the
/// `Binding::from_str` value parser of the Rust CLI.
void validate_resource(Cursor &c, std::string const &v) {
	std::vector<std::string> parts;
	std::size_t pos = 0;
	while (true) {
		auto const next = v.find(':', pos);
		parts.push_back(v.substr(
		    pos, next == std::string::npos ? std::string::npos : next - pos));
		if (next == std::string::npos) {
			break;
		}
		pos = next + 1;
	}
	auto const fail = [&](std::string const &why) {
		c.fail("invalid value '" + v + "' for '--resource <resource>': " + why);
	};
	if (parts.size() != 4) {
		fail("expected colon-separated group,binding,binding_type,path");
	}
	auto const parse_u32 =
	    [](std::string const &s) -> std::optional<std::uint32_t> {
		if (s.empty()) {
			return std::nullopt;
		}
		std::uint64_t value = 0;
		for (char const ch : s) {
			if (ch < '0' || ch > '9') {
				return std::nullopt;
			}
			value = value * 10 + static_cast<std::uint64_t>(ch - '0');
			if (value > 0xffffffffULL) {
				return std::nullopt;
			}
		}
		return static_cast<std::uint32_t>(value);
	};
	if (!parse_u32(parts[0])) {
		fail("failed to parse group: invalid digit found in string");
	}
	if (!parse_u32(parts[1])) {
		fail("failed to parse binding: invalid digit found in string");
	}
	static std::vector<std::string> const kBindingTypes = {
	    "uniform",
	    "storage",
	    "read-only-storage",
	    "filtering",
	    "non-filtering",
	    "comparison",
	    "float",
	    "unfilterable-float",
	    "sint",
	    "uint",
	    "depth",
	    "write-only",
	    "read-write",
	    "read-only",
	};
	if (std::find(kBindingTypes.begin(), kBindingTypes.end(), parts[2]) ==
	    kBindingTypes.end()) {
		fail("invalid resource binding type");
	}
	if (parts[3].empty()) {
		fail("missing data");
	}
}

int cmd_exec(std::vector<std::string> args) {
	Cursor c{"wesl exec [OPTIONS] [file]", std::move(args)};
	CompOptsArgs opts;
	bool binary = false;
	std::vector<std::string> resources;
	std::vector<std::pair<std::string, std::string>> overrides, builtins;
	std::vector<std::pair<std::uint32_t, std::string>> locations;
	std::string entrypoint = "main";
	std::optional<std::string> file;
	auto const extra = [&](Cursor &cur) -> bool {
		if (cur.match_flag("out-binary")) {
			binary = true;
			return true;
		}
		if (auto m = cur.match_long("resource")) {
			std::string const v = cur.value_or_next(m, "--resource <resource>");
			validate_resource(cur, v);
			resources.push_back(v);
			return true;
		}
		if (auto m = cur.match_long("override")) {
			std::string const v =
			    cur.value_or_next(m, "--override <NAME=EXPRESSION>");
			overrides.push_back(split_key_val(cur, v));
			return true;
		}
		if (auto m = cur.match_long("builtin")) {
			std::string const v = cur.value_or_next(m, "--builtin <NAME=EXPRESSION>");
			builtins.push_back(split_key_val(cur, v));
			return true;
		}
		if (auto m = cur.match_long("location")) {
			std::string const v =
			    cur.value_or_next(m, "--location <INDEX=EXPRESSION>");
			auto [index, expr] = split_key_val(cur, v);
			std::uint64_t value = 0;
			bool ok = !index.empty();
			for (char const ch : index) {
				if (ch < '0' || ch > '9') {
					ok = false;
					break;
				}
				value = value * 10 + static_cast<std::uint64_t>(ch - '0');
				if (value > 0xffffffffULL) {
					ok = false;
					break;
				}
			}
			if (!ok) {
				cur.fail("invalid value '" + v +
				         "' for '--location <INDEX=EXPRESSION>': invalid digit "
				         "found in string");
			}
			locations.emplace_back(static_cast<std::uint32_t>(value), expr);
			return true;
		}
		if (auto m = cur.match_long("entrypoint")) {
			entrypoint = cur.value_or_next(m, "--entrypoint <entrypoint>");
			return true;
		}
		return false;
	};
	while (!c.done()) {
		Action const a = parse_shared_token(c, opts, extra, true, binary);
		if (a == Action::Help) {
			std::cout << kExecHelp;
			return 0;
		}
		if (a == Action::Version) {
			std::cout << kBinName << ' ' << kVersion << '\n';
			return 0;
		}
		if (a == Action::Positional) {
			if (file.has_value()) {
				c.fail("unexpected argument '" + c.peek() + "' found");
			}
			file = c.take();
		}
	}
	static_cast<void>(resources);
	static_cast<void>(overrides);
	static_cast<void>(builtins);
	static_cast<void>(locations);
	static_cast<void>(binary);
	static_cast<void>(entrypoint);
	static_cast<void>(file);
	static_cast<void>(opts);
	std::cerr << "error: the `exec` subcommand is not yet implemented in "
	             "wesl-cpp (the WESL const interpreter is out of scope in this "
	             "port)\n";
	return 0;
}

int cmd_package(std::vector<std::string> args) {
	Cursor c{"wesl package <name> <dir>", std::move(args)};
	std::vector<std::string> positionals;
	while (!c.done()) {
		std::string const &tok = c.peek();
		if (tok == "--") {
			c.take();
			c.options_ended = true;
			continue;
		}
		if (tok.starts_with("--") && tok.size() > 2) {
			if (c.match_long("help").has_value()) {
				std::cout << kPackageHelp;
				return 0;
			}
			if (c.match_long("version").has_value()) {
				std::cout << kBinName << ' ' << kVersion << '\n';
				return 0;
			}
			c.fail("unexpected argument '" + tok + "' found");
		}
		if (tok.size() >= 2 && tok[0] == '-' && tok != "-") {
			for (std::size_t k = 1; k < tok.size(); ++k) {
				char const ch = tok[k];
				if (ch == 'h') {
					std::cout << kPackageHelp;
					return 0;
				}
				if (ch == 'V') {
					std::cout << kBinName << ' ' << kVersion << '\n';
					return 0;
				}
				c.fail(std::string("unexpected argument '-") + ch + "' found");
			}
		}
		positionals.push_back(c.take());
	}
	if (positionals.size() < 2) {
		std::string missing;
		if (positionals.empty()) {
			missing = "  <name>\n  <dir>";
		} else {
			missing = "  <dir>";
		}
		throw UsageError{
		    "error: the following required arguments were not "
		    "provided:\n" +
		    missing +
		    "\n\nUsage: wesl package <name> <dir>\n\nFor more "
		    "information, try '--help'.\n"};
	}
	if (positionals.size() > 2) {
		c.fail("unexpected argument '" + positionals[2] + "' found");
	}
	std::cerr << "error: the `package` subcommand is not yet implemented in "
	             "wesl-cpp (the package code generator is out of scope in this "
	             "port)\n";
	return 0;
}

}  // namespace

int main(int argc, char **argv) {
	std::vector<std::string> args;
	for (int i = 1; i < argc; ++i) {
		args.emplace_back(argv[i]);
	}
	try {
		if (args.empty()) {
			throw UsageError{
			    "error: the following required arguments were not "
			    "provided:\n  <COMMAND>\n\nUsage: wesl <COMMAND>\n\n"
			    "For more information, try '--help'.\n"};
		}
		std::string const cmd = args.front();
		args.erase(args.begin());

		// top-level options may precede the subcommand
		if (cmd == "-h" || cmd == "--help") {
			std::cout << kTopHelp;
			return 0;
		}
		if (cmd == "-V" || cmd == "--version") {
			std::cout << kBinName << ' ' << kVersion << '\n';
			return 0;
		}
		if (cmd == "help") {
			if (args.empty()) {
				std::cout << kTopHelp;
				return 0;
			}
			std::string const sub = args.front();
			if (sub == "check") {
				std::cout << kCheckHelp;
			} else if (sub == "compile") {
				std::cout << kCompileHelp;
			} else if (sub == "eval") {
				std::cout << kEvalHelp;
			} else if (sub == "exec") {
				std::cout << kExecHelp;
			} else if (sub == "package") {
				std::cout << kPackageHelp;
			} else if (sub == "help") {
				std::cout << kTopHelp;
			} else {
				throw UsageError{"error: unrecognized subcommand '" + sub +
				                 "'\n\nUsage: wesl help [COMMAND]\n\nFor more "
				                 "information, try '--help'.\n"};
			}
			return 0;
		}
		if (cmd == "check") {
			return cmd_check(std::move(args));
		}
		if (cmd == "compile") {
			return cmd_compile(std::move(args));
		}
		if (cmd == "eval") {
			return cmd_eval(std::move(args));
		}
		if (cmd == "exec") {
			return cmd_exec(std::move(args));
		}
		if (cmd == "package") {
			return cmd_package(std::move(args));
		}
		throw UsageError{"error: unrecognized subcommand '" + cmd +
		                 "'\n\nUsage: wesl <COMMAND>\n\nFor more information, "
		                 "try '--help'.\n"};
	} catch (UsageError const &e) {
		std::cerr << e.text;
		return 2;
	}
}
