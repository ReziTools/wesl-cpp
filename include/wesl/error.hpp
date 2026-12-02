// WESL error and diagnostic types.
// Ported from wesl-rs crates/wesl/src/error.rs.
#pragma once

#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "wesl/syntax.hpp"  // for Span

namespace wesl {

/// The category of an [`Error`], mirroring the variants of the Rust
/// `wesl::Error` enum.
enum class ErrorKind {
	Parse,
	Validate,
	Resolve,
	Import,
	Usage,
	CondComp,
	Toml,
	Eval,
	Custom,
};

/// Human-readable name of an [`ErrorKind`].
inline constexpr std::string_view kind_name(ErrorKind kind) {
	switch (kind) {
		case ErrorKind::Parse:
			return "parse error";
		case ErrorKind::Validate:
			return "validation error";
		case ErrorKind::Resolve:
			return "resolve error";
		case ErrorKind::Import:
			return "import error";
		case ErrorKind::Usage:
			return "usage error";
		case ErrorKind::CondComp:
			return "conditional compilation error";
		case ErrorKind::Toml:
			return "toml error";
		case ErrorKind::Eval:
			return "eval error";
		case ErrorKind::Custom:
			return "error";
	}
	return "error";
}

/// A WESL error: a category plus a pre-rendered message.
///
/// This mirrors the Rust `Error` enum, but flattens each variant into its
/// `Display` message so it stays cheap to store and clone.
struct Error {
	ErrorKind kind = ErrorKind::Custom;
	std::string message;
};

// ---------------------------------------------------------------------------
// Mirrors of the wesl-rs sub-error enums (error.rs). Each variant carries the
// same payload as in Rust and renders the same `thiserror` message.
// ---------------------------------------------------------------------------

/// Conditional translation error (`CondCompError`).
enum class CondCompError {
	InvalidFeatureFlag,     // invalid feature flag: `{0}`
	UnexpectedFeatureFlag,  // unexpected feature flag: `{0}`
	InvalidExpression,      // invalid if attribute expression: `{0}`
	NoPrecedingIf,          // @elif/@else must be preceded by @if or @elif
	DuplicateIf,  // multiple @if/@elif/@else attributes on the same node
};

/// Build an [`Error`] from a [`CondCompError`] payload.
inline Error make_error(CondCompError kind, std::string const &arg = "") {
	switch (kind) {
		case CondCompError::InvalidFeatureFlag:
			return {ErrorKind::CondComp, "invalid feature flag: `" + arg + "`"};
		case CondCompError::UnexpectedFeatureFlag:
			return {ErrorKind::CondComp, "unexpected feature flag: `" + arg + "`"};
		case CondCompError::InvalidExpression:
			return {ErrorKind::CondComp,
			        "invalid if attribute expression: `" + arg + "`"};
		case CondCompError::NoPrecedingIf:
			return {ErrorKind::CondComp,
			        "an @elif or @else attribute must be preceded by a @if or "
			        "@elif on the previous node"};
		case CondCompError::DuplicateIf:
			return {ErrorKind::CondComp,
			        "cannot have multiple @if/@elif/@else attributes on the same "
			        "node"};
	}
	return {ErrorKind::CondComp, "unknown conditional compilation error"};
}

/// Error produced by module resolution (`ResolveError`).
struct ResolveError {
	enum class Kind { Io, FileNotFound, ModuleNotFound, FileEscapesRoot } kind;
	std::string path;     // file path, module path or I/O error description
	std::string context;  // human-readable context (second payload)

	/// Render the `thiserror` message and wrap it in an [`Error`].
	[[nodiscard]] Error to_error() const {
		switch (kind) {
			case Kind::Io:
				return {ErrorKind::Resolve, "I/O Error: " + path};
			case Kind::FileNotFound:
				return {ErrorKind::Resolve,
				        "file not found: `" + path + "` (" + context + ")"};
			case Kind::ModuleNotFound:
				return {ErrorKind::Resolve,
				        "module not found: `" + path + "` (" + context + ")"};
			case Kind::FileEscapesRoot:
				return {ErrorKind::Resolve,
				        "attempt to access path `" + path +
				            "`, which escapes the package root path `" + context + "`"};
		}
		return {ErrorKind::Resolve, "unknown resolve error"};
	}
};

/// WESL or WGSL validation error (`ValidateError`).
struct ValidateError {
	enum class Kind {
		UndefinedSymbol,
		ParamCount,
		NotCallable,
		Duplicate,
		Cycle
	} kind;
	std::string name;  // symbol name (or first cycle element)
	std::string
	    aux1;  // expected param count (ParamCount) or second cycle element
	std::string aux2;  // got param count (ParamCount)

	[[nodiscard]] Error to_error() const {
		switch (kind) {
			case Kind::UndefinedSymbol:
				return {ErrorKind::Validate,
				        "cannot find declaration of `" + name + "`"};
			case Kind::ParamCount:
				return {ErrorKind::Validate, "incorrect number of arguments to `" +
				                                 name + "`, expected `" + aux1 +
				                                 "`, got `" + aux2 + "`"};
			case Kind::NotCallable:
				return {ErrorKind::Validate, "`" + name + "` is not callable"};
			case Kind::Duplicate:
				return {ErrorKind::Validate, "duplicate declaration of `" + name + "`"};
			case Kind::Cycle:
				return {ErrorKind::Validate,
				        "declaration of `" + name + "` is cyclic via `" + aux1 + "`"};
		}
		return {ErrorKind::Validate, "unknown validation error"};
	}
};

/// Error produced during usage/import checking (`UsageError`).
struct UsageError {
	enum class Kind { NotFound, Visibility } kind;
	std::string module;  // module path of the missing/imported declaration
	std::string name;    // declaration name
	std::string detail;  // extra payload (visibility info, origin, ...)

	[[nodiscard]] Error to_error() const {
		switch (kind) {
			case Kind::NotFound:
				return {ErrorKind::Usage,
				        "module `" + module + "` has no declaration `" + name + "`"};
			case Kind::Visibility:
				return {ErrorKind::Usage, detail};
		}
		return {ErrorKind::Usage, "unknown usage error"};
	}
};

/// Error produced during import resolution (`ImportError`).
struct ImportError {
	std::string symbol;  // duplicated symbol name

	[[nodiscard]] Error to_error() const {
		return {ErrorKind::Import, "duplicate declaration of `" + symbol + "`"};
	}
};

// ---------------------------------------------------------------------------
// Diagnostic
// ---------------------------------------------------------------------------

/// An error with contextual metadata, rendered as a compiler-style snippet.
///
/// Mirrors `wesl::Diagnostic<Error>`: builder methods return a modified copy
/// and do not override previously set fields, like the Rust `with_*` methods.
struct Diagnostic {
	Error error;
	std::string source;        // source code the error came from
	std::optional<Span> span;  // location within `source`
	std::string module_path;   // e.g. "package::module"
	std::string display_name;  // usually the file name
	std::string detail;        // free-form extra detail

	/// Provide the source code from which the error was emitted.
	[[nodiscard]] Diagnostic with_source(std::string src) const {
		Diagnostic d = *this;
		if (d.source.empty())
			d.source = std::move(src);
		return d;
	}

	/// Provide the span where the error originated.
	[[nodiscard]] Diagnostic with_span(Span s) const {
		Diagnostic d = *this;
		if (!d.span.has_value())
			d.span = s;
		return d;
	}

	/// Provide the module path (and optionally the display/file name).
	[[nodiscard]] Diagnostic with_module_path(std::string path,
	                                          std::string disp_name = "") const {
		Diagnostic d = *this;
		if (d.module_path.empty()) {
			d.module_path = std::move(path);
			d.display_name = std::move(disp_name);
		}
		return d;
	}

	/// Attach free-form detail text.
	[[nodiscard]] Diagnostic with_detail(std::string d_detail) const {
		Diagnostic d = *this;
		if (d.detail.empty())
			d.detail = std::move(d_detail);
		return d;
	}

	/// "module (file)" origin string, or "unknown module".
	[[nodiscard]] std::string display_origin() const {
		if (!module_path.empty() && !display_name.empty())
			return module_path + " (" + display_name + ")";
		if (!module_path.empty())
			return module_path;
		if (!display_name.empty())
			return display_name;
		return "unknown module";
	}

	/// Short origin: display name preferred, then module path.
	[[nodiscard]] std::optional<std::string> display_short_origin() const {
		if (!display_name.empty())
			return display_name;
		if (!module_path.empty())
			return module_path;
		return std::nullopt;
	}

	/// Render the diagnostic as a plain-text compiler-style snippet:
	///
	/// ```text
	/// error: <message>
	///   --> <file>:<line>:<col>
	///    |
	///  3 | <source line>
	///    |      ^^^
	///    |
	///    = note: in <module> (<file>)
	/// ```
	///
	/// ANSI colors are only emitted when `colored` is true AND the `NO_COLOR`
	/// environment variable is not set; by default the output is plain text.
	[[nodiscard]] std::string render(bool colored = false) const {
		bool const use_color = colored && std::getenv("NO_COLOR") == nullptr;
		std::string const red = use_color ? "\033[1;31m" : "";
		std::string const bold = use_color ? "\033[1m" : "";
		std::string const reset = use_color ? "\033[0m" : "";

		std::string out;
		out += red + "error:" + reset + " " + error.message + "\n";

		auto const short_orig = display_short_origin();

		if (span.has_value()) {
			if (source.empty()) {
				out += "  = note: cannot display snippet: missing source file\n";
			} else if (span->end > source.size()) {
				out += "  = note: cannot display snippet: invalid source location\n";
			} else {
				// Locate the line containing span->start (1-based line/col).
				std::size_t line_start = 0;
				std::size_t line_no = 1;
				for (std::size_t i = 0; i < span->start && i < source.size(); ++i) {
					if (source[i] == '\n') {
						++line_no;
						line_start = i + 1;
					}
				}
				std::size_t line_end = source.find('\n', line_start);
				if (line_end == std::string::npos)
					line_end = source.size();
				std::string const line =
				    source.substr(line_start, line_end - line_start);
				std::size_t const col = span->start - line_start + 1;  // 1-based
				std::size_t caret_len = span->end - span->start;
				std::size_t const avail = line.size() - (span->start - line_start);
				if (caret_len == 0 || caret_len > avail)
					caret_len = avail > 0 ? avail : 1;

				std::string const line_str = std::to_string(line_no);
				std::string const gutter(line_str.size(), ' ');
				std::string const loc =
				    short_orig
				        ? *short_orig + ":" + line_str + ":" + std::to_string(col)
				        : line_str + ":" + std::to_string(col);

				out += bold + "  --> " + reset + loc + "\n";
				out += "   " + gutter + " |\n";
				out += " " + line_str + " | " + line + "\n";
				out += "   " + gutter + " | " + std::string(col - 1, ' ') + red +
				       std::string(caret_len, '^') + reset + "\n";
				out += "   " + gutter + " |\n";
			}
		}

		if (!detail.empty()) {
			out += "  = detail: " + detail + "\n";
		}
		out += "  = note: in " + display_origin() + "\n";
		return out;
	}
};

}  // namespace wesl
