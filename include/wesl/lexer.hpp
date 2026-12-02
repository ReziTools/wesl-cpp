// A lexer for WGSL and WESL source text.
//
// Produces a stream of `Token`s with byte spans, including template-list
// disambiguation (`<` after an identifier starts a trial template parse;
// `>`, `>>`, `>=` at a recorded template depth close templates). Ported from
// wgsl-parse/src/lexer.rs (which is built on logos).

#pragma once

#include <algorithm>
#include <cstddef>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "syntax.hpp"

namespace wesl {

// -----------------------
// Tokens
// -----------------------

enum class TokenKind {
	// trivia
	LineComment,
	BlockComment,
	// identifiers
	Ident,
	ReservedWord,
	// punctuation
	SymAnd,               // &
	SymAndAnd,            // &&
	SymArrow,             // ->
	SymAttr,              // @
	SymForwardSlash,      // /
	SymBang,              // !
	SymBracketLeft,       // [
	SymBracketRight,      // ]
	SymBraceLeft,         // {
	SymBraceRight,        // }
	SymColon,             // :
	SymColonColon,        // :: (WESL)
	SymComma,             // ,
	SymEqual,             // =
	SymEqualEqual,        // ==
	SymNotEqual,          // !=
	SymGreaterThan,       // >
	SymGreaterThanEqual,  // >=
	SymShiftRight,        // >>
	SymLessThan,          // <
	SymLessThanEqual,     // <=
	SymShiftLeft,         // <<
	SymModulo,            // %
	SymMinus,             // -
	SymMinusMinus,        // --
	SymPeriod,            // .
	SymPlus,              // +
	SymPlusPlus,          // ++
	SymOr,                // |
	SymOrOr,              // ||
	SymParenLeft,         // (
	SymParenRight,        // )
	SymSemicolon,         // ;
	SymStar,              // *
	SymTilde,             // ~
	SymUnderscore,        // _
	SymXor,               // ^
	SymPlusEqual,         // +=
	SymMinusEqual,        // -=
	SymTimesEqual,        // *=
	SymDivisionEqual,     // /=
	SymModuloEqual,       // %=
	SymAndEqual,          // &=
	SymOrEqual,           // |=
	SymXorEqual,          // ^=
	SymShiftRightAssign,  // >>=
	SymShiftLeftAssign,   // <<=
	// WGSL keywords (28)
	KwAlias,
	KwBreak,
	KwCase,
	KwConst,
	KwConstAssert,
	KwContinue,
	KwContinuing,
	KwDefault,
	KwDiagnostic,
	KwDiscard,
	KwElse,
	KwEnable,
	KwFalse,
	KwFn,
	KwFor,
	KwIf,
	KwLet,
	KwLoop,
	KwOverride,
	KwRequires,
	KwReturn,
	KwStruct,
	KwSwitch,
	KwTrue,
	KwVar,
	KwWhile,
	// WESL keywords
	KwPublic,
	KwPrivate,
	KwSelf,
	KwSuper,
	KwPackage,
	KwAs,
	KwImport,
	// literals
	AbstractInt,
	AbstractFloat,
	I32,
	U32,
	F32,
	F16,
	// template list disambiguation
	TemplateArgsStart,
	TemplateArgsEnd,
};

/// A lexed token: its kind, byte span, and the source text it covers.
struct Token {
	TokenKind kind = TokenKind::LineComment;
	Span span{};
	std::string text;

	friend bool operator==(Token const &, Token const &) = default;
};

/// Error thrown when the source contains invalid tokens (e.g. an unterminated
/// block comment, or `&&`/`||` at template depth, which can never be part of
/// a template list).
struct LexError : std::runtime_error {
	using std::runtime_error::runtime_error;
};

[[nodiscard]] inline auto is_trivia(TokenKind k) -> bool {
	return k == TokenKind::LineComment || k == TokenKind::BlockComment;
}

/// The 28 WGSL keywords (not the WESL ones).
[[nodiscard]] inline auto is_wgsl_keyword(TokenKind k) -> bool {
	return k >= TokenKind::KwAlias && k <= TokenKind::KwWhile;
}

[[nodiscard]] inline auto is_keyword(TokenKind k) -> bool {
	return is_wgsl_keyword(k) ||
	       (k >= TokenKind::KwPublic && k <= TokenKind::KwImport);
}

[[nodiscard]] inline auto is_numeric_literal(TokenKind k) -> bool {
	return k >= TokenKind::AbstractInt && k <= TokenKind::F16;
}

/// A display name for a token kind (used in error messages).
[[nodiscard]] inline auto token_kind_name(TokenKind k) -> std::string_view {
	switch (k) {
		case TokenKind::LineComment:
			return "// line comment";
		case TokenKind::BlockComment:
			return "/* block comment */";
		case TokenKind::Ident:
			return "identifier";
		case TokenKind::ReservedWord:
			return "reserved word";
		case TokenKind::SymAnd:
			return "&";
		case TokenKind::SymAndAnd:
			return "&&";
		case TokenKind::SymArrow:
			return "->";
		case TokenKind::SymAttr:
			return "@";
		case TokenKind::SymForwardSlash:
			return "/";
		case TokenKind::SymBang:
			return "!";
		case TokenKind::SymBracketLeft:
			return "[";
		case TokenKind::SymBracketRight:
			return "]";
		case TokenKind::SymBraceLeft:
			return "{";
		case TokenKind::SymBraceRight:
			return "}";
		case TokenKind::SymColon:
			return ":";
		case TokenKind::SymColonColon:
			return "::";
		case TokenKind::SymComma:
			return ",";
		case TokenKind::SymEqual:
			return "=";
		case TokenKind::SymEqualEqual:
			return "==";
		case TokenKind::SymNotEqual:
			return "!=";
		case TokenKind::SymGreaterThan:
			return ">";
		case TokenKind::SymGreaterThanEqual:
			return ">=";
		case TokenKind::SymShiftRight:
			return ">>";
		case TokenKind::SymLessThan:
			return "<";
		case TokenKind::SymLessThanEqual:
			return "<=";
		case TokenKind::SymShiftLeft:
			return "<<";
		case TokenKind::SymModulo:
			return "%";
		case TokenKind::SymMinus:
			return "-";
		case TokenKind::SymMinusMinus:
			return "--";
		case TokenKind::SymPeriod:
			return ".";
		case TokenKind::SymPlus:
			return "+";
		case TokenKind::SymPlusPlus:
			return "++";
		case TokenKind::SymOr:
			return "|";
		case TokenKind::SymOrOr:
			return "||";
		case TokenKind::SymParenLeft:
			return "(";
		case TokenKind::SymParenRight:
			return ")";
		case TokenKind::SymSemicolon:
			return ";";
		case TokenKind::SymStar:
			return "*";
		case TokenKind::SymTilde:
			return "~";
		case TokenKind::SymUnderscore:
			return "_";
		case TokenKind::SymXor:
			return "^";
		case TokenKind::SymPlusEqual:
			return "+=";
		case TokenKind::SymMinusEqual:
			return "-=";
		case TokenKind::SymTimesEqual:
			return "*=";
		case TokenKind::SymDivisionEqual:
			return "/=";
		case TokenKind::SymModuloEqual:
			return "%=";
		case TokenKind::SymAndEqual:
			return "&=";
		case TokenKind::SymOrEqual:
			return "|=";
		case TokenKind::SymXorEqual:
			return "^=";
		case TokenKind::SymShiftRightAssign:
			return ">>=";
		case TokenKind::SymShiftLeftAssign:
			return "<<=";
		case TokenKind::KwAlias:
			return "alias";
		case TokenKind::KwBreak:
			return "break";
		case TokenKind::KwCase:
			return "case";
		case TokenKind::KwConst:
			return "const";
		case TokenKind::KwConstAssert:
			return "const_assert";
		case TokenKind::KwContinue:
			return "continue";
		case TokenKind::KwContinuing:
			return "continuing";
		case TokenKind::KwDefault:
			return "default";
		case TokenKind::KwDiagnostic:
			return "diagnostic";
		case TokenKind::KwDiscard:
			return "discard";
		case TokenKind::KwElse:
			return "else";
		case TokenKind::KwEnable:
			return "enable";
		case TokenKind::KwFalse:
			return "false";
		case TokenKind::KwFn:
			return "fn";
		case TokenKind::KwFor:
			return "for";
		case TokenKind::KwIf:
			return "if";
		case TokenKind::KwLet:
			return "let";
		case TokenKind::KwLoop:
			return "loop";
		case TokenKind::KwOverride:
			return "override";
		case TokenKind::KwRequires:
			return "requires";
		case TokenKind::KwReturn:
			return "return";
		case TokenKind::KwStruct:
			return "struct";
		case TokenKind::KwSwitch:
			return "switch";
		case TokenKind::KwTrue:
			return "true";
		case TokenKind::KwVar:
			return "var";
		case TokenKind::KwWhile:
			return "while";
		case TokenKind::KwPublic:
			return "public";
		case TokenKind::KwPrivate:
			return "private";
		case TokenKind::KwSelf:
			return "self";
		case TokenKind::KwSuper:
			return "super";
		case TokenKind::KwPackage:
			return "package";
		case TokenKind::KwAs:
			return "as";
		case TokenKind::KwImport:
			return "import";
		case TokenKind::AbstractInt:
			return "abstract int literal";
		case TokenKind::AbstractFloat:
			return "abstract float literal";
		case TokenKind::I32:
			return "i32 literal";
		case TokenKind::U32:
			return "u32 literal";
		case TokenKind::F32:
			return "f32 literal";
		case TokenKind::F16:
			return "f16 literal";
		case TokenKind::TemplateArgsStart:
			return "start of template";
		case TokenKind::TemplateArgsEnd:
			return "end of template";
	}
	return "unknown token";
}

/// Returns true if `source` starts with a syntactically valid template list
/// (defined after the token stream below).
inline auto recognize_template_list(std::string_view source) -> bool;

namespace detail {

/// Reserved words (context-dependent names that cannot be used as plain
/// identifiers). From wgsl-types/src/idents.rs. Sorted for binary search.
inline std::string_view const kReservedWords[] = {
    "NULL",
    "Self",
    "abstract",
    "active",
    "alignas",
    "alignof",
    "as",
    "asm",
    "asm_fragment",
    "async",
    "attribute",
    "auto",
    "await",
    "become",
    "binding_array",
    "cast",
    "catch",
    "class",
    "co_await",
    "co_return",
    "co_yield",
    "coherent",
    "column_major",
    "common",
    "compile",
    "compile_fragment",
    "concept",
    "const_cast",
    "consteval",
    "constexpr",
    "constinit",
    "crate",
    "debugger",
    "decltype",
    "delete",
    "demote",
    "demote_to_helper",
    "do",
    "dynamic_cast",
    "enum",
    "explicit",
    "export",
    "extends",
    "extern",
    "external",
    "fallthrough",
    "filter",
    "final",
    "finally",
    "friend",
    "from",
    "fxgroup",
    "get",
    "goto",
    "groupshared",
    "highp",
    "impl",
    "implements",
    "import",
    "inline",
    "instanceof",
    "interface",
    "layout",
    "lowp",
    "macro",
    "macro_rules",
    "match",
    "mediump",
    "meta",
    "mod",
    "module",
    "move",
    "mut",
    "mutable",
    "namespace",
    "new",
    "nil",
    "noexcept",
    "noinline",
    "nointerpolation",
    "non_coherent",
    "noncoherent",
    "noperspective",
    "null",
    "nullptr",
    "of",
    "operator",
    "package",
    "packoffset",
    "partition",
    "pass",
    "patch",
    "pixelfragment",
    "precise",
    "precision",
    "premerge",
    "priv",
    "protected",
    "pub",
    "public",
    "readonly",
    "ref",
    "regardless",
    "register",
    "reinterpret_cast",
    "require",
    "resource",
    "restrict",
    "self",
    "set",
    "shared",
    "sizeof",
    "smooth",
    "snorm",
    "static",
    "static_assert",
    "static_cast",
    "std",
    "subroutine",
    "super",
    "target",
    "template",
    "this",
    "thread_local",
    "throw",
    "trait",
    "try",
    "type",
    "typedef",
    "typeid",
    "typename",
    "typeof",
    "union",
    "unless",
    "unorm",
    "unsafe",
    "unsized",
    "use",
    "using",
    "varying",
    "virtual",
    "volatile",
    "wgsl",
    "where",
    "with",
    "writeonly",
    "yield",
};

[[nodiscard]] inline auto is_reserved_word(std::string_view s) -> bool {
	return std::binary_search(std::begin(kReservedWords),
	                          std::end(kReservedWords), s);
}

/// Keyword lookup table (WGSL + WESL keywords).
[[nodiscard]] inline auto keyword_kind(std::string_view s)
    -> std::optional<TokenKind> {
	static std::pair<std::string_view, TokenKind> const kKeywords[] = {
	    {"alias", TokenKind::KwAlias},
	    {"as", TokenKind::KwAs},
	    {"break", TokenKind::KwBreak},
	    {"case", TokenKind::KwCase},
	    {"const", TokenKind::KwConst},
	    {"const_assert", TokenKind::KwConstAssert},
	    {"continue", TokenKind::KwContinue},
	    {"continuing", TokenKind::KwContinuing},
	    {"default", TokenKind::KwDefault},
	    {"diagnostic", TokenKind::KwDiagnostic},
	    {"discard", TokenKind::KwDiscard},
	    {"else", TokenKind::KwElse},
	    {"enable", TokenKind::KwEnable},
	    {"false", TokenKind::KwFalse},
	    {"fn", TokenKind::KwFn},
	    {"for", TokenKind::KwFor},
	    {"if", TokenKind::KwIf},
	    {"import", TokenKind::KwImport},
	    {"let", TokenKind::KwLet},
	    {"loop", TokenKind::KwLoop},
	    {"override", TokenKind::KwOverride},
	    {"package", TokenKind::KwPackage},
	    {"private", TokenKind::KwPrivate},
	    {"public", TokenKind::KwPublic},
	    {"requires", TokenKind::KwRequires},
	    {"return", TokenKind::KwReturn},
	    {"self", TokenKind::KwSelf},
	    {"struct", TokenKind::KwStruct},
	    {"super", TokenKind::KwSuper},
	    {"switch", TokenKind::KwSwitch},
	    {"true", TokenKind::KwTrue},
	    {"var", TokenKind::KwVar},
	    {"while", TokenKind::KwWhile},
	};
	auto it = std::lower_bound(std::begin(kKeywords), std::end(kKeywords), s,
	                           [](auto const &entry, std::string_view key) {
		                           return entry.first < key;
	                           });
	if (it != std::end(kKeywords) && it->first == s)
		return it->second;
	return std::nullopt;
}

[[nodiscard]] inline auto is_ident_start(char c) -> bool {
	auto uc = static_cast<unsigned char>(c);
	return (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z') || c == '_' ||
	       uc >= 0x80;  // approximate \p{XID_Start} with non-ASCII
}

[[nodiscard]] inline auto is_ident_continue(char c) -> bool {
	auto uc = static_cast<unsigned char>(c);
	return is_ident_start(c) || (uc >= '0' && uc <= '9');
}

[[nodiscard]] inline auto is_digit(char c) -> bool {
	return c >= '0' && c <= '9';
}

[[nodiscard]] inline auto is_hex_digit(char c) -> bool {
	return is_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

/// Mutable lexer state shared by the raw lexer and the token stream.
/// Mirrors logos' `LexerState` extras.
struct LexerState {
	int depth = 0;                     // nesting depth of (), [], {}
	std::vector<int> template_depths;  // depths at which templates opened
	std::optional<TokenKind>
	    lookahead;  // split-off token (e.g. second `>` of `>>`)
};

/// The "raw" lexer: turns source text into tokens one at a time, applying the
/// template-end and depth callbacks. Mirrors the logos-generated lexer.
class RawLexer {
 public:
	RawLexer(std::string_view source, LexerState &state)
	    : src_(source), state_(state) { }

	/// Lex the next token (including comments), skipping whitespace.
	/// Returns nullopt at end of input. Throws LexError on invalid input.
	auto next() -> std::optional<Token> {
		skip_whitespace();
		if (pos_ >= src_.size())
			return std::nullopt;

		char c = src_[pos_];
		if (c == '/' && peek(1) == '/')
			return lex_line_comment();
		if (c == '/' && peek(1) == '*')
			return lex_block_comment();
		if (is_digit(c) ||
		    (c == '.' && pos_ + 1 < src_.size() && is_digit(src_[pos_ + 1]))) {
			return lex_number();
		}
		if (is_ident_start(c))
			return lex_ident_or_keyword();
		return lex_symbol();
	}

 private:
	std::string_view src_;
	std::size_t pos_ = 0;
	LexerState &state_;

	[[nodiscard]] auto peek(std::size_t offset) const -> char {
		return pos_ + offset < src_.size() ? src_[pos_ + offset] : '\0';
	}

	[[nodiscard]] auto make_token(TokenKind kind, std::size_t start) const
	    -> Token {
		return Token{kind, Span{start, pos_},
		             std::string(src_.substr(start, pos_ - start))};
	}

	/// Blankspace: ASCII whitespace plus U+0085, U+200E, U+200F, U+2028, U+2029.
	/// See https://www.w3.org/TR/WGSL/#blankspace-and-line-breaks
	void skip_whitespace() {
		while (pos_ < src_.size()) {
			char c = src_[pos_];
			if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
			    c == '\f') {
				++pos_;
				continue;
			}
			// UTF-8 encoded blankspace
			if (match_utf8("\xc2\x85"))
				continue;  // U+0085
			if (match_utf8("\xe2\x80\x8e"))
				continue;  // U+200E
			if (match_utf8("\xe2\x80\x8f"))
				continue;  // U+200F
			if (match_utf8("\xe2\x80\xa8"))
				continue;  // U+2028
			if (match_utf8("\xe2\x80\xa9"))
				continue;  // U+2029
			break;
		}
	}

	auto match_utf8(std::string_view seq) -> bool {
		if (src_.substr(pos_, seq.size()) == seq) {
			pos_ += seq.size();
			return true;
		}
		return false;
	}

	/// Whether `c` is a line-break character (ends a line comment).
	[[nodiscard]] auto is_line_break_at(std::size_t p) const -> std::size_t {
		char c = src_[p];
		if (c == '\n' || c == '\v' || c == '\f' || c == '\r')
			return 1;
		if (src_.substr(p, 2) == "\xc2\x85")
			return 2;  // U+0085
		if (src_.substr(p, 3) == "\xe2\x80\xa8")
			return 3;  // U+2028
		if (src_.substr(p, 3) == "\xe2\x80\xa9")
			return 3;  // U+2029
		return 0;
	}

	auto lex_line_comment() -> Token {
		std::size_t start = pos_;
		pos_ += 2;  // consume "//"
		while (pos_ < src_.size()) {
			if (is_line_break_at(pos_))
				break;
			++pos_;
		}
		return make_token(TokenKind::LineComment, start);
	}

	auto lex_block_comment() -> Token {
		std::size_t start = pos_;
		pos_ += 2;  // consume "/*"
		int depth = 1;
		while (depth > 0) {
			if (pos_ >= src_.size())
				throw LexError("unterminated block comment");
			if (src_.substr(pos_, 2) == "/*") {
				pos_ += 2;
				++depth;
			} else if (src_.substr(pos_, 2) == "*/") {
				pos_ += 2;
				--depth;
			} else {
				++pos_;  // byte-wise is fine: we only match ASCII delimiters
			}
		}
		return make_token(TokenKind::BlockComment, start);
	}

	auto lex_ident_or_keyword() -> Token {
		std::size_t start = pos_;
		while (pos_ < src_.size() && is_ident_continue(src_[pos_]))
			++pos_;
		auto word = src_.substr(start, pos_ - start);
		if (auto kw = keyword_kind(word)) {
			return make_token(*kw, start);
		}
		if (is_reserved_word(word)) {
			return make_token(TokenKind::ReservedWord, start);
		}
		return make_token(TokenKind::Ident, start);
	}

	/// Numeric literals: decimal and hex abstract ints/floats with i/u/f/h
	/// suffixes. Mirrors the logos regexes in lexer.rs.
	auto lex_number() -> Token {
		std::size_t start = pos_;
		if (peek(0) == '0' && (peek(1) == 'x' || peek(1) == 'X')) {
			return lex_hex_number(start);
		}

		bool is_float = false;
		if (peek(0) == '.') {
			is_float = true;
			++pos_;
			while (pos_ < src_.size() && is_digit(src_[pos_]))
				++pos_;
		} else {
			while (pos_ < src_.size() && is_digit(src_[pos_]))
				++pos_;
			if (peek(0) == '.') {
				is_float = true;
				++pos_;
				while (pos_ < src_.size() && is_digit(src_[pos_]))
					++pos_;
			}
		}
		if (peek(0) == 'e' || peek(0) == 'E') {
			std::size_t save = pos_;
			++pos_;
			if (peek(0) == '+' || peek(0) == '-')
				++pos_;
			if (pos_ < src_.size() && is_digit(src_[pos_])) {
				is_float = true;
				while (pos_ < src_.size() && is_digit(src_[pos_]))
					++pos_;
			} else {
				pos_ = save;  // not an exponent; backtrack
			}
		}

		char suffix = peek(0);
		if (!is_float) {
			if (suffix == 'i') {
				++pos_;
				return make_token(TokenKind::I32, start);
			}
			if (suffix == 'u') {
				++pos_;
				return make_token(TokenKind::U32, start);
			}
			if (suffix == 'f') {
				++pos_;
				return make_token(TokenKind::F32, start);
			}
			if (suffix == 'h') {
				++pos_;
				return make_token(TokenKind::F16, start);
			}
			return make_token(TokenKind::AbstractInt, start);
		}
		if (suffix == 'f') {
			++pos_;
			return make_token(TokenKind::F32, start);
		}
		if (suffix == 'h') {
			++pos_;
			return make_token(TokenKind::F16, start);
		}
		return make_token(TokenKind::AbstractFloat, start);
	}

	auto lex_hex_number(std::size_t start) -> Token {
		pos_ += 2;  // consume "0x"
		// `0x` starts a hex literal when a hex digit follows, or a `.` plus a
		// hex digit (`0x.8p0`, a valid hex float in WGSL). Otherwise the `0`
		// is lexed as a decimal abstract int.
		if (!is_hex_digit(peek(0)) && !(peek(0) == '.' && is_hex_digit(peek(1)))) {
			// not a hex literal after all: lex "0" as an abstract int
			pos_ = start + 1;
			return make_token(TokenKind::AbstractInt, start);
		}
		while (pos_ < src_.size() && is_hex_digit(src_[pos_]))
			++pos_;
		bool is_float = false;
		if (peek(0) == '.') {
			is_float = true;
			++pos_;
			while (pos_ < src_.size() && is_hex_digit(src_[pos_]))
				++pos_;
		}
		if (peek(0) == 'p' || peek(0) == 'P') {
			std::size_t save = pos_;
			++pos_;
			if (peek(0) == '+' || peek(0) == '-')
				++pos_;
			if (pos_ < src_.size() && is_digit(src_[pos_])) {
				is_float = true;
				while (pos_ < src_.size() && is_digit(src_[pos_]))
					++pos_;
			} else {
				pos_ = save;
			}
		}
		char suffix = peek(0);
		if (!is_float) {
			if (suffix == 'i') {
				++pos_;
				return make_token(TokenKind::I32, start);
			}
			if (suffix == 'u') {
				++pos_;
				return make_token(TokenKind::U32, start);
			}
			return make_token(TokenKind::AbstractInt, start);
		}
		if (suffix == 'f') {
			++pos_;
			return make_token(TokenKind::F32, start);
		}
		if (suffix == 'h') {
			++pos_;
			return make_token(TokenKind::F16, start);
		}
		return make_token(TokenKind::AbstractFloat, start);
	}

	/// If a `>`, `>=`, `>>` or `>>=` is found at the same nesting depth as the
	/// innermost open template, it is a template end (and `>>` may close two
	/// levels). Mirrors `maybe_template_end` in lexer.rs.
	auto maybe_template_end(TokenKind current, std::optional<TokenKind> lookahead)
	    -> TokenKind {
		if (!state_.template_depths.empty() &&
		    state_.depth == state_.template_depths.back()) {
			state_.template_depths.pop_back();
			// if the next token is also GreaterThan, it may close a second template
			// (note that `>>=` can never be (TemplateArgsEnd, TemplateArgsEnd,
			// Equal))
			if (!state_.template_depths.empty() &&
			    state_.depth == state_.template_depths.back() &&
			    lookahead == TokenKind::SymGreaterThan) {
				state_.template_depths.pop_back();
				state_.lookahead = TokenKind::TemplateArgsEnd;
			} else {
				state_.lookahead = lookahead;
			}
			return TokenKind::TemplateArgsEnd;
		}
		return current;
	}

	/// `&&` and `||` have lower precedence than `<` and `>`, so they can never
	/// appear at template depth inside a template list: a < b || c > d is not a
	/// template. Mirrors `maybe_fail_template`.
	void maybe_fail_template() const {
		if (!state_.template_depths.empty() &&
		    state_.depth == state_.template_depths.back()) {
			throw LexError("'&&' or '||' cannot appear at template depth");
		}
	}

	auto lex_symbol() -> Token {
		std::size_t start = pos_;
		auto two = [&](std::string_view s) {
			if (src_.substr(pos_, s.size()) == s) {
				pos_ += s.size();
				return true;
			}
			return false;
		};
		auto three = [&](std::string_view s) {
			if (src_.substr(pos_, s.size()) == s) {
				pos_ += s.size();
				return true;
			}
			return false;
		};

		TokenKind kind;
		if (three(">>=")) {
			kind = maybe_template_end(TokenKind::SymShiftRightAssign,
			                          TokenKind::SymGreaterThanEqual);
		} else if (three("<<=")) {
			kind = TokenKind::SymShiftLeftAssign;
		} else if (two("::")) {
			kind = TokenKind::SymColonColon;
		} else if (two("->")) {
			kind = TokenKind::SymArrow;
		} else if (two("&&")) {
			maybe_fail_template();
			kind = TokenKind::SymAndAnd;
		} else if (two("||")) {
			maybe_fail_template();
			kind = TokenKind::SymOrOr;
		} else if (two("==")) {
			kind = TokenKind::SymEqualEqual;
		} else if (two("!=")) {
			kind = TokenKind::SymNotEqual;
		} else if (two(">=")) {
			kind = maybe_template_end(TokenKind::SymGreaterThanEqual,
			                          TokenKind::SymEqual);
		} else if (two(">>")) {
			kind = maybe_template_end(TokenKind::SymShiftRight,
			                          TokenKind::SymGreaterThan);
		} else if (two("<=")) {
			kind = TokenKind::SymLessThanEqual;
		} else if (two("<<")) {
			kind = TokenKind::SymShiftLeft;
		} else if (two("++")) {
			kind = TokenKind::SymPlusPlus;
		} else if (two("--")) {
			kind = TokenKind::SymMinusMinus;
		} else if (two("+=")) {
			kind = TokenKind::SymPlusEqual;
		} else if (two("-=")) {
			kind = TokenKind::SymMinusEqual;
		} else if (two("*=")) {
			kind = TokenKind::SymTimesEqual;
		} else if (two("/=")) {
			kind = TokenKind::SymDivisionEqual;
		} else if (two("%=")) {
			kind = TokenKind::SymModuloEqual;
		} else if (two("&=")) {
			kind = TokenKind::SymAndEqual;
		} else if (two("|=")) {
			kind = TokenKind::SymOrEqual;
		} else if (two("^=")) {
			kind = TokenKind::SymXorEqual;
		} else {
			char c = src_[pos_];
			++pos_;
			switch (c) {
				case '&':
					kind = TokenKind::SymAnd;
					break;
				case '@':
					kind = TokenKind::SymAttr;
					break;
				case '/':
					kind = TokenKind::SymForwardSlash;
					break;
				case '!':
					kind = TokenKind::SymBang;
					break;
				case '[':
					kind = TokenKind::SymBracketLeft;
					++state_.depth;
					break;
				case ']':
					kind = TokenKind::SymBracketRight;
					--state_.depth;
					break;
				case '{':
					kind = TokenKind::SymBraceLeft;
					break;
				case '}':
					kind = TokenKind::SymBraceRight;
					break;
				case ':':
					kind = TokenKind::SymColon;
					break;
				case ',':
					kind = TokenKind::SymComma;
					break;
				case '=':
					kind = TokenKind::SymEqual;
					break;
				case '>':
					kind = maybe_template_end(TokenKind::SymGreaterThan, std::nullopt);
					break;
				case '<':
					kind = TokenKind::SymLessThan;
					break;
				case '%':
					kind = TokenKind::SymModulo;
					break;
				case '-':
					kind = TokenKind::SymMinus;
					break;
				case '.':
					kind = TokenKind::SymPeriod;
					break;
				case '+':
					kind = TokenKind::SymPlus;
					break;
				case '|':
					kind = TokenKind::SymOr;
					break;
				case '(':
					kind = TokenKind::SymParenLeft;
					++state_.depth;
					break;
				case ')':
					kind = TokenKind::SymParenRight;
					--state_.depth;
					break;
				case ';':
					kind = TokenKind::SymSemicolon;
					break;
				case '*':
					kind = TokenKind::SymStar;
					break;
				case '~':
					kind = TokenKind::SymTilde;
					break;
				case '_':
					kind = TokenKind::SymUnderscore;
					break;
				case '^':
					kind = TokenKind::SymXor;
					break;
				default:
					throw LexError(std::string("unexpected character '") + c + "'");
			}
		}
		return make_token(kind, start);
	}
};

/// The token stream: wraps the raw lexer with the two-token lookahead used for
/// template-list disambiguation. Mirrors the `Lexer` struct in lexer.rs.
class TokenStream {
 public:
	explicit TokenStream(std::string_view source)
	    : src_(source), raw_(source, state_), next_(next_significant()) { }

	/// The next significant token (trivia is collected separately), applying
	/// template-start recognition. Returns nullopt at end of input.
	auto advance() -> std::optional<Token> {
		auto cur = next_;
		std::optional<Token> nxt;
		if (state_.lookahead && cur) {
			// the lookahead is the second half of a split token (e.g. `>>`)
			nxt =
			    Token{*state_.lookahead, Span{cur->span.start + 1, cur->span.end},
					      std::string(src_.substr(cur->span.start + 1,
					                              cur->span.end - cur->span.start - 1))};
			state_.lookahead.reset();
		} else {
			nxt = next_significant();
		}
		if (!cur)
			return std::nullopt;

		// after an identifier or WGSL keyword, a `<` may start a template list:
		// run a trial parse to decide
		if ((cur->kind == TokenKind::Ident || is_wgsl_keyword(cur->kind)) && nxt &&
		    nxt->kind == TokenKind::SymLessThan) {
			if (recognize_template_list(src_.substr(nxt->span.start))) {
				nxt->kind = TokenKind::TemplateArgsStart;
				state_.template_depths.push_back(state_.depth);
				++opened_templates_;
			}
		}

		// when finishing recognition of a template, stop after its end
		if (recognizing_template_ && cur->kind == TokenKind::TemplateArgsEnd) {
			if (opened_templates_ > 0)
				--opened_templates_;
			if (opened_templates_ == 0)
				nxt = std::nullopt;  // push EOF
		}

		next_ = nxt;
		return cur;
	}

	/// The next token including trivia, in source order. Used by `tokenize`.
	auto next_token() -> std::optional<Token> {
		if (!emit_queue_.empty()) {
			auto t = std::move(emit_queue_.front());
			emit_queue_.pop_front();
			return t;
		}
		// trivia collected before the current significant token comes first
		for (auto &t : pending_trivia_)
			emit_queue_.push_back(std::move(t));
		pending_trivia_.clear();
		auto cur = advance();
		if (cur)
			emit_queue_.push_back(std::move(*cur));
		// trivia collected while looking ahead comes after it
		for (auto &t : pending_trivia_)
			emit_queue_.push_back(std::move(t));
		pending_trivia_.clear();
		if (emit_queue_.empty())
			return std::nullopt;
		auto t = std::move(emit_queue_.front());
		emit_queue_.pop_front();
		return t;
	}

	// state used by recognize_template_list
	bool recognizing_template_ = false;
	unsigned opened_templates_ = 0;
	LexerState state_;

 private:
	auto next_significant() -> std::optional<Token> {
		while (auto tok = raw_.next()) {
			if (is_trivia(tok->kind)) {
				pending_trivia_.push_back(std::move(*tok));
				continue;
			}
			return tok;
		}
		return std::nullopt;
	}

	std::string_view src_;
	RawLexer raw_;
	std::vector<Token> pending_trivia_;
	std::deque<Token> emit_queue_;
	std::optional<Token> next_;
};

}  // namespace detail

/// Returns true if `source` starts with a syntactically valid template list
/// (e.g. `"<i32, select(2, 3, a > b)>"`). Mirrors `recognize_template_list`
/// in lexer.rs; the check is done at the token level, tracking the lexer's
/// template machinery. `&&` and `||` at template depth fail the trial, as do
/// empty template argument lists (`<>`).
inline auto recognize_template_list(std::string_view source) -> bool {
	detail::TokenStream lex(source);
	auto first = lex.advance();
	if (!first || first->kind != TokenKind::SymLessThan)
		return false;
	// the first `<` opens the template under recognition at depth 0 (the
	// lookahead may already have changed the depth, so push 0 explicitly)
	lex.state_.template_depths.push_back(0);
	lex.recognizing_template_ = true;
	lex.opened_templates_ = 1;

	bool expect_arg = true;  // after `<` or a `,` an argument is due
	try {
		while (auto tok = lex.advance()) {
			if (tok->kind == TokenKind::TemplateArgsEnd &&
			    lex.opened_templates_ == 0) {
				return !expect_arg;  // the outermost template just closed
			}
			if (tok->kind == TokenKind::SymComma) {
				if (expect_arg)
					return false;
				expect_arg = true;
				continue;
			}
			expect_arg = false;
		}
	} catch (LexError const &) {
		return false;
	}
	return false;  // EOF before the template closed
}

/// Lex a WESL/WGSL source string into a vector of tokens (including comment
/// tokens), each carrying its byte span. Throws LexError on invalid input.
inline auto tokenize(std::string_view source) -> std::vector<Token> {
	detail::TokenStream stream(source);
	std::vector<Token> tokens;
	while (auto tok = stream.next_token())
		tokens.push_back(std::move(*tok));
	return tokens;
}

}  // namespace wesl
