// A recursive-descent parser for WGSL and WESL source text.
//
// Hand-written port of the LR grammar in
// wesl-rs/crates/wgsl-parse/src/grammar.lalrpop, producing the AST defined in
// wesl/syntax.hpp. The WESL extensions (imports, visibility, conditional
// compilation attributes, compound global declarations) follow
// wesl-spec/Imports.md and wesl-spec/ConditionalTranslation.md.
//
// Public entry points:
//   parse_translation_unit(source) -> std::expected<TranslationUnit,
//   Diagnostic> parse_statement(source)        -> std::expected<StatementNode,
//   Diagnostic> parse_expression(source)       -> std::expected<ExpressionNode,
//   Diagnostic>
//
// Errors are returned as `Diagnostic` (an `Error` plus source and `Span`), so
// callers can render compiler-style snippets with `Diagnostic::render()`.

#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "wesl/error.hpp"
#include "wesl/lexer.hpp"
#include "wesl/syntax.hpp"

namespace wesl {
namespace detail {

// -----------------------
// Enumerant parsing helpers (FromStr impls in wgsl-types/src/syntax.rs)
// -----------------------

[[nodiscard]] inline auto parse_diagnostic_severity(std::string_view s)
    -> std::optional<DiagnosticSeverity> {
	if (s == "error")
		return DiagnosticSeverity::Error;
	if (s == "warning")
		return DiagnosticSeverity::Warning;
	if (s == "info")
		return DiagnosticSeverity::Info;
	if (s == "off")
		return DiagnosticSeverity::Off;
	return std::nullopt;
}

[[nodiscard]] inline auto parse_builtin_value(std::string_view s)
    -> std::optional<BuiltinValue> {
	if (s == "vertex_index")
		return BuiltinValue::VertexIndex;
	if (s == "instance_index")
		return BuiltinValue::InstanceIndex;
	if (s == "clip_distances")
		return BuiltinValue::ClipDistances;
	if (s == "position")
		return BuiltinValue::Position;
	if (s == "front_facing")
		return BuiltinValue::FrontFacing;
	if (s == "frag_depth")
		return BuiltinValue::FragDepth;
	if (s == "primitive_index")
		return BuiltinValue::PrimitiveIndex;
	if (s == "sample_index")
		return BuiltinValue::SampleIndex;
	if (s == "sample_mask")
		return BuiltinValue::SampleMask;
	if (s == "local_invocation_id")
		return BuiltinValue::LocalInvocationId;
	if (s == "local_invocation_index")
		return BuiltinValue::LocalInvocationIndex;
	if (s == "global_invocation_id")
		return BuiltinValue::GlobalInvocationId;
	if (s == "global_invocation_index")
		return BuiltinValue::GlobalInvocationIndex;
	if (s == "workgroup_id")
		return BuiltinValue::WorkgroupId;
	if (s == "workgroup_index")
		return BuiltinValue::WorkgroupIndex;
	if (s == "num_workgroups")
		return BuiltinValue::NumWorkgroups;
	if (s == "subgroup_invocation_id")
		return BuiltinValue::SubgroupInvocationId;
	if (s == "subgroup_size")
		return BuiltinValue::SubgroupSize;
	if (s == "subgroup_id")
		return BuiltinValue::SubgroupId;
	if (s == "num_subgroups")
		return BuiltinValue::NumSubgroups;
	return std::nullopt;
}

[[nodiscard]] inline auto parse_interpolation_type(std::string_view s)
    -> std::optional<InterpolationType> {
	if (s == "perspective")
		return InterpolationType::Perspective;
	if (s == "linear")
		return InterpolationType::Linear;
	if (s == "flat")
		return InterpolationType::Flat;
	return std::nullopt;
}

[[nodiscard]] inline auto parse_interpolation_sampling(std::string_view s)
    -> std::optional<InterpolationSampling> {
	if (s == "center")
		return InterpolationSampling::Center;
	if (s == "centroid")
		return InterpolationSampling::Centroid;
	if (s == "sample")
		return InterpolationSampling::Sample;
	if (s == "first")
		return InterpolationSampling::First;
	if (s == "either")
		return InterpolationSampling::Either;
	return std::nullopt;
}

[[nodiscard]] inline auto parse_address_space(std::string_view s)
    -> std::optional<AddressSpace> {
	if (s == "function")
		return AddressSpace::Function;
	if (s == "private")
		return AddressSpace::Private;
	if (s == "workgroup")
		return AddressSpace::Workgroup;
	if (s == "uniform")
		return AddressSpace::Uniform;
	if (s == "storage")
		return AddressSpace::Storage;
	if (s == "immediate")
		return AddressSpace::Immediate;
	// "handle" cannot be spelled in WGSL
	return std::nullopt;
}

[[nodiscard]] inline auto parse_access_mode(std::string_view s)
    -> std::optional<AccessMode> {
	if (s == "read")
		return AccessMode::Read;
	if (s == "write")
		return AccessMode::Write;
	if (s == "read_write")
		return AccessMode::ReadWrite;
	return std::nullopt;
}

[[nodiscard]] inline auto address_space_name(AddressSpace as)
    -> std::string_view {
	switch (as) {
		case AddressSpace::Function:
			return "function";
		case AddressSpace::Private:
			return "private";
		case AddressSpace::Workgroup:
			return "workgroup";
		case AddressSpace::Uniform:
			return "uniform";
		case AddressSpace::Storage:
			return "storage";
		case AddressSpace::Handle:
			return "handle";
		case AddressSpace::Immediate:
			return "immediate";
	}
	return "unknown";
}

[[nodiscard]] inline auto access_mode_name(AccessMode am) -> std::string_view {
	switch (am) {
		case AccessMode::Read:
			return "read";
		case AccessMode::Write:
			return "write";
		case AccessMode::ReadWrite:
			return "read_write";
	}
	return "unknown";
}

/// Display name of a declaration kind, e.g. `var<storage, read_write>`.
[[nodiscard]] inline auto declaration_kind_name(
    Declaration::Kind kind,
    std::optional<std::pair<AddressSpace, std::optional<AccessMode>>> const
        &var_space) -> std::string {
	switch (kind) {
		case Declaration::Kind::Const:
			return "const";
		case Declaration::Kind::Override:
			return "override";
		case Declaration::Kind::Let:
			return "let";
		case Declaration::Kind::Var:
			break;
	}
	if (!var_space)
		return "var";
	std::string name = "var<";
	name += address_space_name(var_space->first);
	if (var_space->second) {
		name += ", ";
		name += access_mode_name(*var_space->second);
	}
	name += '>';
	return name;
}

[[nodiscard]] inline auto binary_operator_symbol(BinaryOperator op)
    -> std::string_view {
	switch (op) {
		case BinaryOperator::ShortCircuitOr:
			return "||";
		case BinaryOperator::ShortCircuitAnd:
			return "&&";
		case BinaryOperator::Addition:
			return "+";
		case BinaryOperator::Subtraction:
			return "-";
		case BinaryOperator::Multiplication:
			return "*";
		case BinaryOperator::Division:
			return "/";
		case BinaryOperator::Remainder:
			return "%";
		case BinaryOperator::Equality:
			return "==";
		case BinaryOperator::Inequality:
			return "!=";
		case BinaryOperator::LessThan:
			return "<";
		case BinaryOperator::LessThanEqual:
			return "<=";
		case BinaryOperator::GreaterThan:
			return ">";
		case BinaryOperator::GreaterThanEqual:
			return ">=";
		case BinaryOperator::BitwiseOr:
			return "|";
		case BinaryOperator::BitwiseAnd:
			return "&";
		case BinaryOperator::BitwiseXor:
			return "^";
		case BinaryOperator::ShiftLeft:
			return "<<";
		case BinaryOperator::ShiftRight:
			return ">>";
	}
	return "?";
}

// -----------------------
// Parser internals
// -----------------------

/// Internal exception carrying a fully-built Diagnostic; caught by the public
/// entry points and returned as std::unexpected.
struct ParseFailure {
	Diagnostic diag;
};

/// True for tokens usable as path idents in imports (`else` and the WESL
/// keywords are excluded; reserved words are allowed).
[[nodiscard]] inline auto is_path_ident_kind(TokenKind k) -> bool {
	return k == TokenKind::Ident || k == TokenKind::ReservedWord ||
	       (is_wgsl_keyword(k) && k != TokenKind::KwElse);
}

/// True for tokens usable as attribute names (idents, reserved words, WGSL
/// keywords and the `self`/`super`/`as`/`import` keywords).
[[nodiscard]] inline auto is_attribute_name_kind(TokenKind k) -> bool {
	return k == TokenKind::Ident || k == TokenKind::ReservedWord ||
	       is_wgsl_keyword(k) || k == TokenKind::KwSelf ||
	       k == TokenKind::KwSuper || k == TokenKind::KwAs ||
	       k == TokenKind::KwImport;
}

[[nodiscard]] inline auto is_assignment_operator(TokenKind k) -> bool {
	switch (k) {
		case TokenKind::SymEqual:
		case TokenKind::SymPlusEqual:
		case TokenKind::SymMinusEqual:
		case TokenKind::SymTimesEqual:
		case TokenKind::SymDivisionEqual:
		case TokenKind::SymModuloEqual:
		case TokenKind::SymAndEqual:
		case TokenKind::SymOrEqual:
		case TokenKind::SymXorEqual:
		case TokenKind::SymShiftRightAssign:
		case TokenKind::SymShiftLeftAssign:
			return true;
		default:
			return false;
	}
}

[[nodiscard]] inline auto to_assignment_operator(TokenKind k)
    -> AssignmentOperator {
	switch (k) {
		case TokenKind::SymEqual:
			return AssignmentOperator::Equal;
		case TokenKind::SymPlusEqual:
			return AssignmentOperator::PlusEqual;
		case TokenKind::SymMinusEqual:
			return AssignmentOperator::MinusEqual;
		case TokenKind::SymTimesEqual:
			return AssignmentOperator::TimesEqual;
		case TokenKind::SymDivisionEqual:
			return AssignmentOperator::DivisionEqual;
		case TokenKind::SymModuloEqual:
			return AssignmentOperator::ModuloEqual;
		case TokenKind::SymAndEqual:
			return AssignmentOperator::AndEqual;
		case TokenKind::SymOrEqual:
			return AssignmentOperator::OrEqual;
		case TokenKind::SymXorEqual:
			return AssignmentOperator::XorEqual;
		case TokenKind::SymShiftRightAssign:
			return AssignmentOperator::ShiftRightAssign;
		case TokenKind::SymShiftLeftAssign:
			return AssignmentOperator::ShiftLeftAssign;
		default:
			return AssignmentOperator::Equal;
	}
}

/// Grammar-based template-list trial: returns true if `source` (which must
/// start at the `<`) is a syntactically valid template list, parsing the
/// arguments with the full expression grammar. This matches the reference
/// implementation, where the lalrpop parser's `TryTemplateList` entry point
/// decides whether `<` opens a template list (a purely token-level check
/// would accept e.g. `a < b; ... c > d`, which is a comparison).
[[nodiscard]] inline auto parser_recognize_template_list(
    std::string_view source) -> bool;

/// A pull-based token source with template-list disambiguation. Mirrors
/// `detail::TokenStream::advance`, but tokens are produced lazily (so the
/// grammar-based trial parse only lexes as far as it needs) and the trial
/// uses `parser_recognize_template_list`. When `first_lt_is_template` is set,
/// the first token is a `<` that opens a template under recognition. Throws
/// LexError on invalid input.
class TokenSource {
 public:
	explicit TokenSource(std::string_view source,
	                     bool first_lt_is_template = false)
	    : src_(source),
	      raw_(source, state_),
	      first_lt_is_template_(first_lt_is_template) { }

	// `raw_` holds a reference to `state_`, so the implicitly-generated
	// copy/move would leave it bound to the source object's state; rebind it.
	TokenSource(TokenSource const &) = delete;
	TokenSource &operator=(TokenSource const &) = delete;
	TokenSource(TokenSource &&other) noexcept
	    : src_(other.src_),
	      state_(std::move(other.state_)),
	      raw_(other.src_, state_),
	      next_(std::move(other.next_)),
	      initialized_(other.initialized_),
	      first_lt_is_template_(other.first_lt_is_template_) { }
	TokenSource &operator=(TokenSource &&) = delete;
	~TokenSource() = default;

	/// The next significant token, applying template-start recognition.
	/// Returns nullopt at end of input.
	auto next() -> std::optional<Token> {
		if (!initialized_) {
			initialized_ = true;
			next_ = next_significant();
			if (first_lt_is_template_ && next_ &&
			    next_->kind == TokenKind::SymLessThan) {
				next_->kind = TokenKind::TemplateArgsStart;
				state_.template_depths.push_back(state_.depth);
			}
		}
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
		// after an identifier or WGSL keyword, a `<` may start a template
		// list: run the grammar-based trial parse to decide
		if ((cur->kind == TokenKind::Ident || is_wgsl_keyword(cur->kind)) && nxt &&
		    nxt->kind == TokenKind::SymLessThan) {
			if (parser_recognize_template_list(src_.substr(nxt->span.start))) {
				nxt->kind = TokenKind::TemplateArgsStart;
				state_.template_depths.push_back(state_.depth);
			}
		}
		next_ = std::move(nxt);
		return cur;
	}

 private:
	auto next_significant() -> std::optional<Token> {
		while (auto tok = raw_.next()) {
			if (is_trivia(tok->kind))
				continue;
			return tok;
		}
		return std::nullopt;
	}

	std::string_view src_;
	LexerState state_;
	RawLexer raw_;
	std::optional<Token> next_;
	bool initialized_ = false;
	bool first_lt_is_template_ = false;
};

/// The recursive-descent parser. Tokens are pulled lazily from a
/// `TokenSource` into a vector and consumed with a cursor.
class Parser {
 public:
	explicit Parser(std::string_view source)
	    : src_(source), source_(source, false) {
		eof_ = Token{TokenKind::LineComment, Span{src_.size(), src_.size()}, ""};
	}

	// Constructor from a custom token source (used by the template-list
	// trial).
	Parser(TokenSource source, std::string_view src)
	    : src_(src), source_(std::move(source)) {
		eof_ = Token{TokenKind::LineComment, Span{src_.size(), src_.size()}, ""};
	}

	/// Try to parse `<` TemplateArgCommaList TemplateArgsEnd; used by
	/// `parser_recognize_template_list`.
	auto try_template_list() -> bool {
		try {
			if (!is(TokenKind::TemplateArgsStart))
				return false;
			take();
			parse_template_arg();
			while (is(TokenKind::SymComma)) {
				take();
				if (is(TokenKind::TemplateArgsEnd))
					break;
				parse_template_arg();
			}
			return is(TokenKind::TemplateArgsEnd);
		} catch (ParseFailure const &) {
			return false;
		}
	}

	// -----------------------
	// Entry points (used by the public functions below)
	// -----------------------

	auto parse_translation_unit() -> TranslationUnit {
		TranslationUnit tu;
		// imports come first: attribute* visibility? 'import' ...
		while (true) {
			std::size_t save = pos_;
			Attributes attrs = parse_attributes();
			Visibility vis = parse_visibility();
			if (peek().kind == TokenKind::KwImport) {
				tu.imports.push_back(parse_import_rest(attrs, vis));
			} else {
				pos_ = save;
				break;
			}
		}
		// then global directives: attribute* ('diagnostic' | 'enable' | 'requires')
		while (true) {
			std::size_t save = pos_;
			Attributes attrs = parse_attributes();
			TokenKind k = peek().kind;
			if (k == TokenKind::KwDiagnostic || k == TokenKind::KwEnable ||
			    k == TokenKind::KwRequires) {
				tu.global_directives.push_back(parse_global_directive(attrs));
			} else {
				pos_ = save;
				break;
			}
		}
		// then global declarations until EOF
		while (!at_end())
			tu.global_declarations.push_back(parse_global_declaration_node());
		return tu;
	}

	auto parse_statement_entry() -> StatementNode {
		StatementNode node = parse_statement_node();
		expect_end();
		return node;
	}

	auto parse_expression_entry() -> ExpressionNode {
		ExpressionNode node = parse_expression_node();
		expect_end();
		return node;
	}

	auto expect_end() -> void {
		if (!at_end()) {
			Token const &t = peek();
			fail(t.span, "extra token `" + t.text + "` at the end of the file");
		}
	}

 private:
	// -----------------------
	// Token cursor (lazy: pulls from `source_` on demand)
	// -----------------------

	// Ensure `toks_` holds at least up to index `i`.
	auto ensure(std::size_t i) const -> void {
		while (toks_.size() <= i) {
			std::optional<Token> t;
			try {
				t = source_.next();
			} catch (LexError const &) {
				std::size_t at = toks_.empty() ? 0 : toks_.back().span.end;
				fail(Span{at, src_.size()}, "invalid token");
			}
			if (!t)
				break;
			toks_.push_back(std::move(*t));
		}
	}

	[[nodiscard]] auto at_end() const -> bool {
		ensure(pos_);
		return pos_ >= toks_.size();
	}

	[[nodiscard]] auto peek(std::size_t off = 0) const -> Token const & {
		ensure(pos_ + off);
		std::size_t i = pos_ + off;
		return i < toks_.size() ? toks_[i] : eof_;
	}

	[[nodiscard]] auto is(TokenKind k) const -> bool { return peek().kind == k; }

	auto take() -> Token {
		static_cast<void>(peek());
		if (pos_ < toks_.size()) {
			last_end_ = toks_[pos_].span.end;
			return toks_[pos_++];
		}
		last_end_ = src_.size();
		return eof_;
	}

	auto expect(TokenKind k, std::string_view what) -> Token {
		if (peek().kind != k)
			fail_unexpected(what);
		return take();
	}

	[[noreturn]] auto fail(Span span, std::string message) const -> void {
		Diagnostic d;
		d.error = Error{ErrorKind::Parse, std::move(message)};
		d.span = span;
		d.source = std::string(src_);
		throw ParseFailure{std::move(d)};
	}

	[[noreturn]] auto fail_unexpected(std::string_view expected) const -> void {
		if (at_end()) {
			fail(Span{src_.size(), src_.size()},
			     "unexpected end of file, expected " + std::string(expected));
		}
		Token const &t = peek();
		fail(t.span, "unexpected token `" + t.text + "`, expected " +
		                 std::string(expected));
	}

	[[nodiscard]] auto node_span(std::size_t start) const -> Span {
		return Span{start, last_end_};
	}

	// -----------------------
	// Names and idents
	// -----------------------

	// Name: an identifier token; reserved words are rejected.
	auto parse_name() -> std::string {
		Token const &t = peek();
		if (t.kind == TokenKind::Ident)
			return take().text;
		if (t.kind == TokenKind::ReservedWord) {
			std::string word = t.text;
			fail(t.span, "use of a reserved word `" + word + "`");
		}
		fail_unexpected("identifier");
	}

	auto parse_ident() -> Ident { return Ident::create(parse_name()); }

	// PathIdent: also allows reserved words and most keywords.
	auto parse_path_ident() -> std::string {
		Token const &t = peek();
		if (is_path_ident_kind(t.kind))
			return take().text;
		fail_unexpected("identifier");
	}

	auto parse_visibility() -> Visibility {
		if (is(TokenKind::KwPublic)) {
			take();
			return Visibility::Public;
		}
		if (is(TokenKind::KwPrivate)) {
			take();
			return Visibility::Private;
		}
		return Visibility::Package;
	}

	// -----------------------
	// Module paths (WESL)
	// -----------------------

	[[nodiscard]] auto looks_like_path_origin() const -> bool {
		if (peek(1).kind != TokenKind::SymColonColon)
			return false;
		TokenKind k = peek().kind;
		return k == TokenKind::KwSelf || k == TokenKind::KwSuper ||
		       k == TokenKind::KwPackage || is_path_ident_kind(k);
	}

	auto parse_module_path() -> ModulePath {
		PathOrigin origin;
		if (is(TokenKind::KwSelf)) {
			take();
			expect(TokenKind::SymColonColon, "`::`");
			origin = RelativeOrigin{0};
		} else if (is(TokenKind::KwSuper)) {
			take();
			expect(TokenKind::SymColonColon, "`::`");
			int n = 1;
			while (is(TokenKind::KwSuper) &&
			       peek(1).kind == TokenKind::SymColonColon) {
				take();
				take();
				++n;
			}
			origin = RelativeOrigin{n};
		} else if (is(TokenKind::KwPackage)) {
			take();
			expect(TokenKind::SymColonColon, "`::`");
			origin = AbsoluteOrigin{};
		} else {
			origin = PackageOrigin{parse_path_ident()};
			expect(TokenKind::SymColonColon, "`::`");
		}
		std::vector<std::string> components;
		while (is_path_ident_kind(peek().kind) &&
		       peek(1).kind == TokenKind::SymColonColon) {
			components.push_back(take().text);
			take();  // `::`
		}
		return ModulePath(origin, std::move(components));
	}

	// -----------------------
	// Literals
	// -----------------------

	[[nodiscard]] static auto parse_int64(std::string const &text,
	                                      std::size_t offset,
	                                      int base) -> std::int64_t {
		std::int64_t value = 0;
		std::from_chars(text.data() + offset, text.data() + text.size(), value,
		                base);
		return value;
	}

	[[nodiscard]] static auto parse_float64(std::string const &text) -> double {
		return std::strtod(text.c_str(), nullptr);
	}

	[[nodiscard]] static auto parse_float32(std::string const &text) -> float {
		return static_cast<float>(std::strtod(text.c_str(), nullptr));
	}

	// Decimal integer literals may not have leading zeros (`07` lexes as `0`
	// followed by `7` in the reference lexer, which is a parse error). `digits`
	// is the literal text without any i/u suffix.
	auto check_leading_zero(Token const &t, std::string_view digits) const
	    -> void {
		bool hex = digits.size() > 2 && digits[0] == '0' &&
		           (digits[1] == 'x' || digits[1] == 'X');
		if (!hex && digits.size() > 1 && digits[0] == '0') {
			// emulate the reference lexer splitting off the first `0`
			fail(Span{t.span.start + 1uz, t.span.end},
			     "unexpected token `" + std::string(digits.substr(1)) + "`");
		}
	}

	auto parse_literal(Token const &t) -> LiteralExpression {
		switch (t.kind) {
			case TokenKind::AbstractInt:
				check_leading_zero(t, t.text);
				if (t.text.size() > 2 && t.text[0] == '0' &&
				    (t.text[1] == 'x' || t.text[1] == 'X'))
					return parse_int64(t.text, 2, 16);
				return parse_int64(t.text, 0, 10);
			case TokenKind::AbstractFloat:
				return parse_float64(t.text);
			case TokenKind::I32: {
				std::string digits = t.text.substr(0, t.text.size() - 1);
				check_leading_zero(t, digits);
				bool hex = digits.size() > 2 && digits[0] == '0' &&
				           (digits[1] == 'x' || digits[1] == 'X');
				std::int64_t v =
				    hex ? parse_int64(digits, 2, 16) : parse_int64(digits, 0, 10);
				return static_cast<std::int32_t>(v);
			}
			case TokenKind::U32: {
				std::string digits = t.text.substr(0, t.text.size() - 1);
				check_leading_zero(t, digits);
				bool hex = digits.size() > 2 && digits[0] == '0' &&
				           (digits[1] == 'x' || digits[1] == 'X');
				std::uint64_t value = 0;
				if (hex) {
					std::from_chars(digits.data() + 2, digits.data() + digits.size(),
					                value, 16);
				} else {
					std::from_chars(digits.data(), digits.data() + digits.size(), value,
					                10);
				}
				return static_cast<std::uint32_t>(value);
			}
			case TokenKind::F32:
				return parse_float32(t.text.substr(0, t.text.size() - 1));
			case TokenKind::F16:
				return F16Lit{parse_float32(t.text.substr(0, t.text.size() - 1))};
			case TokenKind::KwTrue:
				return true;
			case TokenKind::KwFalse:
				return false;
			default:
				fail(t.span, "expected a literal");
		}
	}

	// -----------------------
	// Template lists and type expressions
	// -----------------------

	auto parse_template_arg() -> TemplateArg {
		std::size_t start = peek().span.start;
		if (is(TokenKind::KwPrivate)) {
			// WESL extension: the `private` keyword is a valid template argument
			take();
			TypeExpression ty;
			ty.ident = Ident::create("private");
			return TemplateArg{ExpressionNode(Expression(ty), node_span(start))};
		}
		return TemplateArg{parse_expression_node()};
	}

	// TemplateList: TemplateArgsStart TemplateArgCommaList TemplateArgsEnd
	auto parse_template_list() -> std::vector<TemplateArg> {
		expect(TokenKind::TemplateArgsStart, "start of template");
		std::vector<TemplateArg> args;
		args.push_back(parse_template_arg());
		while (is(TokenKind::SymComma)) {
			take();
			if (is(TokenKind::TemplateArgsEnd))
				break;
			args.push_back(parse_template_arg());
		}
		expect(TokenKind::TemplateArgsEnd, "end of template");
		return args;
	}

	// TemplateElaboratedIdent: ModulePath? Ident TemplateList?
	auto parse_template_elaborated_ident() -> TypeExpression {
		TypeExpression ty;
		if (looks_like_path_origin())
			ty.path = parse_module_path();
		ty.ident = parse_ident();
		if (is(TokenKind::TemplateArgsStart))
			ty.template_args = parse_template_list();
		return ty;
	}

	auto parse_type_specifier() -> TypeExpression {
		return parse_template_elaborated_ident();
	}

	// -----------------------
	// Expressions
	// -----------------------

	// ArgumentExpressionList: '(' ExpressionCommaList? ')'
	auto parse_argument_expression_list() -> std::vector<ExpressionNode> {
		expect(TokenKind::SymParenLeft, "`(`");
		std::vector<ExpressionNode> args;
		if (!is(TokenKind::SymParenRight)) {
			args.push_back(parse_expression_node());
			while (is(TokenKind::SymComma)) {
				take();
				if (is(TokenKind::SymParenRight))
					break;
				args.push_back(parse_expression_node());
			}
		}
		expect(TokenKind::SymParenRight, "`)`");
		return args;
	}

	auto parse_expression_node() -> ExpressionNode {
		[[maybe_unused]] NestingScope const nesting{enter_nesting()};
		ExpressionNode left = parse_relational_node();
		TokenKind k = peek().kind;
		if (k == TokenKind::SymAndAnd || k == TokenKind::SymOrOr) {
			// ShortCircuitExpression: chain of &&/|| over relational operands
			std::vector<std::pair<BinaryOperator, ExpressionNode>> chain;
			while (is(TokenKind::SymAndAnd) || is(TokenKind::SymOrOr)) {
				BinaryOperator op = is(TokenKind::SymAndAnd)
				                        ? BinaryOperator::ShortCircuitAnd
				                        : BinaryOperator::ShortCircuitOr;
				take();
				chain.emplace_back(op, parse_relational_node());
			}
			return fold_same_operator(left, chain);
		}
		if (k == TokenKind::SymAnd || k == TokenKind::SymOr ||
		    k == TokenKind::SymXor) {
			// BitwiseExpression: chain of & | ^ over *unary* operands, so a
			// binary left operand (e.g. `a == b & c`) is a syntax error.
			if (std::holds_alternative<BinaryExpression>(left.node_ref()))
				fail_unexpected("expression");
			std::vector<std::pair<BinaryOperator, ExpressionNode>> chain;
			while (is(TokenKind::SymAnd) || is(TokenKind::SymOr) ||
			       is(TokenKind::SymXor)) {
				BinaryOperator op = is(TokenKind::SymAnd)  ? BinaryOperator::BitwiseAnd
				                    : is(TokenKind::SymOr) ? BinaryOperator::BitwiseOr
				                                           : BinaryOperator::BitwiseXor;
				take();
				chain.emplace_back(op, parse_unary_node());
			}
			return fold_same_operator(left, chain);
		}
		return left;
	}

	// Fold a flat operator chain into a left-associative tree, requiring all
	// operators to be identical (port of `fold_same_operator`).
	auto fold_same_operator(
	    ExpressionNode left,
	    std::vector<std::pair<BinaryOperator, ExpressionNode>> const &chain)
	    -> ExpressionNode {
		if (chain.empty())
			return left;
		BinaryOperator first_op = chain.front().first;
		for (auto const &[op, right] : chain) {
			if (op != first_op) {
				fail(Span{left.span.start, last_end_},
				     "cannot mix `" + std::string(binary_operator_symbol(first_op)) +
				         "` and `" + std::string(binary_operator_symbol(op)) +
				         "` operators without parentheses");
			}
			Span s = left.span.extend(right.span);
			left = ExpressionNode(Expression(BinaryExpression{op, left, right}), s);
		}
		return left;
	}

	[[nodiscard]] static auto relational_operator(TokenKind k)
	    -> std::optional<BinaryOperator> {
		switch (k) {
			case TokenKind::SymLessThan:
				return BinaryOperator::LessThan;
			case TokenKind::SymGreaterThan:
				return BinaryOperator::GreaterThan;
			case TokenKind::SymLessThanEqual:
				return BinaryOperator::LessThanEqual;
			case TokenKind::SymGreaterThanEqual:
				return BinaryOperator::GreaterThanEqual;
			case TokenKind::SymEqualEqual:
				return BinaryOperator::Equality;
			case TokenKind::SymNotEqual:
				return BinaryOperator::Inequality;
			default:
				return std::nullopt;
		}
	}

	// ExpressionRelational: left-associative chain over shift operands.
	auto parse_relational_node() -> ExpressionNode {
		ExpressionNode left = parse_shift_node();
		while (auto op = relational_operator(peek().kind)) {
			take();
			ExpressionNode right = parse_shift_node();
			Span s = left.span.extend(right.span);
			left = ExpressionNode(Expression(BinaryExpression{*op, left, right}), s);
		}
		return left;
	}

	// ExpressionShift: a single `<<`/`>>` whose operands are unary-level; a
	// binary left operand such as `1 + 2 << 3` is a syntax error, matching
	// the lalrpop grammar.
	auto parse_shift_node() -> ExpressionNode {
		ExpressionNode left = parse_additive_node();
		if (is(TokenKind::SymShiftLeft) || is(TokenKind::SymShiftRight)) {
			if (std::holds_alternative<BinaryExpression>(left.node_ref()))
				fail_unexpected("expression");
			BinaryOperator op = is(TokenKind::SymShiftLeft)
			                        ? BinaryOperator::ShiftLeft
			                        : BinaryOperator::ShiftRight;
			take();
			ExpressionNode right = parse_unary_node();
			Span s = left.span.extend(right.span);
			left = ExpressionNode(Expression(BinaryExpression{op, left, right}), s);
		}
		return left;
	}

	// ExpressionAdditive: left-associative chain over multiplicative operands,
	// including the `5--7` quirk (`x = 5--7` parses as `x = 5 - (-7)`).
	auto parse_additive_node() -> ExpressionNode {
		ExpressionNode left = parse_multiplicative_node();
		while (is(TokenKind::SymPlus) || is(TokenKind::SymMinus) ||
		       is(TokenKind::SymMinusMinus)) {
			if (is(TokenKind::SymMinusMinus)) {
				Token mm = take();
				ExpressionNode right = parse_multiplicative_node();
				Span inner{mm.span.start + 1uz, right.span.end};
				ExpressionNode neg(
				    Expression(UnaryExpression{UnaryOperator::Negation, right}), inner);
				Span s = left.span.extend(right.span);
				left = ExpressionNode(Expression(BinaryExpression{
				                          BinaryOperator::Subtraction, left, neg}),
				                      s);
			} else {
				BinaryOperator op = is(TokenKind::SymPlus)
				                        ? BinaryOperator::Addition
				                        : BinaryOperator::Subtraction;
				take();
				ExpressionNode right = parse_multiplicative_node();
				Span s = left.span.extend(right.span);
				left = ExpressionNode(Expression(BinaryExpression{op, left, right}), s);
			}
		}
		return left;
	}

	// ExpressionMultiplicative: left-associative chain over unary operands.
	auto parse_multiplicative_node() -> ExpressionNode {
		ExpressionNode left = parse_unary_node();
		while (is(TokenKind::SymStar) || is(TokenKind::SymForwardSlash) ||
		       is(TokenKind::SymModulo)) {
			BinaryOperator op =
			    is(TokenKind::SymStar)           ? BinaryOperator::Multiplication
					: is(TokenKind::SymForwardSlash) ? BinaryOperator::Division
					                                 : BinaryOperator::Remainder;
			take();
			ExpressionNode right = parse_unary_node();
			Span s = left.span.extend(right.span);
			left = ExpressionNode(Expression(BinaryExpression{op, left, right}), s);
		}
		return left;
	}

	auto parse_unary_node() -> ExpressionNode {
		[[maybe_unused]] NestingScope const nesting{enter_nesting()};
		std::size_t start = peek().span.start;
		TokenKind k = peek().kind;
		if (k == TokenKind::SymMinus || k == TokenKind::SymBang ||
		    k == TokenKind::SymTilde || k == TokenKind::SymStar ||
		    k == TokenKind::SymAnd) {
			UnaryOperator op =
			    k == TokenKind::SymMinus   ? UnaryOperator::Negation
					: k == TokenKind::SymBang  ? UnaryOperator::LogicalNegation
					: k == TokenKind::SymTilde ? UnaryOperator::BitwiseComplement
					: k == TokenKind::SymStar  ? UnaryOperator::Indirection
					                           : UnaryOperator::AddressOf;
			take();
			ExpressionNode operand = parse_unary_node();
			return ExpressionNode(Expression(UnaryExpression{op, operand}),
			                      node_span(start));
		}
		return parse_primary_node();
	}

	auto parse_primary_node() -> ExpressionNode {
		std::size_t start = peek().span.start;
		ExpressionNode node = [&]() -> ExpressionNode {
			Token const &t = peek();
			if (is_numeric_literal(t.kind) || t.kind == TokenKind::KwTrue ||
			    t.kind == TokenKind::KwFalse) {
				Token lit = take();
				return ExpressionNode(Expression(parse_literal(lit)), node_span(start));
			}
			if (t.kind == TokenKind::SymParenLeft) {
				take();
				ExpressionNode inner = parse_expression_node();
				expect(TokenKind::SymParenRight, "`)`");
				return ExpressionNode(Expression(ParenthesizedExpression{inner}),
				                      node_span(start));
			}
			if (t.kind == TokenKind::Ident || looks_like_path_origin()) {
				TypeExpression ty = parse_template_elaborated_ident();
				if (is(TokenKind::SymParenLeft)) {
					auto args = parse_argument_expression_list();
					return ExpressionNode(Expression(FunctionCall{ty, args}),
					                      node_span(start));
				}
				return ExpressionNode(Expression(ty), node_span(start));
			}
			fail_unexpected("expression");
		}();
		// postfix: `.member` and `[index]`
		while (is(TokenKind::SymPeriod) || is(TokenKind::SymBracketLeft)) {
			if (is(TokenKind::SymPeriod)) {
				take();
				Ident member = parse_ident();
				node =
				    ExpressionNode(Expression(NamedComponentExpression{node, member}),
						               node_span(start));
			} else {
				take();
				ExpressionNode index = parse_expression_node();
				expect(TokenKind::SymBracketRight, "`]`");
				node = ExpressionNode(Expression(IndexingExpression{node, index}),
				                      node_span(start));
			}
		}
		return node;
	}

	// LhsExpression: used on the left of assignments and ++/--. When
	// `no_paren` is set (the statement had attributes), the lhs may not start
	// with `(`, so that `@attr(x) (y) = z` stays unambiguous.
	auto parse_lhs(bool no_paren) -> ExpressionNode {
		[[maybe_unused]] NestingScope const nesting{enter_nesting()};
		std::size_t start = peek().span.start;
		if (is(TokenKind::SymStar) || is(TokenKind::SymAnd)) {
			UnaryOperator op = is(TokenKind::SymStar) ? UnaryOperator::Indirection
			                                          : UnaryOperator::AddressOf;
			take();
			ExpressionNode operand = parse_lhs(true);
			return ExpressionNode(Expression(UnaryExpression{op, operand}),
			                      node_span(start));
		}
		ExpressionNode node = [&]() -> ExpressionNode {
			if (is(TokenKind::SymParenLeft)) {
				if (no_paren)
					fail_unexpected("expression");  // `@attr (x) = ...`
				take();
				ExpressionNode inner = parse_lhs(true);
				expect(TokenKind::SymParenRight, "`)`");
				return ExpressionNode(Expression(ParenthesizedExpression{inner}),
				                      node_span(start));
			}
			TypeExpression ty = parse_template_elaborated_ident();
			if (is(TokenKind::SymParenLeft)) {
				auto args = parse_argument_expression_list();
				return ExpressionNode(Expression(FunctionCall{ty, args}),
				                      node_span(start));
			}
			return ExpressionNode(Expression(ty), node_span(start));
		}();
		while (is(TokenKind::SymPeriod) || is(TokenKind::SymBracketLeft)) {
			if (is(TokenKind::SymPeriod)) {
				take();
				Ident member = parse_ident();
				node =
				    ExpressionNode(Expression(NamedComponentExpression{node, member}),
						               node_span(start));
			} else {
				take();
				ExpressionNode index = parse_expression_node();
				expect(TokenKind::SymBracketRight, "`]`");
				node = ExpressionNode(Expression(IndexingExpression{node, index}),
				                      node_span(start));
			}
		}
		return node;
	}

	// -----------------------
	// Attributes
	// -----------------------

	[[nodiscard]] static auto ident_of(ExpressionNode const &e)
	    -> std::optional<Ident> {
		if (auto const *ty = std::get_if<TypeExpression>(&e.node_ref()))
			if (!ty->template_args)
				return ty->ident;
		return std::nullopt;
	}

	auto make_attribute(std::string const &name,
	                    std::optional<std::vector<ExpressionNode>> const &args,
	                    Span span) -> Attribute {
		auto fail_attr = [&](std::string_view msg) {
			fail(span, "invalid `" + name + "` attribute, " + std::string(msg));
		};
		auto one_arg = [&]() -> std::optional<ExpressionNode> {
			if (args && args->size() == 1)
				return (*args)[0];
			return std::nullopt;
		};
		auto zero_args = [&]() -> bool { return !args.has_value(); };

		if (name == "align") {
			if (auto e = one_arg())
				return Attribute(AlignAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "binding") {
			if (auto e = one_arg())
				return Attribute(BindingAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "blend_src") {
			if (auto e = one_arg())
				return Attribute(BlendSrcAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "group") {
			if (auto e = one_arg())
				return Attribute(GroupAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "id") {
			if (auto e = one_arg())
				return Attribute(IdAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "location") {
			if (auto e = one_arg())
				return Attribute(LocationAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "size") {
			if (auto e = one_arg())
				return Attribute(SizeAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "builtin") {
			if (auto e = one_arg()) {
				if (auto id = ident_of(*e)) {
					if (auto b = parse_builtin_value(id->name()))
						return Attribute(*b);
					fail_attr("the argument is not a valid built-in value name");
				}
				fail_attr("the argument is not a valid built-in value name");
			}
			fail_attr("expected 1 argument");
		}
		if (name == "const") {
			if (zero_args())
				return Attribute(ConstAttr{});
			fail_attr("expected 0 arguments");
		}
		if (name == "invariant") {
			if (zero_args())
				return Attribute(InvariantAttr{});
			fail_attr("expected 0 arguments");
		}
		if (name == "must_use") {
			if (zero_args())
				return Attribute(MustUseAttr{});
			fail_attr("expected 0 arguments");
		}
		if (name == "vertex") {
			if (zero_args())
				return Attribute(VertexAttr{});
			fail_attr("expected 0 arguments");
		}
		if (name == "fragment") {
			if (zero_args())
				return Attribute(FragmentAttr{});
			fail_attr("expected 0 arguments");
		}
		if (name == "compute") {
			if (zero_args())
				return Attribute(ComputeAttr{});
			fail_attr("expected 0 arguments");
		}
		if (name == "diagnostic") {
			if (args && args->size() == 2) {
				auto sev = ident_of((*args)[0]).and_then([](Ident const &id) {
					return parse_diagnostic_severity(id.name());
				});
				std::optional<std::string> rule;
				ExpressionNode const &e2 = (*args)[1];
				if (auto id = ident_of(e2)) {
					rule = id->name();
				} else if (auto const *nc =
				               std::get_if<NamedComponentExpression>(&e2.node_ref())) {
					if (auto base = ident_of(nc->base))
						rule = base->name() + "." + nc->component.name();
				}
				if (sev && rule)
					return Attribute(DiagnosticAttribute{*sev, *rule});
				fail_attr("invalid arguments");
			}
			fail_attr("expected 1 argument");
		}
		if (name == "interpolate") {
			if (args && args->size() == 2) {
				auto ty = ident_of((*args)[0]).and_then([](Ident const &id) {
					return parse_interpolation_type(id.name());
				});
				auto sampling = ident_of((*args)[1]).and_then([](Ident const &id) {
					return parse_interpolation_sampling(id.name());
				});
				if (ty && sampling)
					return Attribute(InterpolateAttribute{*ty, *sampling});
				fail_attr("invalid arguments");
			}
			if (args && args->size() == 1) {
				auto ty = ident_of((*args)[0]).and_then([](Ident const &id) {
					return parse_interpolation_type(id.name());
				});
				if (ty)
					return Attribute(InterpolateAttribute{*ty, std::nullopt});
				fail_attr("invalid arguments");
			}
			fail_attr("invalid arguments");
		}
		if (name == "workgroup_size") {
			if (args && args->size() >= 1 && args->size() <= 3) {
				WorkgroupSizeAttribute w;
				w.x = (*args)[0];
				if (args->size() >= 2)
					w.y = (*args)[1];
				if (args->size() == 3)
					w.z = (*args)[2];
				return Attribute(w);
			}
			fail_attr("expected 1-3 arguments");
		}
		// WESL conditional compilation attributes
		if (name == "if") {
			if (auto e = one_arg())
				return Attribute(IfAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "elif") {
			if (auto e = one_arg())
				return Attribute(ElifAttr{*e});
			fail_attr("expected 1 argument");
		}
		if (name == "else") {
			if (zero_args())
				return Attribute(ElseAttr{});
			fail_attr("expected 0 arguments");
		}
		return Attribute(CustomAttribute{name, args});
	}

	auto parse_attribute() -> AttributeNode {
		std::size_t start = peek().span.start;
		expect(TokenKind::SymAttr, "`@`");
		Token const &name_tok = peek();
		if (!is_attribute_name_kind(name_tok.kind))
			fail_unexpected("attribute name");
		take();
		std::string name = name_tok.text;
		std::optional<std::vector<ExpressionNode>> args;
		if (is(TokenKind::SymParenLeft))
			args = parse_argument_expression_list();
		Attribute attr = make_attribute(name, args, node_span(start));
		return AttributeNode(attr, node_span(start));
	}

	auto parse_attributes() -> Attributes {
		Attributes out;
		while (is(TokenKind::SymAttr))
			out.push_back(parse_attribute());
		return out;
	}

	// -----------------------
	// Statements
	// -----------------------

	auto parse_statement_node() -> StatementNode {
		[[maybe_unused]] NestingScope const nesting{enter_nesting()};
		std::size_t start = peek().span.start;
		Attributes attrs = parse_attributes();
		Statement stmt = parse_statement_rest(attrs);
		return StatementNode(stmt, node_span(start));
	}

	auto parse_compound_body(Attributes attrs) -> CompoundStatement {
		expect(TokenKind::SymBraceLeft, "`{`");
		std::vector<StatementNode> stmts;
		while (!at_end() && !is(TokenKind::SymBraceRight))
			stmts.push_back(parse_statement_node());
		expect(TokenKind::SymBraceRight, "`}`");
		return CompoundStatement{attrs, std::move(stmts)};
	}

	auto parse_compound_with_attrs() -> CompoundStatement {
		return parse_compound_body(parse_attributes());
	}

	auto parse_continuing_statement() -> ContinuingStatement {
		Attributes attrs = parse_attributes();
		expect(TokenKind::KwContinuing, "`continuing`");
		Attributes body_attrs = parse_attributes();
		expect(TokenKind::SymBraceLeft, "`{`");
		std::vector<StatementNode> stmts;
		std::optional<BreakIfStatement> break_if;
		while (!at_end() && !is(TokenKind::SymBraceRight)) {
			std::size_t save = pos_;
			Attributes battrs = parse_attributes();
			if (is(TokenKind::KwBreak) && peek(1).kind == TokenKind::KwIf) {
				take();  // break
				take();  // if
				ExpressionNode cond = parse_expression_node();
				expect(TokenKind::SymSemicolon, "`;`");
				break_if = BreakIfStatement{std::move(battrs), cond};
			} else {
				pos_ = save;
				stmts.push_back(parse_statement_node());
			}
		}
		expect(TokenKind::SymBraceRight, "`}`");
		return ContinuingStatement{
		    std::move(attrs),
		    CompoundStatement{std::move(body_attrs), std::move(stmts)},
		    std::move(break_if)};
	}

	auto parse_if_statement(Attributes attrs) -> IfStatement {
		expect(TokenKind::KwIf, "`if`");
		ExpressionNode cond = parse_expression_node();
		CompoundStatement body = parse_compound_with_attrs();
		IfClause if_clause{cond, std::move(body)};
		std::vector<ElseIfClause> else_ifs;
		while (is(TokenKind::KwElse) && peek(1).kind == TokenKind::KwIf) {
			take();  // else
			take();  // if
			ExpressionNode c = parse_expression_node();
			CompoundStatement b = parse_compound_with_attrs();
			else_ifs.push_back(ElseIfClause{c, std::move(b)});
		}
		std::optional<ElseClause> else_clause;
		if (is(TokenKind::KwElse)) {
			take();
			else_clause = ElseClause{parse_compound_with_attrs()};
		}
		return IfStatement{std::move(attrs), if_clause, std::move(else_ifs),
		                   std::move(else_clause)};
	}

	auto parse_case_selector() -> CaseSelector {
		if (is(TokenKind::KwDefault)) {
			take();
			return CaseSelector(DefaultSelector{});
		}
		return CaseSelector(parse_expression_node());
	}

	auto parse_switch_statement(Attributes attrs) -> SwitchStatement {
		expect(TokenKind::KwSwitch, "`switch`");
		ExpressionNode expr = parse_expression_node();
		Attributes body_attrs = parse_attributes();
		expect(TokenKind::SymBraceLeft, "`{`");
		std::vector<SwitchClause> clauses;
		while (true) {
			// a clause may carry attributes (e.g. `@if(cond) case 1: {}`)
			std::size_t save = pos_;
			Attributes cattrs = parse_attributes();
			if (!is(TokenKind::KwCase) && !is(TokenKind::KwDefault)) {
				pos_ = save;
				break;
			}
			std::vector<CaseSelector> selectors;
			if (is(TokenKind::KwCase)) {
				take();
				selectors.push_back(parse_case_selector());
				while (is(TokenKind::SymComma)) {
					take();
					// only a trailing comma ends the selector list (`default`
					// is itself a valid selector)
					if (is(TokenKind::SymColon) || is(TokenKind::SymBraceLeft))
						break;
					selectors.push_back(parse_case_selector());
				}
			} else {
				take();  // default
				selectors.push_back(CaseSelector(DefaultSelector{}));
			}
			if (is(TokenKind::SymColon))
				take();
			CompoundStatement body = parse_compound_with_attrs();
			clauses.push_back(SwitchClause{std::move(cattrs), std::move(selectors),
			                               std::move(body)});
		}
		if (clauses.empty())
			fail_unexpected("`case` or `default`");
		expect(TokenKind::SymBraceRight, "`}`");
		return SwitchStatement{std::move(attrs), expr, std::move(body_attrs),
		                       std::move(clauses)};
	}

	auto parse_loop_statement(Attributes attrs) -> LoopStatement {
		expect(TokenKind::KwLoop, "`loop`");
		Attributes body_attrs = parse_attributes();
		expect(TokenKind::SymBraceLeft, "`{`");
		std::vector<StatementNode> stmts;
		std::optional<ContinuingStatement> continuing;
		while (!at_end() && !is(TokenKind::SymBraceRight)) {
			std::size_t save = pos_;
			parse_attributes();  // lookahead only
			if (is(TokenKind::KwContinuing)) {
				continuing = parse_continuing_statement();
			} else {
				pos_ = save;
				stmts.push_back(parse_statement_node());
			}
		}
		expect(TokenKind::SymBraceRight, "`}`");
		return LoopStatement{
		    std::move(attrs),
		    CompoundStatement{std::move(body_attrs), std::move(stmts)},
		    std::move(continuing)};
	}

	// ForInit / ForUpdate: declaration (init only), assignment, ++/--, or
	// function call; no trailing semicolon (consumed by the for header).
	auto parse_for_header_statement(bool allow_declaration) -> StatementNode {
		std::size_t start = peek().span.start;
		TokenKind k = peek().kind;
		if (k == TokenKind::KwConst || k == TokenKind::KwLet ||
		    k == TokenKind::KwVar || k == TokenKind::KwOverride) {
			if (!allow_declaration)
				fail_unexpected("statement");
			Declaration decl = parse_declaration({}, Visibility::Package, false);
			return StatementNode(Statement(decl), node_span(start));
		}
		return parse_updating_statement({}, start);
	}

	// Assignment / increment / decrement / function call, without the
	// trailing semicolon (the caller consumes it).
	auto parse_updating_statement(Attributes attrs, std::size_t start)
	    -> StatementNode {
		ExpressionNode lhs = parse_lhs(!attrs.empty());
		TokenKind k = peek().kind;
		if (is_assignment_operator(k)) {
			AssignmentOperator op = to_assignment_operator(k);
			take();
			ExpressionNode rhs = parse_expression_node();
			return StatementNode(Statement(AssignmentStatement{attrs, op, lhs, rhs}),
			                     node_span(start));
		}
		if (k == TokenKind::SymPlusPlus) {
			take();
			return StatementNode(Statement(IncrementStatement{attrs, lhs}),
			                     node_span(start));
		}
		if (k == TokenKind::SymMinusMinus) {
			take();
			return StatementNode(Statement(DecrementStatement{attrs, lhs}),
			                     node_span(start));
		}
		if (auto const *call = std::get_if<FunctionCall>(&lhs.node_ref())) {
			return StatementNode(Statement(FunctionCallStatement{attrs, *call}),
			                     node_span(start));
		}
		fail_unexpected("`=`, `++`, `--` or `;`");
	}

	auto parse_for_statement(Attributes attrs) -> ForStatement {
		expect(TokenKind::KwFor, "`for`");
		expect(TokenKind::SymParenLeft, "`(`");
		std::optional<StatementNode> init;
		if (!is(TokenKind::SymSemicolon))
			init = parse_for_header_statement(true);
		expect(TokenKind::SymSemicolon, "`;`");
		std::optional<ExpressionNode> cond;
		if (!is(TokenKind::SymSemicolon))
			cond = parse_expression_node();
		expect(TokenKind::SymSemicolon, "`;`");
		std::optional<StatementNode> update;
		if (!is(TokenKind::SymParenRight))
			update = parse_for_header_statement(false);
		expect(TokenKind::SymParenRight, "`)`");
		CompoundStatement body = parse_compound_with_attrs();
		return ForStatement{std::move(attrs), std::move(init), std::move(cond),
		                    std::move(update), std::move(body)};
	}

	auto parse_statement_rest(Attributes attrs) -> Statement {
		TokenKind k = peek().kind;
		switch (k) {
			case TokenKind::SymSemicolon:
				if (!attrs.empty())
					fail_unexpected("statement");  // `@attr ;` is invalid
				take();
				return Statement(Void{});
			case TokenKind::KwReturn: {
				take();
				std::optional<ExpressionNode> expr;
				if (!is(TokenKind::SymSemicolon))
					expr = parse_expression_node();
				expect(TokenKind::SymSemicolon, "`;`");
				return Statement(ReturnStatement{attrs, std::move(expr)});
			}
			case TokenKind::KwIf:
				return Statement(parse_if_statement(std::move(attrs)));
			case TokenKind::KwSwitch:
				return Statement(parse_switch_statement(std::move(attrs)));
			case TokenKind::KwLoop:
				return Statement(parse_loop_statement(std::move(attrs)));
			case TokenKind::KwFor:
				return Statement(parse_for_statement(std::move(attrs)));
			case TokenKind::KwWhile: {
				take();
				ExpressionNode cond = parse_expression_node();
				CompoundStatement body = parse_compound_with_attrs();
				return Statement(
				    WhileStatement{std::move(attrs), cond, std::move(body)});
			}
			case TokenKind::KwBreak: {
				take();
				expect(TokenKind::SymSemicolon, "`;`");
				return Statement(BreakStatement{std::move(attrs)});
			}
			case TokenKind::KwContinue: {
				take();
				expect(TokenKind::SymSemicolon, "`;`");
				return Statement(ContinueStatement{std::move(attrs)});
			}
			case TokenKind::KwDiscard: {
				take();
				expect(TokenKind::SymSemicolon, "`;`");
				return Statement(DiscardStatement{std::move(attrs)});
			}
			case TokenKind::KwConstAssert: {
				take();
				ExpressionNode expr = parse_expression_node();
				expect(TokenKind::SymSemicolon, "`;`");
				return Statement(ConstAssert{std::move(attrs), expr});
			}
			case TokenKind::KwConst:
			case TokenKind::KwOverride:
			case TokenKind::KwLet:
			case TokenKind::KwVar: {
				Declaration decl =
				    parse_declaration(std::move(attrs), Visibility::Package, false);
				expect(TokenKind::SymSemicolon, "`;`");
				return Statement(decl);
			}
			case TokenKind::SymBraceLeft:
				return Statement(parse_compound_body(std::move(attrs)));
			case TokenKind::SymUnderscore: {
				// `_ = expression;`
				std::size_t start = peek().span.start;
				take();
				expect(TokenKind::SymEqual, "`=`");
				ExpressionNode rhs = parse_expression_node();
				expect(TokenKind::SymSemicolon, "`;`");
				TypeExpression ty;
				ty.ident = Ident::create("_");
				ExpressionNode lhs(Expression(ty), node_span(start));
				return Statement(AssignmentStatement{
				    std::move(attrs), AssignmentOperator::Equal, lhs, rhs});
			}
			default: {
				std::size_t start = peek().span.start;
				StatementNode node = parse_updating_statement(std::move(attrs), start);
				expect(TokenKind::SymSemicolon, "`;`");
				return node.into_inner();
			}
		}
	}

	// -----------------------
	// Declarations
	// -----------------------

	auto parse_var_template(std::vector<TemplateArg> const &args, Span span)
	    -> std::optional<std::pair<AddressSpace, std::optional<AccessMode>>> {
		if (args.size() == 1) {
			auto id = ident_of(args[0].expression);
			auto as = id.and_then(
			    [](Ident const &i) { return parse_address_space(i.name()); });
			if (!as)
				fail(span, "invalid `var` template arguments, invalid address space");
			return std::pair{*as, std::optional<AccessMode>{}};
		}
		if (args.size() == 2) {
			auto id1 = ident_of(args[0].expression);
			auto as = id1.and_then(
			    [](Ident const &i) { return parse_address_space(i.name()); });
			if (!as)
				fail(span, "invalid `var` template arguments, invalid address space");
			if (*as != AddressSpace::Storage) {
				fail(span,
				     "invalid `var` template arguments, only variables with "
				     "`storage` address space can have an access mode");
			}
			auto id2 = ident_of(args[1].expression);
			auto am = id2.and_then(
			    [](Ident const &i) { return parse_access_mode(i.name()); });
			if (!am)
				fail(span, "invalid `var` template arguments, invalid access mode");
			return std::pair{*as, std::optional<AccessMode>{*am}};
		}
		fail(span, "invalid `var` template arguments, template is empty");
	}

	auto validate_declaration(
	    Declaration::Kind kind,
	    std::optional<std::pair<AddressSpace, std::optional<AccessMode>>> const
	        &var_space,
	    bool has_initializer,
	    bool module_scope,
	    Span span) -> void {
		std::string kind_name = declaration_kind_name(kind, var_space);
		auto invalid = [&](std::string_view msg) {
			fail(span, "invalid " + kind_name + " declaration: " + std::string(msg));
		};
		if ((kind == Declaration::Kind::Const || kind == Declaration::Kind::Let) &&
		    !has_initializer)
			invalid("missing required initializer");
		if (kind == Declaration::Kind::Var && var_space && has_initializer) {
			AddressSpace as = var_space->first;
			if (as == AddressSpace::Workgroup || as == AddressSpace::Uniform ||
			    as == AddressSpace::Storage || as == AddressSpace::Handle ||
			    as == AddressSpace::Immediate)
				invalid("unexpected initializer");
		}
		if (module_scope) {
			if (kind == Declaration::Kind::Let ||
			    (kind == Declaration::Kind::Var && var_space &&
			     var_space->first == AddressSpace::Function))
				invalid("not allowed in module scope");
		} else {
			// `var<function>` is allowed inside functions; every other
			// spelled-out address space is not.
			if (kind == Declaration::Kind::Override ||
			    (kind == Declaration::Kind::Var && var_space &&
			     var_space->first != AddressSpace::Function))
				invalid("not allowed in functions");
		}
	}

	auto parse_declaration(Attributes attrs, Visibility vis, bool module_scope)
	    -> Declaration {
		std::size_t start = peek().span.start;
		Declaration::Kind kind;
		std::optional<std::pair<AddressSpace, std::optional<AccessMode>>> var_space;
		switch (peek().kind) {
			case TokenKind::KwConst:
				kind = Declaration::Kind::Const;
				take();
				break;
			case TokenKind::KwOverride:
				kind = Declaration::Kind::Override;
				take();
				break;
			case TokenKind::KwLet:
				kind = Declaration::Kind::Let;
				take();
				break;
			case TokenKind::KwVar: {
				Token var_tok = take();
				kind = Declaration::Kind::Var;
				if (is(TokenKind::TemplateArgsStart)) {
					auto args = parse_template_list();
					var_space =
					    parse_var_template(args, Span{var_tok.span.start, last_end_});
				}
				break;
			}
			default:
				fail_unexpected("declaration");
		}
		Ident ident = parse_ident();
		std::optional<TypeExpression> ty;
		if (is(TokenKind::SymColon)) {
			take();
			ty = parse_type_specifier();
		}
		std::optional<ExpressionNode> init;
		if (is(TokenKind::SymEqual)) {
			take();
			init = parse_expression_node();
		}
		validate_declaration(kind, var_space, init.has_value(), module_scope,
		                     node_span(start));
		return Declaration{std::move(attrs), vis,   kind,
		                   var_space,        ident, std::move(ty),
		                   std::move(init)};
	}

	// -----------------------
	// Global directives
	// -----------------------

	auto parse_diagnostic_rule_name() -> std::string {
		std::string first = parse_name();
		if (is(TokenKind::SymPeriod)) {
			take();
			std::string last = parse_name();
			return first + "." + last;
		}
		return first;
	}

	auto parse_name_list() -> std::vector<std::string> {
		std::vector<std::string> names;
		names.push_back(parse_name());
		while (is(TokenKind::SymComma)) {
			take();
			if (is(TokenKind::SymSemicolon))
				break;
			names.push_back(parse_name());
		}
		return names;
	}

	auto parse_global_directive(Attributes attrs) -> GlobalDirective {
		if (is(TokenKind::KwDiagnostic)) {
			take();
			expect(TokenKind::SymParenLeft, "`(`");
			std::size_t sev_start = peek().span.start;
			std::string sev_name = parse_name();
			Span sev_span{sev_start, last_end_};
			auto sev = parse_diagnostic_severity(sev_name);
			if (!sev)
				fail(sev_span, "invalid diagnostic severity");
			expect(TokenKind::SymComma, "`,`");
			std::string rule = parse_diagnostic_rule_name();
			if (is(TokenKind::SymComma))
				take();
			expect(TokenKind::SymParenRight, "`)`");
			expect(TokenKind::SymSemicolon, "`;`");
			return GlobalDirective(
			    DiagnosticDirective{std::move(attrs), *sev, std::move(rule)});
		}
		if (is(TokenKind::KwEnable)) {
			take();
			auto exts = parse_name_list();
			expect(TokenKind::SymSemicolon, "`;`");
			return GlobalDirective(EnableDirective{std::move(attrs), exts});
		}
		if (is(TokenKind::KwRequires)) {
			take();
			auto exts = parse_name_list();
			expect(TokenKind::SymSemicolon, "`;`");
			return GlobalDirective(RequiresDirective{std::move(attrs), exts});
		}
		fail_unexpected("`diagnostic`, `enable` or `requires`");
	}

	// -----------------------
	// Imports (WESL)
	// -----------------------

	auto parse_import_item() -> ImportItem {
		ImportItem item;
		item.ident = Ident::create(parse_path_ident());
		if (is(TokenKind::KwAs)) {
			take();
			item.rename = Ident::create(parse_path_ident());
		}
		return item;
	}

	auto parse_import_collection() -> ImportCollection {
		expect(TokenKind::SymBraceLeft, "`{`");
		ImportCollection coll;
		coll.imports.push_back(parse_import());
		while (is(TokenKind::SymComma)) {
			take();
			if (is(TokenKind::SymBraceRight))
				break;
			coll.imports.push_back(parse_import());
		}
		expect(TokenKind::SymBraceRight, "`}`");
		return coll;
	}

	auto parse_import() -> Import {
		std::vector<std::string> path;
		while (is_path_ident_kind(peek().kind) &&
		       peek(1).kind == TokenKind::SymColonColon) {
			path.push_back(take().text);
			take();  // `::`
		}
		if (is(TokenKind::SymBraceLeft)) {
			if (path.empty())
				fail_unexpected("import item");  // a collection needs a path prefix
			return Import{std::move(path), ImportContent(parse_import_collection())};
		}
		return Import{std::move(path), ImportContent(parse_import_item())};
	}

	auto parse_import_content() -> ImportContent {
		if (is(TokenKind::SymBraceLeft))
			return ImportContent(parse_import_collection());
		return ImportContent(parse_import_item());
	}

	auto parse_import_rest(Attributes attrs, Visibility vis) -> ImportStatement {
		expect(TokenKind::KwImport, "`import`");
		std::optional<ModulePath> path;
		if (looks_like_path_origin())
			path = parse_module_path();
		ImportContent content = parse_import_content();
		expect(TokenKind::SymSemicolon, "`;`");
		return ImportStatement{std::move(attrs), vis, std::move(path),
		                       std::move(content)};
	}

	// -----------------------
	// Global declarations
	// -----------------------

	auto parse_struct_member() -> StructMemberNode {
		std::size_t start = peek().span.start;
		Attributes attrs = parse_attributes();
		Ident ident = parse_ident();
		expect(TokenKind::SymColon, "`:`");
		TypeExpression ty = parse_type_specifier();
		return StructMemberNode(StructMember{std::move(attrs), ident, ty},
		                        node_span(start));
	}

	auto parse_function(Attributes attrs, Visibility vis) -> Function {
		expect(TokenKind::KwFn, "`fn`");
		Ident ident = parse_ident();
		expect(TokenKind::SymParenLeft, "`(`");
		std::vector<FormalParameter> params;
		if (!is(TokenKind::SymParenRight)) {
			auto parse_param = [&]() -> FormalParameter {
				Attributes pattrs = parse_attributes();
				Ident pident = parse_ident();
				expect(TokenKind::SymColon, "`:`");
				TypeExpression ty = parse_type_specifier();
				return FormalParameter{std::move(pattrs), pident, ty};
			};
			params.push_back(parse_param());
			while (is(TokenKind::SymComma)) {
				take();
				if (is(TokenKind::SymParenRight))
					break;
				params.push_back(parse_param());
			}
		}
		expect(TokenKind::SymParenRight, "`)`");
		Attributes return_attrs;
		std::optional<TypeExpression> return_type;
		if (is(TokenKind::SymArrow)) {
			take();
			return_attrs = parse_attributes();
			return_type = parse_template_elaborated_ident();
		}
		CompoundStatement body = parse_compound_with_attrs();
		return Function{std::move(attrs),
		                vis,
		                ident,
		                std::move(params),
		                std::move(return_attrs),
		                std::move(return_type),
		                std::move(body)};
	}

	auto parse_global_declaration_node() -> GlobalDeclarationNode {
		std::size_t start = peek().span.start;
		Attributes attrs = parse_attributes();
		GlobalDeclaration decl = parse_global_declaration_rest(attrs);
		return GlobalDeclarationNode(decl, node_span(start));
	}

	auto parse_global_declaration_rest(Attributes attrs) -> GlobalDeclaration {
		TokenKind k = peek().kind;
		if (k == TokenKind::SymSemicolon) {
			if (!attrs.empty())
				fail_unexpected("global declaration");
			take();
			return GlobalDeclaration(Void{});
		}
		if (k == TokenKind::SymBraceLeft) {
			// WESL compound global declaration: {@if ... { ... }}
			take();
			std::vector<GlobalDeclarationNode> body;
			while (!at_end() && !is(TokenKind::SymBraceRight))
				body.push_back(parse_global_declaration_node());
			expect(TokenKind::SymBraceRight, "`}`");
			return GlobalDeclaration(
			    CompoundGlobalDeclaration{std::move(attrs), std::move(body)});
		}
		Visibility vis = parse_visibility();
		switch (peek().kind) {
			case TokenKind::KwConst:
			case TokenKind::KwOverride:
			case TokenKind::KwLet:
			case TokenKind::KwVar: {
				Declaration decl = parse_declaration(std::move(attrs), vis, true);
				expect(TokenKind::SymSemicolon, "`;`");
				return GlobalDeclaration(decl);
			}
			case TokenKind::KwAlias: {
				take();
				Ident ident = parse_ident();
				expect(TokenKind::SymEqual, "`=`");
				TypeExpression ty = parse_type_specifier();
				expect(TokenKind::SymSemicolon, "`;`");
				return GlobalDeclaration(TypeAlias{std::move(attrs), vis, ident, ty});
			}
			case TokenKind::KwStruct: {
				take();
				Ident ident = parse_ident();
				expect(TokenKind::SymBraceLeft, "`{`");
				std::vector<StructMemberNode> members;
				members.push_back(parse_struct_member());
				while (is(TokenKind::SymComma)) {
					take();
					if (is(TokenKind::SymBraceRight))
						break;
					members.push_back(parse_struct_member());
				}
				expect(TokenKind::SymBraceRight, "`}`");
				return GlobalDeclaration(
				    Struct{std::move(attrs), vis, ident, std::move(members)});
			}
			case TokenKind::KwFn:
				return GlobalDeclaration(parse_function(std::move(attrs), vis));
			case TokenKind::KwConstAssert: {
				take();
				ExpressionNode expr = parse_expression_node();
				expect(TokenKind::SymSemicolon, "`;`");
				return GlobalDeclaration(ConstAssert{std::move(attrs), expr});
			}
			default:
				fail_unexpected("global declaration");
		}
	}

	/// Deepest expression/statement nesting accepted before the parse fails.
	/// Shaders nest nowhere near this deep; the limit only exists so that
	/// pathological input (`((((...`, `{ { { ...`, `&&&&...`) fails with a
	/// diagnostic instead of exhausting the stack.
	static constexpr std::size_t kMaxNesting = 1024;

	/// Bump the nesting depth for the lifetime of the guard.
	struct NestingScope {
		std::size_t &depth;
		explicit NestingScope(std::size_t &d) : depth(d) { ++depth; }
		~NestingScope() { --depth; }
		NestingScope(NestingScope const &) = delete;
		NestingScope &operator=(NestingScope const &) = delete;
	};

	/// Check the nesting limit and return the counter for a `NestingScope`.
	/// `fail` unwinds the whole parse, so the counter never needs restoring.
	[[nodiscard]] auto enter_nesting() -> std::size_t & {
		if (depth_ >= kMaxNesting) {
			fail(peek().span, "expression nesting too deep");
		}
		return depth_;
	}

	std::string_view src_;
	mutable TokenSource source_;
	mutable std::vector<Token> toks_;
	std::size_t pos_ = 0;
	std::size_t last_end_ = 0;
	std::size_t depth_ = 0;  // current expression/statement nesting
	Token eof_;
};

inline auto parser_recognize_template_list(std::string_view source) -> bool {
	try {
		TokenSource ts(source, /*first_lt_is_template=*/true);
		Parser trial(std::move(ts), source);
		return trial.try_template_list();
	} catch (LexError const &) {
		return false;
	}
}

}  // namespace detail

// -----------------------
// Public entry points
// -----------------------

/// Parse a WGSL/WESL source string into a [`TranslationUnit`].
/// On failure, returns a [`Diagnostic`] carrying the parse error, the source
/// and the span of the offending token.
[[nodiscard]] inline auto parse_translation_unit(std::string_view source)
    -> std::expected<TranslationUnit, Diagnostic> {
	try {
		detail::Parser parser(source);
		TranslationUnit tu = parser.parse_translation_unit();
		parser.expect_end();
		return tu;
	} catch (detail::ParseFailure const &f) {
		return std::unexpected(f.diag);
	}
}

/// Parse a single statement (used by syntax tests).
[[nodiscard]] inline auto parse_statement(std::string_view source)
    -> std::expected<StatementNode, Diagnostic> {
	try {
		detail::Parser parser(source);
		return parser.parse_statement_entry();
	} catch (detail::ParseFailure const &f) {
		return std::unexpected(f.diag);
	}
}

/// Parse a single expression (used by syntax tests).
[[nodiscard]] inline auto parse_expression(std::string_view source)
    -> std::expected<ExpressionNode, Diagnostic> {
	try {
		detail::Parser parser(source);
		return parser.parse_expression_entry();
	} catch (detail::ParseFailure const &f) {
		return std::unexpected(f.diag);
	}
}

}  // namespace wesl
