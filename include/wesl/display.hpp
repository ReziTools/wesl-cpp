// Pretty-printer (Display port) for the WESL/WGSL syntax tree, plus
// declaration sorting and void-statement removal.
//
// Ported from wgsl-parse/src/syntax_display.rs (Display impls),
// wgsl-parse/src/syntax_impl.rs (remove_voids, sort_declarations) and
// wgsl-types/src/syntax.rs (enum Display impls).
//
// Formatting contract (byte-for-byte with wesl-rs):
// * each import is followed by a blank line
// * the global directives block is followed by a blank line
// * global declarations are joined by a blank line, `Void` declarations are
//   skipped, and the translation unit ends with a trailing newline
// * statements use 4-space indentation, braces on the same line, and
//   `else` clauses on their own line (exactly like the Rust Display impls)

#pragma once

#include "wesl/syntax.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace wesl {

// -----------------------
// Forward declarations of the operator<< overloads
// -----------------------

inline auto operator<<(std::ostream &os, AddressSpace v) -> std::ostream &;
inline auto operator<<(std::ostream &os, AccessMode v) -> std::ostream &;
inline auto operator<<(std::ostream &os, BuiltinValue v) -> std::ostream &;
inline auto operator<<(std::ostream &os, DiagnosticSeverity v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, InterpolationType v) -> std::ostream &;
inline auto operator<<(std::ostream &os, InterpolationSampling v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, UnaryOperator v) -> std::ostream &;
inline auto operator<<(std::ostream &os, BinaryOperator v) -> std::ostream &;
inline auto operator<<(std::ostream &os, AssignmentOperator v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, Visibility v) -> std::ostream &;
inline auto operator<<(std::ostream &os, DeclarationKind v) -> std::ostream &;
inline auto operator<<(std::ostream &os, Ident const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, LiteralExpression const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, ParenthesizedExpression const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, NamedComponentExpression const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, IndexingExpression const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, UnaryExpression const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, BinaryExpression const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, TemplateArg const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, TypeExpression const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, FunctionCall const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, Expression const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, Attribute const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, Import const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, ImportContent const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, ImportStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, DiagnosticDirective const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, EnableDirective const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, RequiresDirective const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, GlobalDirective const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, Void const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, Declaration const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, TypeAlias const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, StructMember const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, Struct const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, FormalParameter const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, Function const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, ConstAssert const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, CompoundGlobalDeclaration const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, GlobalDeclaration const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, CompoundStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, AssignmentStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, IncrementStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, DecrementStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, IfClause const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, ElseIfClause const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, ElseClause const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, IfStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, CaseSelector const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, SwitchClause const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, SwitchStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, BreakIfStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, ContinuingStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, LoopStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, ForStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, WhileStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, BreakStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, ContinueStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, ReturnStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, DiscardStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, FunctionCallStatement const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, Statement const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, TranslationUnit const &v)
    -> std::ostream &;

/// Stream a spanned node by delegating to the node itself (mirrors Rust's
/// `impl<T: Display> Display for Spanned<T>`).
template <typename T>
inline auto operator<<(std::ostream &os, Spanned<T> const &sp)
    -> std::ostream & {
	return os << *sp.node;
}

/// Stringify any streamable syntax node (mirrors Rust's `ToString::to_string`).
/// The non-template overload for `ModulePath` lives in syntax.hpp.
template <typename T>
  requires requires(std::ostream &os, T const &v) { os << v; }
[[nodiscard]] inline auto to_string(T const &v) -> std::string {
	std::ostringstream oss;
	oss << v;
	return oss.str();
}

// -----------------------
// Formatting helpers (mirror the private helpers of syntax_display.rs)
// -----------------------

/// Indent every line of `inner` by 4 spaces (mirrors Rust's `Indent<T>`).
/// Like Rust's `str::lines`, a trailing newline does not produce an empty
/// final line, and `""` indents to `""`.
[[nodiscard]] inline auto indent(std::string const &inner) -> std::string {
	std::string result;
	std::size_t pos = 0;
	bool first = true;
	while (pos < inner.size()) {
		auto const nl = inner.find('\n', pos);
		std::string_view line = std::string_view(inner).substr(pos, nl - pos);
		if (!line.empty() && line.back() == '\r') {
			line.remove_suffix(1);
		}
		if (!first) {
			result += '\n';
		}
		result += "    ";
		result += line;
		first = false;
		if (nl == std::string::npos) {
			break;
		}
		pos = nl + 1;
	}
	return result;
}

/// Write a range of streamable items separated by `sep`.
template <typename T>
inline void write_joined(std::ostream &os,
                         std::vector<T> const &items,
                         std::string_view sep) {
	bool first = true;
	for (auto const &item : items) {
		if (!first) {
			os << sep;
		}
		os << item;
		first = false;
	}
}

/// `fmt_attrs` in syntax_display.rs: attributes separated by spaces, followed
/// by nothing (no attributes), a space (`inline`) or a newline.
inline void fmt_attrs(std::ostream &os,
                      Attributes const &attrs,
                      bool is_inline) {
	write_joined(os, attrs, " ");
	if (!attrs.empty()) {
		os << (is_inline ? " " : "\n");
	}
}

/// `fmt_visibility` in syntax_display.rs: only `public` and `private` are
/// spelled out; the default `package` visibility prints nothing.
inline void fmt_visibility(std::ostream &os, Visibility vis) {
	switch (vis) {
		case Visibility::Public:
			os << "public ";
			break;
		case Visibility::Private:
			os << "private ";
			break;
		case Visibility::Package:
			break;
	}
}

/// Render a float like Rust's `{}` (Display): shortest round-trip digits in
/// plain decimal notation (Rust never uses scientific notation here).
/// With `debug`, render like Rust's `{:?}`, which appends `.0` to integral
/// values.
template <typename F>
[[nodiscard]] inline auto float_render(F value, bool debug) -> std::string {
	if (std::isnan(value)) {
		return "NaN";
	}
	if (std::isinf(value)) {
		return value < 0 ? "-inf" : "inf";
	}
	constexpr std::size_t buf_size = 64;
	std::array<char, buf_size> buf{};
	auto const res = std::to_chars(buf.data(), buf.data() + buf.size(), value);
	std::string_view s(buf.data(),
	                   static_cast<std::size_t>(res.ptr - buf.data()));
	bool neg = false;
	if (!s.empty() && s.front() == '-') {
		neg = true;
		s.remove_prefix(1);
	}
	// split the shortest representation into digits and a decimal exponent:
	// value = <digits as integer> * 10^e
	std::size_t const epos = s.find_first_of("eE");
	std::string_view const mant = s.substr(0, epos);
	int exp10 = 0;
	if (epos != std::string_view::npos) {
		std::string_view const exp_sv = s.substr(epos + 1);
		// `std::from_chars` rejects a leading `+`, which `std::to_chars` emits
		// for positive exponents (`1e+30`); skip it so the exponent is not
		// silently dropped.
		std::string_view const magnitude =
		    !exp_sv.empty() && exp_sv.front() == '+' ? exp_sv.substr(1) : exp_sv;
		std::from_chars(magnitude.data(), magnitude.data() + magnitude.size(),
		                exp10);
	}
	std::string digits;
	std::size_t const point = mant.find('.');
	int const frac_digits = point == std::string_view::npos
	                            ? 0
	                            : static_cast<int>(mant.size() - point - 1);
	for (char const c : mant) {
		if (c != '.') {
			digits.push_back(c);
		}
	}
	int const e = exp10 - frac_digits;
	std::string out;
	if (neg) {
		out += '-';
	}
	if (e >= 0) {
		out += digits;
		out.append(static_cast<std::size_t>(e), '0');
		if (debug) {
			out += ".0";
		}
	} else if (static_cast<std::size_t>(-e) < digits.size()) {
		std::size_t const point_pos = digits.size() + static_cast<std::size_t>(e);
		out += digits.substr(0, point_pos);
		out += '.';
		out += digits.substr(point_pos);
	} else {
		out += "0.";
		out.append(static_cast<std::size_t>(-e) - digits.size(), '0');
		out += digits;
	}
	return out;
}

template <typename F>
[[nodiscard]] inline auto float_display(F value) -> std::string {
	return float_render(value, false);
}

template <typename F>
[[nodiscard]] inline auto float_debug(F value) -> std::string {
	return float_render(value, true);
}

/// The statements of a compound block, with `Void` statements filtered out,
/// joined by newlines and indented (used by CompoundStatement, LoopStatement
/// and ContinuingStatement displays).
[[nodiscard]] inline auto indented_statements(
    std::vector<StatementNode> const &stmts) -> std::string {
	std::ostringstream joined;
	bool first = true;
	for (auto const &st : stmts) {
		if (std::holds_alternative<Void>(*st.node)) {
			continue;
		}
		if (!first) {
			joined << '\n';
		}
		joined << st;
		first = false;
	}
	return indent(joined.str());
}

// -----------------------
// Enumerations (wgsl-types/src/syntax.rs Display impls)
// -----------------------

inline auto operator<<(std::ostream &os, AddressSpace v) -> std::ostream & {
	switch (v) {
		case AddressSpace::Function:
			return os << "function";
		case AddressSpace::Private:
			return os << "private";
		case AddressSpace::Workgroup:
			return os << "workgroup";
		case AddressSpace::Uniform:
			return os << "uniform";
		case AddressSpace::Storage:
			return os << "storage";
		case AddressSpace::Handle:
			return os << "handle";
		case AddressSpace::Immediate:
			return os << "immediate";
	}
	return os;
}

inline auto operator<<(std::ostream &os, AccessMode v) -> std::ostream & {
	switch (v) {
		case AccessMode::Read:
			return os << "read";
		case AccessMode::Write:
			return os << "write";
		case AccessMode::ReadWrite:
			return os << "read_write";
	}
	return os;
}

inline auto operator<<(std::ostream &os, BuiltinValue v) -> std::ostream & {
	switch (v) {
		case BuiltinValue::VertexIndex:
			return os << "vertex_index";
		case BuiltinValue::InstanceIndex:
			return os << "instance_index";
		case BuiltinValue::ClipDistances:
			return os << "clip_distances";
		case BuiltinValue::Position:
			return os << "position";
		case BuiltinValue::FrontFacing:
			return os << "front_facing";
		case BuiltinValue::FragDepth:
			return os << "frag_depth";
		case BuiltinValue::PrimitiveIndex:
			return os << "primitive_index";
		case BuiltinValue::SampleIndex:
			return os << "sample_index";
		case BuiltinValue::SampleMask:
			return os << "sample_mask";
		case BuiltinValue::LocalInvocationId:
			return os << "local_invocation_id";
		case BuiltinValue::LocalInvocationIndex:
			return os << "local_invocation_index";
		case BuiltinValue::GlobalInvocationId:
			return os << "global_invocation_id";
		case BuiltinValue::GlobalInvocationIndex:
			return os << "global_invocation_index";
		case BuiltinValue::WorkgroupId:
			return os << "workgroup_id";
		case BuiltinValue::WorkgroupIndex:
			return os << "workgroup_index";
		case BuiltinValue::NumWorkgroups:
			return os << "num_workgroups";
		case BuiltinValue::SubgroupInvocationId:
			return os << "subgroup_invocation_id";
		case BuiltinValue::SubgroupSize:
			return os << "subgroup_size";
		case BuiltinValue::SubgroupId:
			return os << "subgroup_id";
		case BuiltinValue::NumSubgroups:
			return os << "num_subgroups";
	}
	return os;
}

inline auto operator<<(std::ostream &os, DiagnosticSeverity v)
    -> std::ostream & {
	switch (v) {
		case DiagnosticSeverity::Error:
			return os << "error";
		case DiagnosticSeverity::Warning:
			return os << "warning";
		case DiagnosticSeverity::Info:
			return os << "info";
		case DiagnosticSeverity::Off:
			return os << "off";
	}
	return os;
}

inline auto operator<<(std::ostream &os, InterpolationType v)
    -> std::ostream & {
	switch (v) {
		case InterpolationType::Perspective:
			return os << "perspective";
		case InterpolationType::Linear:
			return os << "linear";
		case InterpolationType::Flat:
			return os << "flat";
	}
	return os;
}

inline auto operator<<(std::ostream &os, InterpolationSampling v)
    -> std::ostream & {
	switch (v) {
		case InterpolationSampling::Center:
			return os << "center";
		case InterpolationSampling::Centroid:
			return os << "centroid";
		case InterpolationSampling::Sample:
			return os << "sample";
		case InterpolationSampling::First:
			return os << "first";
		case InterpolationSampling::Either:
			return os << "either";
	}
	return os;
}

inline auto operator<<(std::ostream &os, UnaryOperator v) -> std::ostream & {
	switch (v) {
		case UnaryOperator::LogicalNegation:
			return os << '!';
		case UnaryOperator::Negation:
			return os << '-';
		case UnaryOperator::BitwiseComplement:
			return os << '~';
		case UnaryOperator::AddressOf:
			return os << '&';
		case UnaryOperator::Indirection:
			return os << '*';
	}
	return os;
}

inline auto operator<<(std::ostream &os, BinaryOperator v) -> std::ostream & {
	switch (v) {
		case BinaryOperator::ShortCircuitOr:
			return os << "||";
		case BinaryOperator::ShortCircuitAnd:
			return os << "&&";
		case BinaryOperator::Addition:
			return os << '+';
		case BinaryOperator::Subtraction:
			return os << '-';
		case BinaryOperator::Multiplication:
			return os << '*';
		case BinaryOperator::Division:
			return os << '/';
		case BinaryOperator::Remainder:
			return os << '%';
		case BinaryOperator::Equality:
			return os << "==";
		case BinaryOperator::Inequality:
			return os << "!=";
		case BinaryOperator::LessThan:
			return os << '<';
		case BinaryOperator::LessThanEqual:
			return os << "<=";
		case BinaryOperator::GreaterThan:
			return os << '>';
		case BinaryOperator::GreaterThanEqual:
			return os << ">=";
		case BinaryOperator::BitwiseOr:
			return os << '|';
		case BinaryOperator::BitwiseAnd:
			return os << '&';
		case BinaryOperator::BitwiseXor:
			return os << '^';
		case BinaryOperator::ShiftLeft:
			return os << "<<";
		case BinaryOperator::ShiftRight:
			return os << ">>";
	}
	return os;
}

inline auto operator<<(std::ostream &os, AssignmentOperator v)
    -> std::ostream & {
	switch (v) {
		case AssignmentOperator::Equal:
			return os << '=';
		case AssignmentOperator::PlusEqual:
			return os << "+=";
		case AssignmentOperator::MinusEqual:
			return os << "-=";
		case AssignmentOperator::TimesEqual:
			return os << "*=";
		case AssignmentOperator::DivisionEqual:
			return os << "/=";
		case AssignmentOperator::ModuloEqual:
			return os << "%=";
		case AssignmentOperator::AndEqual:
			return os << "&=";
		case AssignmentOperator::OrEqual:
			return os << "|=";
		case AssignmentOperator::XorEqual:
			return os << "^=";
		case AssignmentOperator::ShiftRightAssign:
			return os << ">>=";
		case AssignmentOperator::ShiftLeftAssign:
			return os << "<<=";
	}
	return os;
}

// -----------------------
// Ident, Visibility
// -----------------------

inline auto operator<<(std::ostream &os, Ident const &v) -> std::ostream & {
	return os << v.name();
}

inline auto operator<<(std::ostream &os, Visibility v) -> std::ostream & {
	switch (v) {
		case Visibility::Private:
			return os << "private";
		case Visibility::Package:
			return os << "package";
		case Visibility::Public:
			return os << "public";
	}
	return os;
}

// -----------------------
// Expressions
// -----------------------

inline auto operator<<(std::ostream &os, LiteralExpression const &v)
    -> std::ostream & {
	std::visit(
	    [&](auto const &lit) -> void {
		    using T = std::decay_t<decltype(lit)>;
		    if constexpr (std::is_same_v<T, bool>) {
			    os << (lit ? "true" : "false");
		    } else if constexpr (std::is_same_v<T, std::int64_t>) {
			    os << lit;  // AbstractInt
		    } else if constexpr (std::is_same_v<T, double>) {
			    os << float_debug(lit);  // AbstractFloat: Rust {:?}, keeps `.0`
		    } else if constexpr (std::is_same_v<T, std::int32_t>) {
			    os << lit << 'i';
		    } else if constexpr (std::is_same_v<T, std::uint32_t>) {
			    os << lit << 'u';
		    } else if constexpr (std::is_same_v<T, float>) {
			    os << float_display(lit) << 'f';
		    } else {  // F16Lit
			    os << float_display(lit.value) << 'h';
		    }
	    },
	    v);
	return os;
}

inline auto operator<<(std::ostream &os, ParenthesizedExpression const &v)
    -> std::ostream & {
	return os << '(' << v.expression << ')';
}

inline auto operator<<(std::ostream &os, NamedComponentExpression const &v)
    -> std::ostream & {
	return os << v.base << '.' << v.component;
}

inline auto operator<<(std::ostream &os, IndexingExpression const &v)
    -> std::ostream & {
	return os << v.base << '[' << v.index << ']';
}

inline auto operator<<(std::ostream &os, UnaryExpression const &v)
    -> std::ostream & {
	return os << v.operator_ << v.operand;
}

inline auto operator<<(std::ostream &os, BinaryExpression const &v)
    -> std::ostream & {
	return os << v.left << ' ' << v.operator_ << ' ' << v.right;
}

inline auto operator<<(std::ostream &os, TemplateArg const &v)
    -> std::ostream & {
	return os << v.expression;
}

inline auto operator<<(std::ostream &os, TypeExpression const &v)
    -> std::ostream & {
	if (v.path) {
		os << *v.path << "::";
	}
	os << v.ident;
	if (v.template_args) {
		os << '<';
		write_joined(os, *v.template_args, ", ");
		os << '>';
	}
	return os;
}

inline auto operator<<(std::ostream &os, FunctionCall const &v)
    -> std::ostream & {
	os << v.ty << '(';
	write_joined(os, v.arguments, ", ");
	return os << ')';
}

inline auto operator<<(std::ostream &os, Expression const &v)
    -> std::ostream & {
	std::visit([&](auto const &e) -> void { os << e; }, v);
	return os;
}

// -----------------------
// Attributes
// -----------------------

inline auto operator<<(std::ostream &os, Attribute const &v) -> std::ostream & {
	std::visit(
	    [&](auto const &a) -> void {
		    using T = std::decay_t<decltype(a)>;
		    if constexpr (std::is_same_v<T, AlignAttr>) {
			    os << "@align(" << a.value << ')';
		    } else if constexpr (std::is_same_v<T, BindingAttr>) {
			    os << "@binding(" << a.value << ')';
		    } else if constexpr (std::is_same_v<T, BlendSrcAttr>) {
			    os << "@blend_src(" << a.value << ')';
		    } else if constexpr (std::is_same_v<T, BuiltinValue>) {
			    os << "@builtin(" << a << ')';
		    } else if constexpr (std::is_same_v<T, ConstAttr>) {
			    os << "@const";
		    } else if constexpr (std::is_same_v<T, DiagnosticAttribute>) {
			    os << "@diagnostic(" << a.severity << ", " << a.rule << ')';
		    } else if constexpr (std::is_same_v<T, GroupAttr>) {
			    os << "@group(" << a.value << ')';
		    } else if constexpr (std::is_same_v<T, IdAttr>) {
			    os << "@id(" << a.value << ')';
		    } else if constexpr (std::is_same_v<T, InterpolateAttribute>) {
			    os << "@interpolate(" << a.ty;
			    if (a.sampling) {
				    os << ", " << *a.sampling;
			    }
			    os << ')';
		    } else if constexpr (std::is_same_v<T, InvariantAttr>) {
			    os << "@invariant";
		    } else if constexpr (std::is_same_v<T, LocationAttr>) {
			    os << "@location(" << a.value << ')';
		    } else if constexpr (std::is_same_v<T, MustUseAttr>) {
			    os << "@must_use";
		    } else if constexpr (std::is_same_v<T, SizeAttr>) {
			    os << "@size(" << a.value << ')';
		    } else if constexpr (std::is_same_v<T, WorkgroupSizeAttribute>) {
			    os << "@workgroup_size(" << a.x;
			    if (a.y) {
				    os << ", " << *a.y;
			    }
			    if (a.z) {
				    os << ", " << *a.z;
			    }
			    os << ')';
		    } else if constexpr (std::is_same_v<T, VertexAttr>) {
			    os << "@vertex";
		    } else if constexpr (std::is_same_v<T, FragmentAttr>) {
			    os << "@fragment";
		    } else if constexpr (std::is_same_v<T, ComputeAttr>) {
			    os << "@compute";
		    } else if constexpr (std::is_same_v<T, IfAttr>) {
			    os << "@if(" << a.condition << ')';
		    } else if constexpr (std::is_same_v<T, ElifAttr>) {
			    os << "@elif(" << a.condition << ')';
		    } else if constexpr (std::is_same_v<T, ElseAttr>) {
			    os << "@else";
		    } else {  // CustomAttribute
			    os << '@' << a.name;
			    if (a.arguments) {
				    os << '(';
				    write_joined(os, *a.arguments, ", ");
				    os << ')';
			    }
		    }
	    },
	    v);
	return os;
}

// -----------------------
// Imports
// -----------------------

inline auto operator<<(std::ostream &os, ImportContent const &v)
    -> std::ostream & {
	std::visit(
	    [&](auto const &c) -> void {
		    using T = std::decay_t<decltype(c)>;
		    if constexpr (std::is_same_v<T, ImportItem>) {
			    os << c.ident;
			    if (c.rename) {
				    os << " as " << *c.rename;
			    }
		    } else {  // ImportCollection
			    os << "{ ";
			    write_joined(os, c.imports, ", ");
			    os << " }";
		    }
	    },
	    v);
	return os;
}

inline auto operator<<(std::ostream &os, Import const &v) -> std::ostream & {
	if (!v.path.empty()) {
		write_joined(os, v.path, "::");
		os << "::";
	}
	return os << v.content;
}

inline auto operator<<(std::ostream &os, ImportStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	fmt_visibility(os, v.visibility);
	if (v.path) {
		os << "import " << *v.path << "::" << v.content << ';';
	} else {
		os << "import " << v.content << ';';
	}
	return os;
}

// -----------------------
// Global directives
// -----------------------

inline auto operator<<(std::ostream &os, DiagnosticDirective const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << "diagnostic (" << v.severity << ", " << v.rule_name << ");";
}

inline auto operator<<(std::ostream &os, EnableDirective const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << "enable ";
	write_joined(os, v.extensions, ", ");
	return os << ';';
}

inline auto operator<<(std::ostream &os, RequiresDirective const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << "requires ";
	write_joined(os, v.extensions, ", ");
	return os << ';';
}

inline auto operator<<(std::ostream &os, GlobalDirective const &v)
    -> std::ostream & {
	std::visit([&](auto const &d) -> void { os << d; }, v);
	return os;
}

// -----------------------
// Global declarations
// -----------------------

inline auto operator<<(std::ostream &os, Void const & /*v*/) -> std::ostream & {
	return os << ';';
}

inline auto operator<<(std::ostream &os, DeclarationKind v) -> std::ostream & {
	switch (v) {
		case DeclarationKind::Const:
			return os << "const";
		case DeclarationKind::Override:
			return os << "override";
		case DeclarationKind::Let:
			return os << "let";
		case DeclarationKind::Var:
			return os << "var";
	}
	return os;
}

inline auto operator<<(std::ostream &os, Declaration const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	fmt_visibility(os, v.visibility);
	if (v.kind == DeclarationKind::Var) {
		// Rust's DeclarationKind::Var carries the address space: `var`,
		// `var<space>` or `var<space, mode>`.
		os << "var";
		if (v.var_space) {
			os << '<' << v.var_space->first;
			if (v.var_space->second) {
				os << ", " << *v.var_space->second;
			}
			os << '>';
		}
	} else {
		os << v.kind;
	}
	os << ' ' << v.ident;
	if (v.ty) {
		os << ": " << *v.ty;
	}
	if (v.initializer) {
		os << " = " << *v.initializer;
	}
	return os << ';';
}

inline auto operator<<(std::ostream &os, TypeAlias const &v) -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	fmt_visibility(os, v.visibility);
	return os << "alias " << v.ident << " = " << v.ty << ';';
}

inline auto operator<<(std::ostream &os, StructMember const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << v.ident << ": " << v.ty;
}

inline auto operator<<(std::ostream &os, Struct const &v) -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	fmt_visibility(os, v.visibility);
	std::ostringstream members;
	write_joined(members, v.members, ",\n");
	os << "struct " << v.ident << " {\n" << indent(members.str()) << "\n}";
	return os;
}

inline auto operator<<(std::ostream &os, FormalParameter const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, true);
	return os << v.ident << ": " << v.ty;
}

inline auto operator<<(std::ostream &os, Function const &v) -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	fmt_visibility(os, v.visibility);
	os << "fn " << v.ident << '(';
	write_joined(os, v.parameters, ", ");
	os << ") ";
	if (v.return_type) {
		os << "-> ";
		fmt_attrs(os, v.return_attributes, true);
		os << *v.return_type << ' ';
	}
	return os << v.body;
}

inline auto operator<<(std::ostream &os, ConstAssert const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << "const_assert " << v.expression << ';';
}

inline auto operator<<(std::ostream &os, CompoundGlobalDeclaration const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	std::ostringstream body;
	write_joined(body, v.body, "\n");
	os << "{\n" << indent(body.str()) << "\n}";
	return os;
}

inline auto operator<<(std::ostream &os, GlobalDeclaration const &v)
    -> std::ostream & {
	std::visit([&](auto const &d) -> void { os << d; }, v);
	return os;
}

// -----------------------
// Statements
// -----------------------

inline auto operator<<(std::ostream &os, CompoundStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << "{\n" << indented_statements(v.statements) << "\n}";
	return os;
}

inline auto operator<<(std::ostream &os, AssignmentStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << v.lhs << ' ' << v.operator_ << ' ' << v.rhs << ';';
}

inline auto operator<<(std::ostream &os, IncrementStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << v.expression << "++;";
}

inline auto operator<<(std::ostream &os, DecrementStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << v.expression << "--;";
}

inline auto operator<<(std::ostream &os, IfClause const &v) -> std::ostream & {
	return os << "if " << v.expression << ' ' << v.body;
}

inline auto operator<<(std::ostream &os, ElseIfClause const &v)
    -> std::ostream & {
	return os << "else if " << v.expression << ' ' << v.body;
}

inline auto operator<<(std::ostream &os, ElseClause const &v)
    -> std::ostream & {
	return os << "else " << v.body;
}

inline auto operator<<(std::ostream &os, IfStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << v.if_clause;
	for (auto const &clause : v.else_if_clauses) {
		os << '\n' << clause;
	}
	if (v.else_clause) {
		os << '\n' << *v.else_clause;
	}
	return os;
}

inline auto operator<<(std::ostream &os, CaseSelector const &v)
    -> std::ostream & {
	std::visit(
	    [&](auto const &c) -> void {
		    using T = std::decay_t<decltype(c)>;
		    if constexpr (std::is_same_v<T, DefaultSelector>) {
			    os << "default";
		    } else {
			    os << c;
		    }
	    },
	    v);
	return os;
}

inline auto operator<<(std::ostream &os, SwitchClause const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << "case ";
	write_joined(os, v.case_selectors, ", ");
	return os << ' ' << v.body;
}

inline auto operator<<(std::ostream &os, SwitchStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << "switch " << v.expression << ' ';
	fmt_attrs(os, v.body_attributes, false);
	std::ostringstream clauses;
	write_joined(clauses, v.clauses, "\n");
	os << "{\n" << indent(clauses.str()) << "\n}";
	return os;
}

inline auto operator<<(std::ostream &os, BreakIfStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << "break if " << v.expression << ';';
}

inline auto operator<<(std::ostream &os, ContinuingStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << "continuing ";
	fmt_attrs(os, v.body.attributes, false);
	os << "{\n" << indented_statements(v.body.statements) << "\n";
	if (v.break_if) {
		os << indent(to_string(*v.break_if)) << "\n";
	}
	return os << '}';
}

inline auto operator<<(std::ostream &os, LoopStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << "loop ";
	fmt_attrs(os, v.body.attributes, false);
	os << "{\n" << indented_statements(v.body.statements) << "\n";
	if (v.continuing) {
		os << indent(to_string(*v.continuing)) << "\n";
	}
	return os << '}';
}

inline auto operator<<(std::ostream &os, ForStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	auto const strip_semicolon =
	    [](std::optional<StatementNode> const &st) -> std::string {
		std::string s = st ? to_string(*st) : std::string{};
		if (!s.empty() && s.back() == ';') {
			s.pop_back();
		}
		return s;
	};
	auto const init = strip_semicolon(v.initializer);
	auto const updt = strip_semicolon(v.update);
	os << "for (" << init << "; ";
	if (v.condition) {
		os << *v.condition;
	}
	os << "; " << updt << ") " << v.body;
	return os;
}

inline auto operator<<(std::ostream &os, WhileStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << "while " << v.condition << ' ' << v.body;
}

inline auto operator<<(std::ostream &os, BreakStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << "break;";
}

inline auto operator<<(std::ostream &os, ContinueStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << "continue;";
}

inline auto operator<<(std::ostream &os, ReturnStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	os << "return";
	if (v.expression) {
		os << ' ' << *v.expression;
	}
	return os << ';';
}

inline auto operator<<(std::ostream &os, DiscardStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << "discard;";
}

inline auto operator<<(std::ostream &os, FunctionCallStatement const &v)
    -> std::ostream & {
	fmt_attrs(os, v.attributes, false);
	return os << v.call << ';';
}

inline auto operator<<(std::ostream &os, Statement const &v) -> std::ostream & {
	std::visit([&](auto const &s) -> void { os << s; }, v);
	return os;
}

// -----------------------
// Translation unit
// -----------------------

inline auto operator<<(std::ostream &os, TranslationUnit const &v)
    -> std::ostream & {
	if (!v.imports.empty()) {
		for (auto const &import : v.imports) {
			os << import << "\n\n";
		}
	}
	if (!v.global_directives.empty()) {
		write_joined(os, v.global_directives, "\n");
		os << "\n\n";
	}
	bool first = true;
	for (auto const &decl : v.global_declarations) {
		if (std::holds_alternative<Void>(*decl.node)) {
			continue;
		}
		if (!first) {
			os << "\n\n";
		}
		os << decl;
		first = false;
	}
	return os << '\n';
}

// -----------------------
// remove_voids (syntax_impl.rs)
// -----------------------

inline void remove_voids(CompoundStatement &stmt);
inline void remove_voids(Statement &stmt);
inline void remove_voids(GlobalDeclaration &decl);

/// Remove all `Void` global declarations and `Void` statements (recursively).
/// Mirrors `TranslationUnit::remove_voids` in syntax_impl.rs.
inline void remove_voids(TranslationUnit &tu) {
	std::vector<GlobalDeclarationNode> kept;
	kept.reserve(tu.global_declarations.size());
	for (auto &decl : tu.global_declarations) {
		if (std::holds_alternative<Void>(*decl.node)) {
			continue;
		}
		remove_voids(*decl.node);
		kept.push_back(std::move(decl));
	}
	tu.global_declarations = std::move(kept);
}

/// Mirrors `GlobalDeclaration::remove_voids` (only function bodies recurse).
inline void remove_voids(GlobalDeclaration &decl) {
	if (auto *fn = std::get_if<Function>(&decl)) {
		remove_voids(fn->body);
	}
}

/// Mirrors `CompoundStatement::remove_voids`.
inline void remove_voids(CompoundStatement &stmt) {
	std::vector<StatementNode> kept;
	kept.reserve(stmt.statements.size());
	for (auto &st : stmt.statements) {
		if (std::holds_alternative<Void>(*st.node)) {
			continue;
		}
		remove_voids(*st.node);
		kept.push_back(std::move(st));
	}
	stmt.statements = std::move(kept);
}

/// Mirrors `Statement::remove_voids`.
inline void remove_voids(Statement &stmt) {
	if (auto *c = std::get_if<CompoundStatement>(&stmt)) {
		remove_voids(*c);
	} else if (auto *i = std::get_if<IfStatement>(&stmt)) {
		remove_voids(i->if_clause.body);
		for (auto &clause : i->else_if_clauses) {
			remove_voids(clause.body);
		}
		if (i->else_clause) {
			remove_voids(i->else_clause->body);
		}
	} else if (auto *s = std::get_if<SwitchStatement>(&stmt)) {
		for (auto &clause : s->clauses) {
			remove_voids(clause.body);
		}
	} else if (auto *l = std::get_if<LoopStatement>(&stmt)) {
		remove_voids(l->body);
	} else if (auto *f = std::get_if<ForStatement>(&stmt)) {
		remove_voids(f->body);
	} else if (auto *w = std::get_if<WhileStatement>(&stmt)) {
		remove_voids(w->body);
	}
}

// -----------------------
// sort_declarations (syntax_impl.rs)
// -----------------------

namespace detail {

/// Sort rank of a global declaration kind: Compound first, then Void,
/// Declaration, Struct, TypeAlias, ConstAssert, Function.
[[nodiscard]] inline auto global_decl_rank(GlobalDeclaration const &d) -> int {
	if (std::holds_alternative<CompoundGlobalDeclaration>(d)) {
		return 6;
	}
	if (std::holds_alternative<Void>(d)) {
		return 0;
	}
	if (std::holds_alternative<Declaration>(d)) {
		return 1;
	}
	if (std::holds_alternative<Struct>(d)) {
		return 2;
	}
	if (std::holds_alternative<TypeAlias>(d)) {
		return 3;
	}
	if (std::holds_alternative<ConstAssert>(d)) {
		return 4;
	}
	return 5;  // Function
}

/// Declaration kinds sort const < override < let < var.
[[nodiscard]] inline auto declaration_kind_rank(DeclarationKind kind) -> int {
	switch (kind) {
		case DeclarationKind::Const:
			return 0;
		case DeclarationKind::Override:
			return 1;
		case DeclarationKind::Let:
			return 2;
		case DeclarationKind::Var:
			return 3;
	}
	return 0;
}

/// The `sort_unstable_by` comparator of `TranslationUnit::sort_declarations`.
[[nodiscard]] inline auto sort_declarations_less(GlobalDeclaration const &a,
                                                 GlobalDeclaration const &b)
    -> bool {
	bool const a_compound = std::holds_alternative<CompoundGlobalDeclaration>(a);
	bool const b_compound = std::holds_alternative<CompoundGlobalDeclaration>(b);
	if (a_compound || b_compound) {
		return a_compound && !b_compound;
	}
	int const ra = global_decl_rank(a);
	int const rb = global_decl_rank(b);
	if (ra != rb) {
		return ra < rb;
	}
	switch (ra) {
		case 1: {
			auto const &d1 = std::get<Declaration>(a);
			auto const &d2 = std::get<Declaration>(b);
			int const k1 = declaration_kind_rank(d1.kind);
			int const k2 = declaration_kind_rank(d2.kind);
			if (k1 != k2) {
				return k1 < k2;
			}
			return d1.ident.name() < d2.ident.name();
		}
		case 2:
			return std::get<Struct>(a).ident.name() <
			       std::get<Struct>(b).ident.name();
		case 3:
			return std::get<TypeAlias>(a).ident.name() <
			       std::get<TypeAlias>(b).ident.name();
		case 4:
			// const_asserts have no identifiers: compare their stringification
			return to_string(std::get<ConstAssert>(a)) <
			       to_string(std::get<ConstAssert>(b));
		case 5:
			return std::get<Function>(a).ident.name() <
			       std::get<Function>(b).ident.name();
		default:
			return false;
	}
}

}  // namespace detail

/// Sort the global declarations of a translation unit the way
/// `TranslationUnit::sort_declarations` does in wesl-rs: compound
/// declarations first, then voids, then declarations (const < override <
/// let < var, then by name), structs, type aliases, const_asserts (by
/// stringification) and functions, the latter four groups by name.
inline void sort_declarations(TranslationUnit &tu) {
	std::sort(tu.global_declarations.begin(), tu.global_declarations.end(),
	          [](GlobalDeclarationNode const &a,
	             GlobalDeclarationNode const &b) -> bool {
		          return detail::sort_declarations_less(*a.node, *b.node);
	          });
}

}  // namespace wesl
