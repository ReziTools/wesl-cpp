// A syntax tree (AST data model) for WGSL and WESL files. The root of the
// tree is `TranslationUnit`.
//
// The syntax tree closely mirrors WGSL spec syntax while allowing WESL
// language extensions (imports, visibility, conditional compilation
// attributes, compound global declarations).
//
// Ported from wgsl-parse/src/syntax.rs, syntax_impl.rs, span.rs and
// wgsl-types/src/syntax.rs.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace wesl {

// -----------------------
// Spans
// -----------------------

/// A byte range into the source text. `start` is inclusive, `end` exclusive.
/// Mirrors wgsl-parse `Span` (span.rs).
struct Span {
	std::size_t start = 0;
	std::size_t end = 0;

	constexpr Span() = default;
	constexpr Span(std::size_t start_, std::size_t end_)
	    : start(start_), end(end_) { }

	/// The span as a half-open [start, end) pair.
	[[nodiscard]] constexpr auto range() const
	    -> std::pair<std::size_t, std::size_t> {
		return {start, end};
	}

	/// A span starting at this span's start and ending at `other`'s end.
	[[nodiscard]] constexpr auto extend(Span other) const -> Span {
		return Span{start, other.end};
	}

	friend constexpr bool operator==(Span const &, Span const &) = default;
};

/// A syntax node paired with its source `Span`. The node is stored behind a
/// shared pointer (mirroring Rust's `Box<T>`) so that recursive node types
/// (`ExpressionNode` inside `Expression`, etc.) are possible.
/// Equality ignores the span. Mirrors wgsl-parse `Spanned<T>` (span.rs).
template <typename T>
struct Spanned {
	Span span{};
	std::shared_ptr<T> node;

	Spanned() = default;
	Spanned(T n, Span s) : span(s), node(std::make_shared<T>(std::move(n))) { }

	[[nodiscard]] auto span_of() const -> Span { return span; }
	[[nodiscard]] auto node_ref() const -> T const & { return *node; }
	[[nodiscard]] auto node_mut() -> T & { return *node; }
	[[nodiscard]] auto into_inner() -> T { return std::move(*node); }

	// we ignore the spans for equality comparison
	friend bool operator==(Spanned const &a, Spanned const &b) {
		return a.node && b.node && *a.node == *b.node;
	}
};

// -----------------------
// Ident
// -----------------------

/// Identifiers correspond to WGSL `ident` syntax nodes, except that they have
/// several convenience features:
/// * Can be shared by copying (they are shared pointers)
/// * Can be renamed (with interior mutability), affecting all shared copies
/// * References to the same Ident can be counted (`use_count`)
/// * Equality and hash compare the reference, NOT the internal string value
///
/// Mirrors wgsl-parse `Ident` (syntax.rs), i.e. Rust's
/// `Ident(Arc<RwLock<String>>)`.
struct Ident {
	std::shared_ptr<std::string> ptr;

	Ident() = default;
	explicit Ident(std::string name)
	    : ptr(std::make_shared<std::string>(std::move(name))) { }

	/// Create a new Ident.
	static auto create(std::string name) -> Ident {
		return Ident(std::move(name));
	}

	/// Get the name of the Ident.
	[[nodiscard]] auto name() const -> std::string const & { return *ptr; }

	/// Rename all shared instances of the ident (interior mutability).
	void rename(std::string name) const { *ptr = std::move(name); }

	/// Count shared instances of the ident.
	[[nodiscard]] auto use_count() const -> long { return ptr.use_count(); }

	/// Equality for idents is based on address, NOT internal value.
	friend bool operator==(Ident const &a, Ident const &b) {
		return a.ptr == b.ptr;
	}
	friend bool operator!=(Ident const &a, Ident const &b) { return !(a == b); }
};

// -----------------------
// WGSL enumeration types (from wgsl-types syntax.rs)
// -----------------------

/// Address space enumeration.
/// Reference: <https://www.w3.org/TR/WGSL/#address-spaces>
enum class AddressSpace {
	Function,
	Private,
	Workgroup,
	Uniform,
	Storage,
	Handle,  // the handle address space cannot be spelled in WGSL
	Immediate,
};

/// Memory access mode enumeration.
/// Reference: <https://www.w3.org/TR/WGSL/#access-mode>
enum class AccessMode { Read, Write, ReadWrite };

/// Built-in value names (context-dependent names).
/// Reference: <https://www.w3.org/TR/WGSL/#builtin-value-names>
enum class BuiltinValue {
	VertexIndex,
	InstanceIndex,
	ClipDistances,
	Position,
	FrontFacing,
	FragDepth,
	PrimitiveIndex,
	SampleIndex,
	SampleMask,
	LocalInvocationId,
	LocalInvocationIndex,
	GlobalInvocationId,
	GlobalInvocationIndex,
	WorkgroupId,
	WorkgroupIndex,
	NumWorkgroups,
	SubgroupInvocationId,
	SubgroupSize,
	SubgroupId,
	NumSubgroups,
};

/// Diagnostic severity control names.
enum class DiagnosticSeverity { Error, Warning, Info, Off };

/// Interpolation type names.
enum class InterpolationType { Perspective, Linear, Flat };

/// Interpolation sampling names.
enum class InterpolationSampling { Center, Centroid, Sample, First, Either };

enum class UnaryOperator {
	LogicalNegation,    // `!`
	Negation,           // `-`
	BitwiseComplement,  // `~`
	AddressOf,          // `&`
	Indirection,        // `*`
};

enum class BinaryOperator {
	ShortCircuitOr,    // `||`
	ShortCircuitAnd,   // `&&`
	Addition,          // `+`
	Subtraction,       // `-`
	Multiplication,    // `*`
	Division,          // `/`
	Remainder,         // `%`
	Equality,          // `==`
	Inequality,        // `!=`
	LessThan,          // `<`
	LessThanEqual,     // `<=`
	GreaterThan,       // `>`
	GreaterThanEqual,  // `>=`
	BitwiseOr,         // `|` (also logical OR)
	BitwiseAnd,        // `&` (also logical AND)
	BitwiseXor,        // `^`
	ShiftLeft,         // `<<`
	ShiftRight,        // `>>`
};

enum class AssignmentOperator {
	Equal,             // `=`
	PlusEqual,         // `+=`
	MinusEqual,        // `-=`
	TimesEqual,        // `*=`
	DivisionEqual,     // `/=`
	ModuloEqual,       // `%=`
	AndEqual,          // `&=`
	OrEqual,           // `|=`
	XorEqual,          // `^=`
	ShiftRightAssign,  // `>>=`
	ShiftLeftAssign,   // `<<=`
};

/// Operator precedence (higher binds tighter), following WGSL.
[[nodiscard]] constexpr auto binary_operator_precedence(BinaryOperator op)
    -> int {
	switch (op) {
		case BinaryOperator::ShortCircuitOr:
			return 1;
		case BinaryOperator::ShortCircuitAnd:
			return 2;
		case BinaryOperator::BitwiseOr:
			return 3;
		case BinaryOperator::BitwiseXor:
			return 4;
		case BinaryOperator::BitwiseAnd:
			return 5;
		case BinaryOperator::Equality:
		case BinaryOperator::Inequality:
			return 6;
		case BinaryOperator::LessThan:
		case BinaryOperator::LessThanEqual:
		case BinaryOperator::GreaterThan:
		case BinaryOperator::GreaterThanEqual:
			return 7;
		case BinaryOperator::ShiftLeft:
		case BinaryOperator::ShiftRight:
			return 8;
		case BinaryOperator::Addition:
		case BinaryOperator::Subtraction:
			return 9;
		case BinaryOperator::Multiplication:
		case BinaryOperator::Division:
		case BinaryOperator::Remainder:
			return 10;
	}
	return 0;
}

/// Unary operators bind tighter than any binary operator.
[[nodiscard]] constexpr auto unary_operator_precedence(UnaryOperator) -> int {
	return 11;
}

// -----------------------
// ModulePath (WESL imports)
// -----------------------

/// Origin of a module path. Mirrors wgsl-parse `PathOrigin` (syntax.rs).
struct AbsoluteOrigin {  // `package::`
	friend bool operator==(AbsoluteOrigin const &,
	                       AbsoluteOrigin const &) = default;
};
struct RelativeOrigin {  // `self::` / `super::`
	int levels = 0;        // number of `super`s (`self` is 0)
	friend bool operator==(RelativeOrigin const &,
	                       RelativeOrigin const &) = default;
};
struct PackageOrigin {  // extern package name
	std::string package;
	friend bool operator==(PackageOrigin const &,
	                       PackageOrigin const &) = default;
};
using PathOrigin = std::variant<AbsoluteOrigin, RelativeOrigin, PackageOrigin>;
using Origin = PathOrigin;

/// A WESL module path, e.g. `package::foo::bar`, `super::baz`, `pkg::qux`.
/// Mirrors wgsl-parse `ModulePath` (syntax.rs:123-140, syntax_impl.rs).
struct ModulePath {
	PathOrigin origin = AbsoluteOrigin{};
	std::vector<std::string> components;

	ModulePath() = default;
	ModulePath(PathOrigin o, std::vector<std::string> c)
	    : origin(std::move(o)), components(std::move(c)) { }

	static auto create(PathOrigin origin, std::vector<std::string> components)
	    -> ModulePath {
		return ModulePath(std::move(origin), std::move(components));
	}

	/// A module path that refers to the root module, i.e. `package`.
	static auto new_root() -> ModulePath {
		return ModulePath(AbsoluteOrigin{}, {});
	}

	/// Create a new module path from a filesystem path.
	///
	/// * Paths with a root (leading `/`) produce `package::` paths.
	/// * Relative paths (starting with `.` or `..`) produce `self::` or
	///   `super::` paths.
	/// * The file extension is ignored.
	///
	/// Throws std::invalid_argument if the path is empty or escapes its origin.
	static auto from_path(std::string_view path) -> ModulePath {
		// strip the file extension
		auto const dot = path.find_last_of('.');
		auto const slash = path.find_last_of('/');
		if (dot != std::string_view::npos &&
		    (slash == std::string_view::npos || dot > slash)) {
			path = path.substr(0, dot);
		}

		std::vector<std::string_view> parts;
		std::size_t pos = 0;
		while (pos < path.size()) {
			auto const next = path.find('/', pos);
			auto const part = path.substr(pos, next == std::string_view::npos
			                                       ? std::string_view::npos
			                                       : next - pos);
			if (!part.empty()) {
				parts.push_back(part);
			}
			if (next == std::string_view::npos) {
				break;
			}
			pos = next + 1;
		}

		PathOrigin origin;
		std::size_t i = 0;
		if (!path.empty() && path.front() == '/') {
			origin = AbsoluteOrigin{};
		} else if (!parts.empty() && parts.front() == ".") {
			origin = RelativeOrigin{0};
			++i;
		} else if (!parts.empty() && parts.front() == "..") {
			int n = 0;
			while (i < parts.size() && parts[i] == "..") {
				++n;
				++i;
			}
			origin = RelativeOrigin{n};
		} else if (!parts.empty()) {
			origin = PackageOrigin{std::string(parts.front())};
			++i;
		} else {
			throw std::invalid_argument("ModulePath::from_path: path is empty");
		}

		std::vector<std::string> components;
		for (; i < parts.size(); ++i) {
			if (parts[i] == ".") {
				continue;
			}
			if (parts[i] == "..") {
				if (components.empty()) {
					throw std::invalid_argument(
					    "ModulePath::from_path: path escapes its origin");
				}
				components.pop_back();
				continue;
			}
			components.emplace_back(parts[i]);
		}
		return ModulePath(origin, std::move(components));
	}

	/// Append a component to the path.
	void push(std::string_view item) { components.emplace_back(item); }

	/// Get the first component of the module path.
	[[nodiscard]] auto first() const -> std::optional<std::string_view> {
		if (components.empty()) {
			return std::nullopt;
		}
		return components.front();
	}

	/// Get the last component of the module path.
	[[nodiscard]] auto last() const -> std::optional<std::string_view> {
		if (components.empty()) {
			return std::nullopt;
		}
		return components.back();
	}

	/// Append `suffix` components to the module path.
	[[nodiscard]] auto join(std::vector<std::string> suffix) const -> ModulePath {
		ModulePath result = *this;
		result.components.insert(result.components.end(),
		                         std::make_move_iterator(suffix.begin()),
		                         std::make_move_iterator(suffix.end()));
		return result;
	}

	/// Append `suffix` to the module path, producing a path relative to
	/// `*this` as if `suffix` was imported from module `*this`.
	///
	/// * If `suffix` is relative, its components are appended to `*this`
	///   (dropping `n` trailing components for `n` `super`s).
	/// * If `suffix` is absolute or package, `*this`'s components are ignored
	///   (except that an absolute import from inside a package stays a package
	///   import).
	/// * If both are package paths, `suffix` may import from a sub-package
	///   (the package is renamed `parent/child`, which cannot be spelled in
	///   code).
	[[nodiscard]] auto join_path(ModulePath const &suffix) const -> ModulePath {
		if (std::holds_alternative<AbsoluteOrigin>(suffix.origin)) {
			if (std::holds_alternative<PackageOrigin>(origin)) {
				// absolute import from inside a package is a package import
				return ModulePath(origin, suffix.components);
			}
			return suffix;
		}
		if (auto *rel = std::get_if<RelativeOrigin>(&suffix.origin)) {
			int const n = rel->levels;
			std::size_t const keep =
			    static_cast<std::size_t>(n) < components.size()
			        ? components.size() - static_cast<std::size_t>(n)
			        : 0;
			std::vector<std::string> comps(
			    components.begin(),
			    components.begin() + static_cast<std::ptrdiff_t>(keep));
			comps.insert(comps.end(), suffix.components.begin(),
			             suffix.components.end());
			PathOrigin new_origin = origin;
			if (auto *self_rel = std::get_if<RelativeOrigin>(&origin)) {
				int const extra = static_cast<std::size_t>(n) > components.size()
				                      ? n - static_cast<int>(components.size())
				                      : 0;
				new_origin = RelativeOrigin{self_rel->levels + extra};
			}
			return ModulePath(new_origin, std::move(comps));
		}
		auto const &suffix_pkg = std::get<PackageOrigin>(suffix.origin).package;
		if (auto *self_pkg = std::get_if<PackageOrigin>(&origin)) {
			auto const last_segment = [](std::string const &s) -> std::string_view {
				auto const p = s.rfind('/');
				return p == std::string::npos ? std::string_view(s)
				                              : std::string_view(s).substr(p + 1);
			};
			if (last_segment(self_pkg->package) == last_segment(suffix_pkg)) {
				// same package: use the suffix path with the package origin
				return ModulePath(origin, suffix.components);
			}
			// importing a sub-package (hack: rename to parent/child)
			return ModulePath(PackageOrigin{self_pkg->package + "/" + suffix_pkg},
			                  suffix.components);
		}
		return suffix;
	}

	/// Whether the module path starts with `prefix`.
	[[nodiscard]] auto starts_with(ModulePath const &prefix) const -> bool {
		return origin == prefix.origin &&
		       components.size() >= prefix.components.size() &&
		       std::equal(prefix.components.begin(), prefix.components.end(),
		                  components.begin());
	}

	/// Whether the module path points at the root module. See `new_root`.
	[[nodiscard]] auto is_root() const -> bool {
		return std::holds_alternative<AbsoluteOrigin>(origin) && components.empty();
	}

	friend bool operator==(ModulePath const &, ModulePath const &) = default;
};

/// Errors returned by `parse_module_path`.
enum class ModulePathParseError {
	Empty,             // module name cannot be empty
	MisplacedPackage,  // `package` must be a prefix of the module path
	MisplacedSelf,     // `self` must be a prefix of the module path
	MisplacedSuper,    // `super` must be a prefix of the module path
};

/// Parse a WESL module path string such as `"package::a::b"`, `"super::c"`
/// or `"pkg"`. Mirrors `FromStr for ModulePath` (syntax_impl.rs).
inline auto parse_module_path(std::string_view s)
    -> std::expected<ModulePath, ModulePathParseError> {
	std::vector<std::string_view> parts;
	std::size_t pos = 0;
	while (true) {
		auto const next = s.find("::", pos);
		if (next == std::string_view::npos) {
			parts.push_back(s.substr(pos));
			break;
		}
		parts.push_back(s.substr(pos, next - pos));
		pos = next + 2;
	}

	PathOrigin origin;
	std::size_t i = 0;
	if (parts.empty() || parts.front().empty()) {
		return std::unexpected(ModulePathParseError::Empty);
	}
	if (parts.front() == "package") {
		origin = AbsoluteOrigin{};
		i = 1;
	} else if (parts.front() == "self") {
		origin = RelativeOrigin{0};
		i = 1;
	} else if (parts.front() == "super") {
		int n = 1;
		i = 1;
		while (i < parts.size() && parts[i] == "super") {
			++n;
			++i;
		}
		origin = RelativeOrigin{n};
	} else {
		origin = PackageOrigin{std::string(parts.front())};
		i = 1;
	}

	std::vector<std::string> components;
	for (; i < parts.size(); ++i) {
		if (parts[i] == "package") {
			return std::unexpected(ModulePathParseError::MisplacedPackage);
		}
		if (parts[i] == "self") {
			return std::unexpected(ModulePathParseError::MisplacedSelf);
		}
		if (parts[i] == "super") {
			return std::unexpected(ModulePathParseError::MisplacedSuper);
		}
		components.emplace_back(parts[i]);
	}
	return ModulePath(origin, std::move(components));
}

/// Display a module path, e.g. `package::a::b`, `super::super::c`, `pkg::d`.
/// Mirrors `Display for ModulePath` (syntax_display.rs).
inline auto operator<<(std::ostream &os, ModulePath const &path)
    -> std::ostream & {
	if (std::holds_alternative<AbsoluteOrigin>(path.origin)) {
		os << "package";
	} else if (auto *rel = std::get_if<RelativeOrigin>(&path.origin)) {
		if (rel->levels == 0) {
			os << "self";
		} else {
			for (int i = 0; i < rel->levels; ++i) {
				if (i > 0) {
					os << "::";
				}
				os << "super";
			}
		}
	} else {
		os << std::get<PackageOrigin>(path.origin).package;
	}
	for (auto const &c : path.components) {
		os << "::" << c;
	}
	return os;
}

[[nodiscard]] inline auto to_string(ModulePath const &path) -> std::string {
	std::ostringstream oss;
	oss << path;
	return oss.str();
}

// -----------------------
// Visibility (WESL extension)
// -----------------------

enum class Visibility {
	Private,
	Package,  // default
	Public,
};

// -----------------------
// Expressions
// -----------------------

struct Expression;  // fwd: the variant is completed after the structs below

/// A spanned `Expression`. Declared before the expression structs so they can
/// hold it by value.
struct ExpressionNode : Spanned<Expression> {
	using Spanned<Expression>::Spanned;
};

/// F16 literal stored as f32 (no native half type). Mirrors
/// `LiteralExpression::F16(f32)`.
struct F16Lit {
	float value = 0.0f;
	friend bool operator==(F16Lit const &, F16Lit const &) = default;
};

/// Literal expressions. Mirrors wgsl-parse `LiteralExpression`.
/// Alternatives, in order: Bool, AbstractInt, AbstractFloat, I32, U32, F32,
/// F16.
using LiteralExpression = std::variant<bool,
                                       std::int64_t,
                                       double,
                                       std::int32_t,
                                       std::uint32_t,
                                       float,
                                       F16Lit>;

struct ParenthesizedExpression {
	ExpressionNode expression;
};

struct NamedComponentExpression {
	ExpressionNode base;
	Ident component;
};

struct IndexingExpression {
	ExpressionNode base;
	ExpressionNode index;
};

struct UnaryExpression {
	UnaryOperator operator_ = UnaryOperator::Negation;
	ExpressionNode operand;
};

struct BinaryExpression {
	BinaryOperator operator_ = BinaryOperator::Addition;
	ExpressionNode left;
	ExpressionNode right;
};

struct TemplateArg {
	ExpressionNode expression;
};

/// A type expression: an optional WESL module path, an identifier and
/// optional template arguments, e.g. `pkg::math::vec4<f32>`.
struct TypeExpression {
	/// WESL extension
	std::optional<ModulePath> path;
	Ident ident;
	std::optional<std::vector<TemplateArg>> template_args;
};

struct FunctionCall {
	TypeExpression ty;
	std::vector<ExpressionNode> arguments;
};
using FunctionCallExpression = FunctionCall;

/// Mirrors wgsl-parse `Expression`.
struct Expression : std::variant<LiteralExpression,
                                 ParenthesizedExpression,
                                 NamedComponentExpression,
                                 IndexingExpression,
                                 UnaryExpression,
                                 BinaryExpression,
                                 FunctionCall,
                                 TypeExpression> {
	using variant::variant;
};

// -----------------------
// Attributes
// -----------------------

struct Attribute;  // fwd
struct AttributeNode : Spanned<Attribute> {
	using Spanned<Attribute>::Spanned;
};
using Attributes = std::vector<AttributeNode>;

struct DiagnosticAttribute {
	DiagnosticSeverity severity = DiagnosticSeverity::Error;
	std::string rule;
};

struct InterpolateAttribute {
	InterpolationType ty = InterpolationType::Perspective;
	std::optional<InterpolationSampling> sampling;
};

struct WorkgroupSizeAttribute {
	ExpressionNode x;
	std::optional<ExpressionNode> y;
	std::optional<ExpressionNode> z;
};

struct CustomAttribute {
	std::string name;
	std::optional<std::vector<ExpressionNode>> arguments;
};

struct AlignAttr {
	ExpressionNode value;
};
struct BindingAttr {
	ExpressionNode value;
};
struct BlendSrcAttr {
	ExpressionNode value;
};
struct GroupAttr {
	ExpressionNode value;
};
struct IdAttr {
	ExpressionNode value;
};
struct LocationAttr {
	ExpressionNode value;
};
struct SizeAttr {
	ExpressionNode value;
};
struct ConstAttr { };
struct InvariantAttr { };
struct MustUseAttr { };
struct VertexAttr { };
struct FragmentAttr { };
struct ComputeAttr { };

/// WESL conditional compilation attributes: `@if(expr)`, `@elif(expr)`,
/// `@else`.
struct IfAttr {
	ExpressionNode condition;
};
struct ElifAttr {
	ExpressionNode condition;
};
struct ElseAttr { };

/// Mirrors wgsl-parse `Attribute`, including the WESL `If`/`Elif`/`Else`
/// conditional-compilation extension.
struct Attribute : std::variant<AlignAttr,
                                BindingAttr,
                                BlendSrcAttr,
                                BuiltinValue,
                                ConstAttr,
                                DiagnosticAttribute,
                                GroupAttr,
                                IdAttr,
                                InterpolateAttribute,
                                InvariantAttr,
                                LocationAttr,
                                MustUseAttr,
                                SizeAttr,
                                WorkgroupSizeAttribute,
                                VertexAttr,
                                FragmentAttr,
                                ComputeAttr,
                                IfAttr,
                                ElifAttr,
                                ElseAttr,
                                CustomAttribute> {
	using variant::variant;
};

[[nodiscard]] inline auto is_entry_point(Attribute const &attr) -> bool {
	return std::holds_alternative<VertexAttr>(attr) ||
	       std::holds_alternative<FragmentAttr>(attr) ||
	       std::holds_alternative<ComputeAttr>(attr);
}

[[nodiscard]] inline auto is_condcomp(Attribute const &attr) -> bool {
	return std::holds_alternative<IfAttr>(attr) ||
	       std::holds_alternative<ElifAttr>(attr) ||
	       std::holds_alternative<ElseAttr>(attr);
}

// -----------------------
// Imports (WESL extension)
// -----------------------

struct ImportItem {
	Ident ident;
	std::optional<Ident> rename;
};

struct Import;  // fwd
/// A braced collection of imports, e.g. `{ a, b::c }`.
struct ImportCollection {
	std::vector<Import> imports;
};

/// Mirrors wgsl-parse `ImportContent`: either a single item (with optional
/// `as` rename) or a braced collection of imports.
using ImportContent = std::variant<ImportItem, ImportCollection>;

struct Import {
	std::vector<std::string> path;
	ImportContent content;
};

struct ImportStatement {
	Attributes attributes;
	Visibility visibility = Visibility::Package;
	std::optional<ModulePath> path;
	ImportContent content;
};

// -----------------------
// Global directives
// -----------------------

struct DiagnosticDirective {
	Attributes attributes;  // WESL extension
	DiagnosticSeverity severity = DiagnosticSeverity::Error;
	std::string rule_name;
};

struct EnableDirective {
	Attributes attributes;  // WESL extension
	std::vector<std::string> extensions;
};

struct RequiresDirective {
	Attributes attributes;  // WESL extension
	std::vector<std::string> extensions;
};

using GlobalDirective =
    std::variant<DiagnosticDirective, EnableDirective, RequiresDirective>;

// -----------------------
// Declarations shared by global and statement scope
// -----------------------

/// An empty declaration (e.g. a stray semicolon).
struct Void { };

struct Declaration {
	/// The declaration kind: const / override / let / var.
	enum class Kind { Const, Override, Let, Var };
	Attributes attributes;
	Visibility visibility = Visibility::Package;
	Kind kind = Kind::Let;
	/// For `var` declarations: the optional address space and access mode.
	/// `nullopt` corresponds to handle space at module scope, function space
	/// otherwise.
	std::optional<std::pair<AddressSpace, std::optional<AccessMode>>> var_space;
	Ident ident;
	std::optional<TypeExpression> ty;
	std::optional<ExpressionNode> initializer;
};
using DeclarationKind = Declaration::Kind;

struct ConstAssert {
	Attributes attributes;  // WESL extension
	ExpressionNode expression;
};

// -----------------------
// Statements
// -----------------------

struct Statement;  // fwd
struct StatementNode : Spanned<Statement> {
	using Spanned<Statement>::Spanned;
};

struct CompoundStatement {
	Attributes attributes;
	std::vector<StatementNode> statements;
};

struct AssignmentStatement {
	Attributes attributes;  // WESL extension
	AssignmentOperator operator_ = AssignmentOperator::Equal;
	ExpressionNode lhs;
	ExpressionNode rhs;
};

struct IncrementStatement {
	Attributes attributes;  // WESL extension
	ExpressionNode expression;
};

struct DecrementStatement {
	Attributes attributes;  // WESL extension
	ExpressionNode expression;
};

struct IfClause {
	ExpressionNode expression;
	CompoundStatement body;
};

struct ElseIfClause {
	ExpressionNode expression;
	CompoundStatement body;
};

struct ElseClause {
	CompoundStatement body;
};

struct IfStatement {
	Attributes attributes;
	IfClause if_clause;
	std::vector<ElseIfClause> else_if_clauses;
	std::optional<ElseClause> else_clause;
};

struct DefaultSelector { };
using CaseSelector = std::variant<DefaultSelector, ExpressionNode>;

struct SwitchClause {
	Attributes attributes;  // WESL extension
	std::vector<CaseSelector> case_selectors;
	CompoundStatement body;
};

struct SwitchStatement {
	Attributes attributes;
	ExpressionNode expression;
	Attributes body_attributes;
	std::vector<SwitchClause> clauses;
};

struct BreakIfStatement {
	Attributes attributes;  // WESL extension
	ExpressionNode expression;
};

struct ContinuingStatement {
	Attributes attributes;  // WESL extension
	CompoundStatement body;
	std::optional<BreakIfStatement> break_if;
};

struct LoopStatement {
	Attributes attributes;
	CompoundStatement body;
	/// A `continuing` clause only appears inside a loop body; it is stored here
	/// rather than as a `Statement` variant.
	std::optional<ContinuingStatement> continuing;
};

struct ForStatement {
	Attributes attributes;
	std::optional<StatementNode> initializer;
	std::optional<ExpressionNode> condition;
	std::optional<StatementNode> update;
	CompoundStatement body;
};

struct WhileStatement {
	Attributes attributes;
	ExpressionNode condition;
	CompoundStatement body;
};

struct BreakStatement {
	Attributes attributes;  // WESL extension
};

struct ContinueStatement {
	Attributes attributes;  // WESL extension
};

struct ReturnStatement {
	Attributes attributes;  // WESL extension
	std::optional<ExpressionNode> expression;
};

struct DiscardStatement {
	Attributes attributes;  // WESL extension
};

struct FunctionCallStatement {
	Attributes attributes;  // WESL extension
	FunctionCall call;
};

using ConstAssertStatement = ConstAssert;
using DeclarationStatement = Declaration;

/// Mirrors wgsl-parse `Statement`.
struct Statement : std::variant<Void,
                                CompoundStatement,
                                AssignmentStatement,
                                IncrementStatement,
                                DecrementStatement,
                                IfStatement,
                                SwitchStatement,
                                LoopStatement,
                                ForStatement,
                                WhileStatement,
                                BreakStatement,
                                ContinueStatement,
                                ReturnStatement,
                                DiscardStatement,
                                FunctionCallStatement,
                                ConstAssert,
                                Declaration> {
	using variant::variant;
};

// -----------------------
// Global declarations
// -----------------------

struct TypeAlias {
	Attributes attributes;  // WESL extension
	Visibility visibility = Visibility::Package;
	Ident ident;
	TypeExpression ty;
};

struct StructMember {
	Attributes attributes;
	Ident ident;
	TypeExpression ty;
};
struct StructMemberNode : Spanned<StructMember> {
	using Spanned<StructMember>::Spanned;
};

struct Struct {
	Attributes attributes;  // WESL extension
	Visibility visibility = Visibility::Package;
	Ident ident;
	std::vector<StructMemberNode> members;
};
using StructDecl = Struct;

struct FormalParameter {
	Attributes attributes;
	Ident ident;
	TypeExpression ty;
};

struct Function {
	Attributes attributes;
	Visibility visibility = Visibility::Package;
	Ident ident;
	std::vector<FormalParameter> parameters;
	Attributes return_attributes;
	std::optional<TypeExpression> return_type;
	CompoundStatement body;
};
using FunctionDecl = Function;

struct GlobalDeclaration;  // fwd
struct GlobalDeclarationNode : Spanned<GlobalDeclaration> {
	using Spanned<GlobalDeclaration>::Spanned;
};

/// WESL extension: a braced group of global declarations with attributes.
struct CompoundGlobalDeclaration {
	Attributes attributes;
	std::vector<GlobalDeclarationNode> body;
};

/// Mirrors wgsl-parse `GlobalDeclaration`.
struct GlobalDeclaration : std::variant<Void,
                                        Declaration,
                                        TypeAlias,
                                        Struct,
                                        Function,
                                        ConstAssert,
                                        CompoundGlobalDeclaration> {
	using variant::variant;
};

// -----------------------
// Translation unit
// -----------------------

/// The root of the syntax tree. Mirrors wgsl-parse `TranslationUnit`.
struct TranslationUnit {
	std::vector<ImportStatement> imports;
	std::vector<GlobalDirective> global_directives;
	std::vector<GlobalDeclarationNode> global_declarations;
};

}  // namespace wesl

// Hash for idents is based on address, NOT internal value.
template <>
struct std::hash<wesl::Ident> {
	auto operator()(wesl::Ident const &id) const noexcept -> std::size_t {
		return std::hash<std::shared_ptr<std::string>>{}(id.ptr);
	}
};
