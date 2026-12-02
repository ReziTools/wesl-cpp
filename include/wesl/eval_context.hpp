// Interpreter context, scope stack, syntax lookup, attribute evaluation and
// the built-in prelude table.
//
// Ported from wesl-rs:
//   * `crates/wesl/src/eval/mod.rs`      - `Scope`, `ScopeKind`, `Context`,
//                                          `SyntaxUtil`
//   * `crates/wesl/src/eval/attrs.rs`    - `EvalAttrs`
//   * `crates/wesl/src/eval/prelude.rs`  - `PRELUDE`, `ATTR_INTRINSIC`
//   * `crates/wesl/src/eval/prelude.wesl`- the prelude declarations
//   * `crates/wgsl-types/src/lib.rs`     - `ShaderStage`
//   * `crates/wesl/src/eval/exec.rs`     - the `with_stage` guard (macro)
//
// Layout of this header:
//   1. `ShaderStage` and its stage spellings.
//   2. Evaluation error factories (`EvalError` variants used here): every
//      factory renders the exact `thiserror` message of the corresponding
//      `EvalError` variant and tags the error as `ErrorKind::Eval`, like
//      `value.hpp` does for the `wgsl-types` errors.
//   3. `ScopeKind`.
//   4. `Scope<T>` - the interpreter scope stack.
//   5. The prelude: compile-time tables of functions, structs, aliases and
//      const declarations plus their lookups.
//   6. `Context` - the interpreter state.
//   7. `StageGuard` / `with_stage`.
//   8. `SyntaxUtil` - declaration lookup over a `TranslationUnit`.
//   9. Attribute evaluation (`EvalAttrs`).
//
// Deviations from the Rust original (all forced by C++ or by the layering of
// this port):
// * `Scope<T>` is a stack of frames (`std::deque<Frame>`) instead of a chain of
//   `Rc<ScopeInner<T>>`; see the comment above the class for the exact mapping.
// * The prelude is *not* parsed from WGSL source at startup: `prelude.wesl` is
//   transcribed into `constexpr` tables. Rust's `PRELUDE: LazyLock<T>`
//   `TranslationUnit` therefore has no C++ counterpart; `decl()` returns a
//   `DeclRef` that is either a user syntax node or a prelude table entry.
// * `EvalAttrs` is a view over an attribute list instead of a blanket trait
//   impl (C++ has no blanket impls), and the expression containing attribute
//   arguments is evaluated through `Context::eval_expr`, a hook that defaults
//   to a literal-folding evaluator. The full const evaluator
//   (`Eval::eval_value` in `eval.rs`) installs itself with
//   `Context::set_expr_evaluator`, which keeps this header below `eval.hpp` in
//   the include graph.
// * Rust panics become `std::logic_error` throws (as in `value.hpp`).
// * `resolve_alias` bounds the alias-chain walk (Rust recurses until a cycle
//   overflows the stack); cyclic aliases are rejected by WESL validation
//   before evaluation in both implementations.
// * `ShaderStage` and the three `EvalError` builders whose message `wgsl-types`
//   shares (`error_todo`, `error_unary`, `error_unknown_type`) are defined once
//   in `value.hpp`, so this header can be included together with the builtin
//   port in `builtins.hpp`.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "wesl/display.hpp"  // operator<< for every syntax node, to_string
#include "wesl/error.hpp"    // Error, ErrorKind
#include "wesl/parser.hpp"   // parse_expression (lazy prelude alias targets)
#include "wesl/syntax.hpp"   // TranslationUnit and the AST data model
#include "wesl/value.hpp"    // Instance, RefInstance, Type

namespace wesl {

// -----------------------
// 1. Shader stage
// -----------------------

/// The stage spelling used by `EvalError::NotAccessible`, i.e.
/// "declaration `x` is not accessible at <stage> time".
[[nodiscard]] constexpr auto stage_name(ShaderStage stage) -> std::string_view {
	switch (stage) {
		case ShaderStage::Const:
			return "shader-module-creation";
		case ShaderStage::Override:
			return "pipeline-creation";
		case ShaderStage::Exec:
			return "shader-execution";
	}
	return "";
}

/// Stream a stage as its WGSL spelling (`const`, `override`, `exec`).
inline auto operator<<(std::ostream &os, ShaderStage stage) -> std::ostream & {
	switch (stage) {
		case ShaderStage::Const:
			return os << "const";
		case ShaderStage::Override:
			return os << "override";
		case ShaderStage::Exec:
			return os << "exec";
	}
	return os;
}

// -----------------------
// 2. Evaluation errors
// -----------------------
//
// `eval/mod.rs` has no error type of its own: the interpreter errors live in
// `eval/error.rs` (`EvalError`) and `attrs.rs`/`mod.rs` only raise a handful of
// them. Each factory below renders the exact `EvalError` `Display` message and
// tags the error `ErrorKind::Eval`, mirroring how `value.hpp` ports the
// `wgsl-types` errors.

namespace eval_context_detail {

[[nodiscard]] inline auto make_eval_error(std::string message) -> Error {
	return Error{.kind = ErrorKind::Eval, .message = std::move(message)};
}

}  // namespace eval_context_detail

/// `EvalError::Type`: "expected type `{0}`, got `{1}`".
[[nodiscard]] inline auto error_type(Type const &expected, Type const &got)
    -> Error {
	return eval_context_detail::make_eval_error("expected type `" +
	                                            to_string(expected) + "`, got `" +
	                                            to_string(got) + "`");
}

/// `EvalError::NegOverflow`: "attempt to negate with overflow".
[[nodiscard]] inline auto error_neg_overflow() -> Error {
	return eval_context_detail::make_eval_error(
	    "attempt to negate with overflow");
}

/// `EvalError::NotAccessible`: "declaration `{0}` is not accessible at
/// {stage} time".
[[nodiscard]] inline auto error_not_accessible(std::string const &name,
                                               ShaderStage stage) -> Error {
	return eval_context_detail::make_eval_error(
	    "declaration `" + name + "` is not accessible at " +
	    std::string(stage_name(stage)) + " time");
}

/// `EvalError::NotType`: "expected a type, got declaration `{0}`".
[[nodiscard]] inline auto error_not_type(std::string const &name) -> Error {
	return eval_context_detail::make_eval_error(
	    "expected a type, got declaration `" + name + "`");
}

/// `EvalError::UnknownStruct`: "unknown struct `{0}`".
[[nodiscard]] inline auto error_unknown_struct(std::string const &name)
    -> Error {
	return eval_context_detail::make_eval_error("unknown struct `" + name + "`");
}

/// `EvalError::UnknownDecl`: "unknown declaration `{0}`".
[[nodiscard]] inline auto error_unknown_decl(std::string const &name) -> Error {
	return eval_context_detail::make_eval_error("unknown declaration `" + name +
	                                            "`");
}

/// `EvalError::UnknownFunction`: "unknown function `{0}`".
[[nodiscard]] inline auto error_unknown_function(std::string const &name)
    -> Error {
	return eval_context_detail::make_eval_error("unknown function `" + name +
	                                            "`");
}

/// `EvalError::NotCallable`: "declaration `{0}` is not callable".
[[nodiscard]] inline auto error_not_callable(std::string const &name) -> Error {
	return eval_context_detail::make_eval_error("declaration `" + name +
	                                            "` is not callable");
}

/// `EvalError::DuplicateDecl`: "duplicate declaration of `{0}` in the current
/// scope".
[[nodiscard]] inline auto error_duplicate_decl(std::string const &name)
    -> Error {
	return eval_context_detail::make_eval_error("duplicate declaration of `" +
	                                            name + "` in the current scope");
}

/// `EvalError::MissingBindAttr`: "missing `@group` or `@binding` attributes".
[[nodiscard]] inline auto error_missing_bind_attr() -> Error {
	return eval_context_detail::make_eval_error(
	    "missing `@group` or `@binding` attributes");
}

/// `EvalError::MissingWorkgroupSize`: "missing `@workgroup_size` attribute".
[[nodiscard]] inline auto error_missing_workgroup_size() -> Error {
	return eval_context_detail::make_eval_error(
	    "missing `@workgroup_size` attribute");
}

/// `EvalError::NegativeAttr`: "`the attribute must evaluate to a positive
/// integer, got `{0}`" (the stray backtick is upstream's).
[[nodiscard]] inline auto error_negative_attr(std::int64_t value) -> Error {
	return eval_context_detail::make_eval_error(
	    "`the attribute must evaluate to a positive integer, got `" +
	    std::to_string(value) + "`");
}

/// `EvalError::InvalidBlendSrc`: "the `@blend_src` attribute must evaluate to 0
/// or 1, got `{0}`".
[[nodiscard]] inline auto error_invalid_blend_src(std::uint32_t value)
    -> Error {
	return eval_context_detail::make_eval_error(
	    "the `@blend_src` attribute must evaluate to 0 or 1, got `" +
	    std::to_string(value) + "`");
}

// -----------------------
// 3. Scope kind
// -----------------------

/// Whether declarations are being evaluated at module or function scope.
/// Mirrors `ScopeKind` (`eval/mod.rs`).
enum class ScopeKind : std::uint8_t {
	Module,    ///< module scope
	Function,  ///< function scope
};

/// Stream a scope kind as its `Display` spelling (`module` / `function`).
inline auto operator<<(std::ostream &os, ScopeKind kind) -> std::ostream & {
	switch (kind) {
		case ScopeKind::Module:
			return os << "module";
		case ScopeKind::Function:
			return os << "function";
	}
	return os;
}

// -----------------------
// 4. Scope stack
// -----------------------

/// A stack of interpreter scopes (Rust `Scope<T>`, `eval/mod.rs`).
///
/// Mapping from the Rust implementation: Rust keeps a chain of
/// `Rc<ScopeInner<T>>` nodes (`inner.local`, `inner.parent`,
/// `inner.transparent`) and edits the innermost one through
/// `Rc::get_mut(..).expect("cannot edit a parent scope")`. Here the same chain
/// is a `std::deque<Frame>` in which frame `i + 1` is the child of frame `i`
/// and the last frame is the current scope:
///
/// | Rust                          | C++                             |
/// | ----------------------------- | ------------------------------- |
/// | `Rc<ScopeInner>` chain        | `frames_` deque, innermost last |
/// | `push`/`push_transparent`     | `emplace_back` a new `Frame`    |
/// | `pop`                         | `pop_back` (throws at the root) |
/// | `make_transparent`            | flip `frames_.back().transparent`|
/// | `Rc::get_mut` in `add`/`local_get_mut` | edit `frames_.back()`   |
///
/// Consequences of the mapping:
/// * The "cannot edit a parent scope" panic is impossible: only the innermost
///   frame is ever mutated and it is uniquely owned, so no `get_mut` check is
///   needed.
/// * `std::deque` (not `std::vector`) holds the frames so that `push` never
///   invalidates pointers/references handed out for the enclosing frames,
///   which is the guarantee Rust gets from `Rc`. `pop` invalidates exactly the
///   references into the dropped scope, like dropping the `Rc` does.
/// * `std::map` (not `std::unordered_map`) holds the locals of a frame: it
///   supports heterogeneous lookup with `std::string_view` without allocating
///   and keeps value references stable on insertion. Rust's `HashMap`
///   iteration order is unspecified, so `keys()` order is unspecified too.
template <typename T>
class Scope {
 public:
	/// A root scope with no parent (Rust `Scope::new` / `Scope::default`).
	Scope() { frames_.emplace_back(); }

	/// Whether this is the root scope (Rust `Scope::is_root`).
	[[nodiscard]] auto is_root() const -> bool { return frames_.size() == 1; }

	/// Number of parent scopes above the root (Rust `Scope::depth`).
	[[nodiscard]] auto depth() const -> std::uint32_t {
		return static_cast<std::uint32_t>(frames_.size() - 1);
	}

	/// Whether the current scope is transparent.
	[[nodiscard]] auto is_transparent() const -> bool {
		return frames_.back().transparent;
	}

	/// Mark the current scope transparent. Variables in a transparent scope
	/// have the same scope as the parent scope, which is what `for` loops and
	/// function calls need (their initializer/formal parameters end together
	/// with the body). When the transparent scope ends, its declarations are
	/// dropped.
	///
	/// see <https://github.com/gpuweb/gpuweb/issues/5024>
	void make_transparent() { frames_.back().transparent = true; }

	/// Enter a new, non-transparent scope (Rust `Scope::push`).
	void push() { frames_.emplace_back(); }

	/// Enter a new transparent scope (Rust `Scope::push_transparent`).
	void push_transparent() {
		frames_.emplace_back();
		frames_.back().transparent = true;
	}

	/// Leave the current scope (Rust `Scope::pop`).
	///
	/// Throws `std::logic_error` when called on the root scope (Rust panics
	/// with "failed to pop scope").
	void pop() {
		if (is_root()) {
			throw std::logic_error("failed to pop scope");
		}
		frames_.pop_back();
	}

	/// Add a binding to the current scope; returns `false` and leaves the scope
	/// unchanged if the name is already visible (Rust `Scope::add`).
	auto add(std::string name, T value) -> bool {
		if (local_contains(name)) {
			return false;
		}
		frames_.back().local.emplace(std::move(name), std::move(value));
		return true;
	}

	/// Get a mutable reference to a binding of the current scope only (Rust
	/// `Scope::local_get_mut`). Returns `nullptr` when absent.
	[[nodiscard]] auto local_get_mut(std::string_view name) -> T * {
		auto const it = frames_.back().local.find(name);
		return it == frames_.back().local.end() ? nullptr : &it->second;
	}

	/// Look a name up through the whole scope chain, innermost first (Rust
	/// `Scope::get`).
	[[nodiscard]] auto get(std::string_view name) const -> T const * {
		for (auto it = frames_.rbegin(); it != frames_.rend(); ++it) {
			auto const found = it->local.find(name);
			if (found != it->local.end()) {
				return &found->second;
			}
		}
		return nullptr;
	}

	/// Whether the name can be declared in the current scope (Rust
	/// `Scope::local_contains`).
	///
	/// A transparent scope shares its visibility with its parent, so a name
	/// that is declared in the parent's *locals* cannot be redeclared here: it
	/// would shadow a variable of the same scope.
	[[nodiscard]] auto local_contains(std::string_view name) const -> bool {
		if (frames_.back().local.contains(name)) {
			return true;
		}
		// Rust: `transparent && parent.local.contains_key(name)`, i.e. only the
		// immediate parent is checked. The root scope has no parent, so it can
		// never shadow anything.
		return frames_.back().transparent && frames_.size() >= 2 &&
		       frames_.at(frames_.size() - 2).local.contains(name);
	}

	/// Whether the name is visible in this scope or any parent (Rust
	/// `Scope::contains`).
	[[nodiscard]] auto contains(std::string_view name) const -> bool {
		for (auto it = frames_.rbegin(); it != frames_.rend(); ++it) {
			if (it->local.contains(name)) {
				return true;
			}
		}
		return false;
	}

	/// The names visible in this scope, innermost scope first (Rust
	/// `Scope::iter_keys`). The order inside a frame is unspecified.
	[[nodiscard]] auto keys() const -> std::vector<std::string_view> {
		std::vector<std::string_view> out;
		for (auto it = frames_.rbegin(); it != frames_.rend(); ++it) {
			for (auto const &entry : it->local) {
				out.push_back(entry.first);
			}
		}
		return out;
	}

	/// Number of frames currently on the stack.
	[[nodiscard]] auto frame_count() const -> std::size_t {
		return frames_.size();
	}

 private:
	struct Frame {
		bool transparent = false;
		std::map<std::string, T, std::less<>> local;
	};

	std::deque<Frame> frames_;
};

// -----------------------
// 5. The prelude
// -----------------------
//
// Rust parses `eval/prelude.wesl` into a `TranslationUnit` on first use
// (`PRELUDE: LazyLock<TranslationUnit>`). C++ has no lazily parsed static AST
// here: `prelude.wesl` is transcribed into `constexpr` tables below, one row
// per declaration, in source order and with the source's section comments.
// Lookups go through a map built once on first use (never at startup, and no
// WGSL is parsed for it).
//
// `@extension(...)` is recorded even though the Rust prelude relies on the
// parser to attach it: it is the flag that decides whether a prelude entry is
// available, so dropping it would lose information.
//
// The table entries are aggregates filled with designated initializers, and
// every field that the table rows skip carries an explicit `{}` default member
// initializer. Those are load-bearing: without them clang warns with
// `-Wmissing-designated-field-initializers` on each row that omits the field.

/// A formal parameter of a prelude function.
struct PreludeParam {
	std::string_view name;
	std::string_view ty_name;
};

/// A prelude function (`eval/prelude.wesl`).
struct PreludeFn {
	std::string_view name;
	/// Formal parameters in declaration order. `wgsl-rs` declares every prelude
	/// function with an empty parameter list (the intrinsic signatures are
	/// checked against `wgsl-types/src/builtin`), so all entries are empty.
	std::span<PreludeParam const> params{};
	/// Return type spelling, or empty for a function with no return type.
	std::string_view return_ty_name{};
	bool is_const = false;         ///< has `@const`
	bool must_use = false;         ///< has `@must_use`
	bool is_intrinsic = false;     ///< body has `@__intrinsic`
	std::string_view extension{};  ///< `@extension(...)` name, or empty
};

/// A member of a prelude struct.
struct PreludeMember {
	std::string_view name;
	std::string_view ty_name;
};

/// A prelude struct (`eval/prelude.wesl`).
struct PreludeStruct {
	std::string_view name;
	std::span<PreludeMember const> members{};
	std::string_view extension{};
	/// Template parameters declared with `@generic(...)`, or empty.
	std::string_view generic_params{};
};

/// A prelude type alias (`eval/prelude.wesl`).
struct PreludeAlias {
	std::string_view name;
	/// The aliased type spelling, e.g. `vec2<i32>` for `vec2i`.
	std::string_view ty_name{};
	std::string_view extension{};
};

/// A `const` declaration of the prelude (the `naga` ray-tracing flags).
struct PreludeConst {
	std::string_view name;
	/// The initializer spelling, e.g. `0x10`.
	std::string_view value{};
	std::string_view extension{};
};

namespace prelude_detail {

// Compact constructors for the three flag combinations that cover all but five
// prelude functions; they keep the table readable and the flags explicit.

/// `@const @must_use fn f() @__intrinsic {}`.
[[nodiscard]] constexpr auto const_intrinsic(std::string_view name,
                                             std::string_view extension = {})
    -> PreludeFn {
	return PreludeFn{
	    .name = name,
	    .is_const = true,
	    .must_use = true,
	    .is_intrinsic = true,
	    .extension = extension,
	};
}

/// `@must_use fn f() @__intrinsic {}`.
[[nodiscard]] constexpr auto must_use_intrinsic(std::string_view name,
                                                std::string_view extension = {})
    -> PreludeFn {
	return PreludeFn{
	    .name = name,
	    .must_use = true,
	    .is_intrinsic = true,
	    .extension = extension,
	};
}

/// `fn f() @__intrinsic {}`.
[[nodiscard]] constexpr auto intrinsic(std::string_view name,
                                       std::string_view extension = {})
    -> PreludeFn {
	return PreludeFn{.name = name, .is_intrinsic = true, .extension = extension};
}

}  // namespace prelude_detail

// Member lists of the prelude structs.
//
// `std::array` holds a C array, so its elements need the extra brace pair below
// and designated initializers cannot be brace-elided into it:
// `readability-trailing-comma` misreads the resulting `{{ ... }}` as an
// initializer list without a trailing comma, hence the NOLINT block.

// NOLINTBEGIN(readability-trailing-comma)
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_f32 = {{
    {.name = "fract", .ty_name = "f32"},
    {.name = "exp", .ty_name = "i32"},
}};
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_f16 = {{
    {.name = "fract", .ty_name = "f16"},
    {.name = "exp", .ty_name = "i32"},
}};
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_abstract =
    {{
        {.name = "fract", .ty_name = "__AbstractFloat"},
        {.name = "exp", .ty_name = "__AbstractInt"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_vec2_f32 =
    {{
        {.name = "fract", .ty_name = "vec2<f32>"},
        {.name = "exp", .ty_name = "vec2<i32>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_vec3_f32 =
    {{
        {.name = "fract", .ty_name = "vec3<f32>"},
        {.name = "exp", .ty_name = "vec3<i32>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_vec4_f32 =
    {{
        {.name = "fract", .ty_name = "vec4<f32>"},
        {.name = "exp", .ty_name = "vec4<i32>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_vec2_f16 =
    {{
        {.name = "fract", .ty_name = "vec2<f16>"},
        {.name = "exp", .ty_name = "vec2<i32>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_vec3_f16 =
    {{
        {.name = "fract", .ty_name = "vec3<f16>"},
        {.name = "exp", .ty_name = "vec3<i32>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_frexp_result_vec4_f16 =
    {{
        {.name = "fract", .ty_name = "vec4<f16>"},
        {.name = "exp", .ty_name = "vec4<i32>"},
    }};
inline constexpr std::array<PreludeMember, 2>
    k_members_frexp_result_vec2_abstract = {{
        {.name = "fract", .ty_name = "vec2<__AbstractFloat>"},
        {.name = "exp", .ty_name = "vec2<__AbstractInt>"},
    }};
inline constexpr std::array<PreludeMember, 2>
    k_members_frexp_result_vec3_abstract = {{
        {.name = "fract", .ty_name = "vec3<__AbstractFloat>"},
        {.name = "exp", .ty_name = "vec3<__AbstractInt>"},
    }};
inline constexpr std::array<PreludeMember, 2>
    k_members_frexp_result_vec4_abstract = {{
        {.name = "fract", .ty_name = "vec4<__AbstractFloat>"},
        {.name = "exp", .ty_name = "vec4<__AbstractInt>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_f32 = {{
    {.name = "fract", .ty_name = "f32"},
    {.name = "whole", .ty_name = "f32"},
}};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_f16 = {{
    {.name = "fract", .ty_name = "f16"},
    {.name = "whole", .ty_name = "f16"},
}};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_abstract = {
    {
        {.name = "fract", .ty_name = "__AbstractFloat"},
        {.name = "whole", .ty_name = "__AbstractFloat"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_vec2_f32 = {
    {
        {.name = "fract", .ty_name = "vec2<f32>"},
        {.name = "whole", .ty_name = "vec2<f32>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_vec3_f32 = {
    {
        {.name = "fract", .ty_name = "vec3<f32>"},
        {.name = "whole", .ty_name = "vec3<f32>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_vec4_f32 = {
    {
        {.name = "fract", .ty_name = "vec4<f32>"},
        {.name = "whole", .ty_name = "vec4<f32>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_vec2_f16 = {
    {
        {.name = "fract", .ty_name = "vec2<f16>"},
        {.name = "whole", .ty_name = "vec2<f16>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_vec3_f16 = {
    {
        {.name = "fract", .ty_name = "vec3<f16>"},
        {.name = "whole", .ty_name = "vec3<f16>"},
    }};
inline constexpr std::array<PreludeMember, 2> k_members_modf_result_vec4_f16 = {
    {
        {.name = "fract", .ty_name = "vec4<f16>"},
        {.name = "whole", .ty_name = "vec4<f16>"},
    }};
inline constexpr std::array<PreludeMember, 2>
    k_members_modf_result_vec2_abstract = {{
        {.name = "fract", .ty_name = "vec2<__AbstractFloat>"},
        {.name = "whole", .ty_name = "vec2<__AbstractFloat>"},
    }};
inline constexpr std::array<PreludeMember, 2>
    k_members_modf_result_vec3_abstract = {{
        {.name = "fract", .ty_name = "vec3<__AbstractFloat>"},
        {.name = "whole", .ty_name = "vec3<__AbstractFloat>"},
    }};
inline constexpr std::array<PreludeMember, 2>
    k_members_modf_result_vec4_abstract = {{
        {.name = "fract", .ty_name = "vec4<__AbstractFloat>"},
        {.name = "whole", .ty_name = "vec4<__AbstractFloat>"},
    }};
inline constexpr std::array<PreludeMember, 2>
    k_members_atomic_compare_exchange_result = {{
        {.name = "old_value", .ty_name = "T"},
        {.name = "exchanged", .ty_name = "bool"},
    }};
inline constexpr std::array<PreludeMember, 6> k_members_RayDesc = {{
    {.name = "flags", .ty_name = "u32"},
    {.name = "cull_mask", .ty_name = "u32"},
    {.name = "t_min", .ty_name = "f32"},
    {.name = "t_max", .ty_name = "f32"},
    {.name = "origin", .ty_name = "vec3<f32>"},
    {.name = "dir", .ty_name = "vec3<f32>"},
}};
inline constexpr std::array<PreludeMember, 11> k_members_RayIntersection = {{
    {.name = "kind", .ty_name = "u32"},
    {.name = "t", .ty_name = "f32"},
    {.name = "instance_custom_data", .ty_name = "u32"},
    {.name = "instance_index", .ty_name = "u32"},
    {.name = "sbt_record_offset", .ty_name = "u32"},
    {.name = "geometry_index", .ty_name = "u32"},
    {.name = "primitive_index", .ty_name = "u32"},
    {.name = "barycentrics", .ty_name = "vec2<f32>"},
    {.name = "front_face", .ty_name = "bool"},
    {.name = "object_to_world", .ty_name = "mat4x3<f32>"},
    {.name = "world_to_object", .ty_name = "mat4x3<f32>"},
}};

/// All prelude functions, in `prelude.wesl` source order.
inline constexpr std::array<PreludeFn, 156> k_prelude_functions = {{
    // bitcast
    prelude_detail::const_intrinsic("bitcast"),
    // logical
    prelude_detail::const_intrinsic("all"),
    prelude_detail::const_intrinsic("any"),
    prelude_detail::const_intrinsic("select"),
    // array
    prelude_detail::const_intrinsic("arrayLength"),
    // numeric
    prelude_detail::const_intrinsic("abs"),
    prelude_detail::const_intrinsic("acos"),
    prelude_detail::const_intrinsic("acosh"),
    prelude_detail::const_intrinsic("asin"),
    prelude_detail::const_intrinsic("asinh"),
    prelude_detail::const_intrinsic("atan"),
    prelude_detail::const_intrinsic("atanh"),
    prelude_detail::const_intrinsic("atan2"),
    prelude_detail::const_intrinsic("ceil"),
    prelude_detail::const_intrinsic("clamp"),
    prelude_detail::const_intrinsic("cos"),
    prelude_detail::const_intrinsic("cosh"),
    prelude_detail::const_intrinsic("countLeadingZeros"),
    prelude_detail::const_intrinsic("countOneBits"),
    prelude_detail::const_intrinsic("countTrailingZeros"),
    prelude_detail::const_intrinsic("cross"),
    prelude_detail::const_intrinsic("degrees"),
    prelude_detail::const_intrinsic("determinant"),
    prelude_detail::const_intrinsic("distance"),
    prelude_detail::const_intrinsic("dot"),
    prelude_detail::const_intrinsic("dot4U8Packed"),
    prelude_detail::const_intrinsic("dot4I8Packed"),
    prelude_detail::const_intrinsic("exp"),
    prelude_detail::const_intrinsic("exp2"),
    prelude_detail::const_intrinsic("extractBits"),
    prelude_detail::const_intrinsic("faceForward"),
    prelude_detail::const_intrinsic("firstLeadingBit"),
    prelude_detail::const_intrinsic("firstTrailingBit"),
    prelude_detail::const_intrinsic("floor"),
    prelude_detail::const_intrinsic("fma"),
    prelude_detail::const_intrinsic("fract"),
    prelude_detail::const_intrinsic("frexp"),
    prelude_detail::const_intrinsic("insertBits"),
    prelude_detail::const_intrinsic("inverseSqrt"),
    prelude_detail::const_intrinsic("ldexp"),
    prelude_detail::const_intrinsic("length"),
    prelude_detail::const_intrinsic("log"),
    prelude_detail::const_intrinsic("log2"),
    prelude_detail::const_intrinsic("max"),
    prelude_detail::const_intrinsic("min"),
    prelude_detail::const_intrinsic("mix"),
    prelude_detail::const_intrinsic("modf"),
    prelude_detail::const_intrinsic("normalize"),
    prelude_detail::const_intrinsic("pow"),
    prelude_detail::const_intrinsic("quantizeToF16"),
    prelude_detail::const_intrinsic("radians"),
    prelude_detail::const_intrinsic("reflect"),
    prelude_detail::const_intrinsic("refract"),
    prelude_detail::const_intrinsic("reverseBits"),
    prelude_detail::const_intrinsic("round"),
    prelude_detail::const_intrinsic("saturate"),
    prelude_detail::const_intrinsic("sign"),
    prelude_detail::const_intrinsic("sin"),
    prelude_detail::const_intrinsic("sinh"),
    prelude_detail::const_intrinsic("smoothstep"),
    prelude_detail::const_intrinsic("sqrt"),
    prelude_detail::const_intrinsic("step"),
    prelude_detail::const_intrinsic("tan"),
    prelude_detail::const_intrinsic("tanh"),
    prelude_detail::const_intrinsic("transpose"),
    prelude_detail::const_intrinsic("trunc"),
    // derivative
    prelude_detail::must_use_intrinsic("dpdx"),
    prelude_detail::must_use_intrinsic("dpdxCoarse"),
    prelude_detail::must_use_intrinsic("dpdxFine"),
    prelude_detail::must_use_intrinsic("dpdy"),
    prelude_detail::must_use_intrinsic("dpdyCoarse"),
    prelude_detail::must_use_intrinsic("dpdyFine"),
    prelude_detail::must_use_intrinsic("fwidth"),
    prelude_detail::must_use_intrinsic("fwidthCoarse"),
    prelude_detail::must_use_intrinsic("fwidthFine"),
    // texture
    prelude_detail::must_use_intrinsic("textureDimensions"),
    prelude_detail::must_use_intrinsic("textureGather"),
    prelude_detail::must_use_intrinsic("textureGatherCompare"),
    prelude_detail::must_use_intrinsic("textureLoad"),
    prelude_detail::must_use_intrinsic("textureNumLayers"),
    prelude_detail::must_use_intrinsic("textureNumLevels"),
    prelude_detail::must_use_intrinsic("textureNumSamples"),
    prelude_detail::must_use_intrinsic("textureSample"),
    prelude_detail::must_use_intrinsic("textureSampleBias"),
    prelude_detail::must_use_intrinsic("textureSampleCompare"),
    prelude_detail::must_use_intrinsic("textureSampleCompareLevel"),
    prelude_detail::must_use_intrinsic("textureSampleGrad"),
    prelude_detail::must_use_intrinsic("textureSampleLevel"),
    prelude_detail::must_use_intrinsic("textureSampleBaseClampToEdge"),
    prelude_detail::intrinsic("textureStore"),
    // atomic
    prelude_detail::intrinsic("atomicLoad"),
    prelude_detail::intrinsic("atomicStore"),
    prelude_detail::intrinsic("atomicAdd"),
    prelude_detail::intrinsic("atomicSub"),
    prelude_detail::intrinsic("atomicMax"),
    prelude_detail::intrinsic("atomicMin"),
    prelude_detail::intrinsic("atomicAnd"),
    prelude_detail::intrinsic("atomicOr"),
    prelude_detail::intrinsic("atomicXor"),
    prelude_detail::intrinsic("atomicExchange"),
    prelude_detail::intrinsic("atomicCompareExchangeWeak"),
    // packing
    prelude_detail::const_intrinsic("pack4x8snorm"),
    prelude_detail::const_intrinsic("pack4x8unorm"),
    prelude_detail::const_intrinsic("pack4xI8"),
    prelude_detail::const_intrinsic("pack4xU8"),
    prelude_detail::const_intrinsic("pack4xI8Clamp"),
    prelude_detail::const_intrinsic("pack4xU8Clamp"),
    prelude_detail::const_intrinsic("pack2x16snorm"),
    prelude_detail::const_intrinsic("pack2x16unorm"),
    prelude_detail::const_intrinsic("pack2x16float"),
    prelude_detail::const_intrinsic("unpack4x8snorm"),
    prelude_detail::const_intrinsic("unpack4x8unorm"),
    prelude_detail::const_intrinsic("unpack4xI8"),
    prelude_detail::const_intrinsic("unpack4xU8"),
    prelude_detail::const_intrinsic("unpack2x16snorm"),
    prelude_detail::const_intrinsic("unpack2x16unorm"),
    prelude_detail::const_intrinsic("unpack2x16float"),
    // synchronization
    prelude_detail::intrinsic("storageBarrier"),
    prelude_detail::intrinsic("textureBarrier"),
    prelude_detail::intrinsic("workgroupBarrier"),
    prelude_detail::must_use_intrinsic("workgroupUniformLoad"),
    // subgroup
    prelude_detail::must_use_intrinsic("subgroupAdd", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupExclusiveAdd", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupInclusiveAdd", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupAll", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupAnd", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupAny", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupBallot", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupBroadcast", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupBroadcastFirst", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupElect", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupMax", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupMin", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupMul", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupExclusiveMul", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupInclusiveMul", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupOr", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupShuffle", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupShuffleDown", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupShuffleUp", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupShuffleXor", "subgroups"),
    prelude_detail::must_use_intrinsic("subgroupXor", "subgroups"),
    // quad
    prelude_detail::must_use_intrinsic("quadBroadcast", "subgroups"),
    prelude_detail::must_use_intrinsic("quadSwapDiagonal", "subgroups"),
    prelude_detail::must_use_intrinsic("quadSwapX", "subgroups"),
    prelude_detail::must_use_intrinsic("quadSwapY", "subgroups"),
    // these are defined in naga/src/front/wgsl/lower/mod.rs, function call.
    prelude_detail::intrinsic("rayQueryInitialize", "naga"),
    {.name = "rayQueryProceed",
		 .return_ty_name = "bool",
		 .is_const = false,
		 .must_use = false,
		 .is_intrinsic = true,
		 .extension = "naga"},
    prelude_detail::intrinsic("rayQueryGenerateIntersection", "naga"),
    prelude_detail::intrinsic("rayQueryConfirmIntersection", "naga"),
    prelude_detail::intrinsic("rayQueryTerminate", "naga"),
    {.name = "rayQueryGetCommittedIntersection",
		 .return_ty_name = "RayIntersection",
		 .is_const = false,
		 .must_use = false,
		 .is_intrinsic = true,
		 .extension = "naga"},
    {.name = "rayQueryGetCandidateIntersection",
		 .return_ty_name = "RayIntersection",
		 .is_const = false,
		 .must_use = false,
		 .is_intrinsic = true,
		 .extension = "naga"},
    {.name = "getCommittedHitVertexPositions",
		 .return_ty_name = "array<vec3<f32>, 3>",
		 .is_const = false,
		 .must_use = false,
		 .is_intrinsic = true,
		 .extension = "naga"},
    {.name = "getCandidateHitVertexPositions",
		 .return_ty_name = "array<vec3<f32>, 3>",
		 .is_const = false,
		 .must_use = false,
		 .is_intrinsic = true,
		 .extension = "naga"},
    // Naga ray tracing pipeline extension
    prelude_detail::intrinsic("traceRay", "naga"),
}};

/// All prelude structs, in `prelude.wesl` source order.
inline constexpr std::array<PreludeStruct, 27> k_prelude_structs = {{
    {.name = "__frexp_result_f32", .members = k_members_frexp_result_f32},
    {.name = "__frexp_result_f16", .members = k_members_frexp_result_f16},
    {.name = "__frexp_result_abstract",
		 .members = k_members_frexp_result_abstract},
    {.name = "__frexp_result_vec2_f32",
		 .members = k_members_frexp_result_vec2_f32},
    {.name = "__frexp_result_vec3_f32",
		 .members = k_members_frexp_result_vec3_f32},
    {.name = "__frexp_result_vec4_f32",
		 .members = k_members_frexp_result_vec4_f32},
    {.name = "__frexp_result_vec2_f16",
		 .members = k_members_frexp_result_vec2_f16,
		 .extension = "f16"},
    {.name = "__frexp_result_vec3_f16",
		 .members = k_members_frexp_result_vec3_f16,
		 .extension = "f16"},
    {.name = "__frexp_result_vec4_f16",
		 .members = k_members_frexp_result_vec4_f16,
		 .extension = "f16"},
    {.name = "__frexp_result_vec2_abstract",
		 .members = k_members_frexp_result_vec2_abstract},
    {.name = "__frexp_result_vec3_abstract",
		 .members = k_members_frexp_result_vec3_abstract},
    {.name = "__frexp_result_vec4_abstract",
		 .members = k_members_frexp_result_vec4_abstract},
    {.name = "__modf_result_f32", .members = k_members_modf_result_f32},
    {.name = "__modf_result_f16", .members = k_members_modf_result_f16},
    {.name = "__modf_result_abstract",
		 .members = k_members_modf_result_abstract},
    {.name = "__modf_result_vec2_f32",
		 .members = k_members_modf_result_vec2_f32},
    {.name = "__modf_result_vec3_f32",
		 .members = k_members_modf_result_vec3_f32},
    {.name = "__modf_result_vec4_f32",
		 .members = k_members_modf_result_vec4_f32},
    {.name = "__modf_result_vec2_f16",
		 .members = k_members_modf_result_vec2_f16,
		 .extension = "f16"},
    {.name = "__modf_result_vec3_f16",
		 .members = k_members_modf_result_vec3_f16,
		 .extension = "f16"},
    {.name = "__modf_result_vec4_f16",
		 .members = k_members_modf_result_vec4_f16,
		 .extension = "f16"},
    {.name = "__modf_result_vec2_abstract",
		 .members = k_members_modf_result_vec2_abstract},
    {.name = "__modf_result_vec3_abstract",
		 .members = k_members_modf_result_vec3_abstract},
    {.name = "__modf_result_vec4_abstract",
		 .members = k_members_modf_result_vec4_abstract},
    {.name = "__atomic_compare_exchange_result",
		 .members = k_members_atomic_compare_exchange_result,
		 .generic_params = "T"},
    {.name = "RayDesc", .members = k_members_RayDesc, .extension = "naga"},
    {.name = "RayIntersection",
		 .members = k_members_RayIntersection,
		 .extension = "naga"},
}};

/// All prelude type aliases, in `prelude.wesl` source order.
inline constexpr std::array<PreludeAlias, 30> k_prelude_aliases = {{
    {.name = "vec2i", .ty_name = "vec2<i32>"},
    {.name = "vec3i", .ty_name = "vec3<i32>"},
    {.name = "vec4i", .ty_name = "vec4<i32>"},
    {.name = "vec2u", .ty_name = "vec2<u32>"},
    {.name = "vec3u", .ty_name = "vec3<u32>"},
    {.name = "vec4u", .ty_name = "vec4<u32>"},
    {.name = "vec2f", .ty_name = "vec2<f32>"},
    {.name = "vec3f", .ty_name = "vec3<f32>"},
    {.name = "vec4f", .ty_name = "vec4<f32>"},
    {.name = "vec2h", .ty_name = "vec2<f16>", .extension = "f16"},
    {.name = "vec3h", .ty_name = "vec3<f16>", .extension = "f16"},
    {.name = "vec4h", .ty_name = "vec4<f16>", .extension = "f16"},
    {.name = "mat2x2f", .ty_name = "mat2x2<f32>"},
    {.name = "mat2x3f", .ty_name = "mat2x3<f32>"},
    {.name = "mat2x4f", .ty_name = "mat2x4<f32>"},
    {.name = "mat3x2f", .ty_name = "mat3x2<f32>"},
    {.name = "mat3x3f", .ty_name = "mat3x3<f32>"},
    {.name = "mat3x4f", .ty_name = "mat3x4<f32>"},
    {.name = "mat4x2f", .ty_name = "mat4x2<f32>"},
    {.name = "mat4x3f", .ty_name = "mat4x3<f32>"},
    {.name = "mat4x4f", .ty_name = "mat4x4<f32>"},
    {.name = "mat2x2h", .ty_name = "mat2x2<f16>", .extension = "f16"},
    {.name = "mat2x3h", .ty_name = "mat2x3<f16>", .extension = "f16"},
    {.name = "mat2x4h", .ty_name = "mat2x4<f16>", .extension = "f16"},
    {.name = "mat3x2h", .ty_name = "mat3x2<f16>", .extension = "f16"},
    {.name = "mat3x3h", .ty_name = "mat3x3<f16>", .extension = "f16"},
    {.name = "mat3x4h", .ty_name = "mat3x4<f16>", .extension = "f16"},
    {.name = "mat4x2h", .ty_name = "mat4x2<f16>", .extension = "f16"},
    {.name = "mat4x3h", .ty_name = "mat4x3<f16>", .extension = "f16"},
    {.name = "mat4x4h", .ty_name = "mat4x4<f16>", .extension = "f16"},
}};

/// All prelude `const` declarations, in `prelude.wesl` source order.
inline constexpr std::array<PreludeConst, 15> k_prelude_consts = {{
    {.name = "RAY_FLAG_NONE", .value = "0x0", .extension = "naga"},
    {.name = "RAY_FLAG_FORCE_OPAQUE", .value = "0x1", .extension = "naga"},
    {.name = "RAY_FLAG_FORCE_NO_OPAQUE", .value = "0x2", .extension = "naga"},
    {.name = "RAY_FLAG_TERMINATE_ON_FIRST_HIT",
		 .value = "0x4",
		 .extension = "naga"},
    {.name = "RAY_FLAG_SKIP_CLOSEST_HIT_SHADER",
		 .value = "0x8",
		 .extension = "naga"},
    {.name = "RAY_FLAG_CULL_BACK_FACING", .value = "0x10", .extension = "naga"},
    {.name = "RAY_FLAG_CULL_FRONT_FACING",
		 .value = "0x20",
		 .extension = "naga"},
    {.name = "RAY_FLAG_CULL_OPAQUE", .value = "0x40", .extension = "naga"},
    {.name = "RAY_FLAG_CULL_NO_OPAQUE", .value = "0x80", .extension = "naga"},
    {.name = "RAY_FLAG_SKIP_TRIANGLES", .value = "0x100", .extension = "naga"},
    {.name = "RAY_FLAG_SKIP_AABBS", .value = "0x200", .extension = "naga"},
    {.name = "RAY_QUERY_INTERSECTION_NONE", .value = "0", .extension = "naga"},
    {.name = "RAY_QUERY_INTERSECTION_TRIANGLE",
		 .value = "1",
		 .extension = "naga"},
    {.name = "RAY_QUERY_INTERSECTION_GENERATED",
		 .value = "2",
		 .extension = "naga"},
    {.name = "RAY_QUERY_INTERSECTION_AABB", .value = "3", .extension = "naga"},
}};
// NOLINTEND(readability-trailing-comma)

/// A prelude declaration found by name.
struct PreludeDecl {
	enum class Kind : std::uint8_t { Function, Struct, Alias, Const };

	Kind kind = Kind::Function;
	/// Exactly one of the pointers below is set, according to `kind`.
	PreludeFn const *function = nullptr;
	PreludeStruct const *struct_type = nullptr;
	PreludeAlias const *alias = nullptr;
	PreludeConst const *constant = nullptr;

	[[nodiscard]] auto name() const -> std::string_view;
	/// "function" | "struct" | "type alias" | "const", for diagnostics.
	[[nodiscard]] auto kind_name() const -> std::string_view;
};

namespace prelude_detail {

/// The name -> prelude entry map, built on first use.
[[nodiscard]] inline auto lookup_map()
    -> std::unordered_map<std::string_view, PreludeDecl> const & {
	static std::unordered_map<std::string_view, PreludeDecl> const map =
	    [] -> std::unordered_map<std::string_view, PreludeDecl> {
		using Kind = PreludeDecl::Kind;
		auto out = std::unordered_map<std::string_view, PreludeDecl>{};
		out.reserve(k_prelude_functions.size() + k_prelude_structs.size() +
		            k_prelude_aliases.size() + k_prelude_consts.size());
		for (PreludeFn const &fn : k_prelude_functions) {
			PreludeDecl const entry{.kind = Kind::Function, .function = &fn};
			out.insert_or_assign(fn.name, entry);
		}
		for (PreludeStruct const &strct : k_prelude_structs) {
			PreludeDecl const entry{.kind = Kind::Struct, .struct_type = &strct};
			out.insert_or_assign(strct.name, entry);
		}
		for (PreludeAlias const &alias : k_prelude_aliases) {
			PreludeDecl const entry{.kind = Kind::Alias, .alias = &alias};
			out.insert_or_assign(alias.name, entry);
		}
		for (PreludeConst const &constant : k_prelude_consts) {
			PreludeDecl const entry{.kind = Kind::Const, .constant = &constant};
			out.insert_or_assign(constant.name, entry);
		}
		return out;
	}();
	return map;
}

/// The lazily materialized alias targets of `k_prelude_aliases`, in the same
/// order (`vec2<i32>` for `vec2i`, ...).
///
/// Rust parses `eval/prelude.wesl` once and runs `pass::retarget_idents` on it,
/// so every prelude alias owns a real `TypeExpression`. This port keeps the
/// prelude as a table and materializes only the alias targets, on first use,
/// with the WESL expression parser; nothing is parsed at startup.
[[nodiscard]] inline auto alias_type_expressions()
    -> std::vector<TypeExpression> const & {
	static std::vector<TypeExpression> const expressions =
	    [] -> std::vector<TypeExpression> {
		std::vector<TypeExpression> out;
		out.reserve(k_prelude_aliases.size());
		for (PreludeAlias const &alias : k_prelude_aliases) {
			auto const parsed = parse_expression(alias.ty_name);
			if (parsed.has_value()) {
				if (auto const *ty = std::get_if<TypeExpression>(&parsed->node_ref())) {
					out.push_back(*ty);
					continue;
				}
			}
			// Not reachable for the transcribed table (every alias target is a
			// type expression); keep the vector indexable and let
			// `prelude_alias_ty` report the entry as missing.
			out.emplace_back();
		}
		return out;
	}();
	return expressions;
}

}  // namespace prelude_detail

/// The name of a prelude entry.
inline auto PreludeDecl::name() const -> std::string_view {
	switch (kind) {
		case Kind::Function:
			return function != nullptr ? function->name : std::string_view{};
		case Kind::Struct:
			return struct_type != nullptr ? struct_type->name : std::string_view{};
		case Kind::Alias:
			return alias != nullptr ? alias->name : std::string_view{};
		case Kind::Const:
			return constant != nullptr ? constant->name : std::string_view{};
	}
	return {};
}

inline auto PreludeDecl::kind_name() const -> std::string_view {
	switch (kind) {
		case Kind::Function:
			return "function";
		case Kind::Struct:
			return "struct";
		case Kind::Alias:
			return "type alias";
		case Kind::Const:
			return "const";
	}
	return "";
}

/// Look a prelude declaration up by name (Rust `PRELUDE` + `SyntaxUtil::decl`).
[[nodiscard]] inline auto prelude_decl(std::string_view name)
    -> std::optional<PreludeDecl> {
	auto const &map = prelude_detail::lookup_map();
	auto const it = map.find(name);
	if (it == map.end()) {
		return std::nullopt;
	}
	return it->second;
}

/// The prelude function `name`, or `nullptr`.
[[nodiscard]] inline auto prelude_function(std::string_view name)
    -> PreludeFn const * {
	auto const decl = prelude_decl(name);
	if (!decl.has_value() || decl->kind != PreludeDecl::Kind::Function) {
		return nullptr;
	}
	return decl->function;
}

/// The prelude struct `name`, or `nullptr`.
[[nodiscard]] inline auto prelude_struct(std::string_view name)
    -> PreludeStruct const * {
	auto const decl = prelude_decl(name);
	if (!decl.has_value() || decl->kind != PreludeDecl::Kind::Struct) {
		return nullptr;
	}
	return decl->struct_type;
}

/// The prelude alias `name`, or `nullptr`.
[[nodiscard]] inline auto prelude_alias(std::string_view name)
    -> PreludeAlias const * {
	auto const decl = prelude_decl(name);
	if (!decl.has_value() || decl->kind != PreludeDecl::Kind::Alias) {
		return nullptr;
	}
	return decl->alias;
}

/// The prelude `const` declaration `name`, or `nullptr`.
[[nodiscard]] inline auto prelude_const(std::string_view name)
    -> PreludeConst const * {
	auto const decl = prelude_decl(name);
	if (!decl.has_value() || decl->kind != PreludeDecl::Kind::Const) {
		return nullptr;
	}
	return decl->constant;
}

/// The aliased type of the prelude alias `name`, e.g. `vec2<i32>` for `vec2i`;
/// `nullptr` if `name` is not a prelude alias.
[[nodiscard]] inline auto prelude_alias_ty(std::string_view name)
    -> TypeExpression const * {
	for (std::size_t i = 0; i < k_prelude_aliases.size(); ++i) {
		if (k_prelude_aliases.at(i).name != name) {
			continue;
		}
		auto const &expressions = prelude_detail::alias_type_expressions();
		if (i >= expressions.size() || expressions.at(i).ident.ptr == nullptr) {
			return nullptr;
		}
		return &expressions.at(i);
	}
	return nullptr;
}

// -----------------------
// 6. Context
// -----------------------

class Context;

/// How an attribute argument expression is evaluated
/// (`expr.eval_value(ctx)` in Rust).
///
/// `eval/attrs.rs` calls into the `Eval` trait, which lives in `eval.rs`. This
/// header sits below the evaluator, so the evaluator is injected instead:
/// `Context::eval_expr` forwards to this hook, which defaults to the
/// literal-folding `eval_literal_expr` below. Install the full const evaluator
/// with `Context::set_expr_evaluator(&eval_value)` (free functions with this
/// exact signature plug in directly).
using ExprEvaluator =
    std::expected<Instance, Error> (*)(ExpressionNode const &expr,
		                                   Context &ctx);

/// Fold an attribute argument expression without the full const evaluator.
///
/// Handles the const-expression shapes that attribute arguments actually use
/// in practice: literals (`@group(0)`, `@align(4)`, `@size(16)`), parentheses
/// and unary `-` (`@group(-1)`, which must yield
/// `EvalError::NegativeAttr`). Anything else reports
/// `EvalError::Todo` ("not implemented: `<expr>`"), which is what the Rust
/// evaluator reports for genuinely unimplemented forms.
[[nodiscard]] inline auto eval_literal_expr(ExpressionNode const &expr,
                                            Context &ctx)
    -> std::expected<Instance, Error>;

/// The interpreter state (Rust `Context`, `eval/mod.rs`).
///
/// Unlike Rust's `pub(crate)` fields, the state is reached through accessors;
/// the mutable ones return references so the evaluator can push/pop scopes.
class Context {
 public:
	/// Resource bindings, keyed by `(@group, @binding)`.
	using Resources =
	    std::map<std::pair<std::uint32_t, std::uint32_t>, RefInstance>;
	/// Pipeline-overridable values, keyed by name.
	using Overrides = std::map<std::string, Instance, std::less<>>;
	/// The error context returned by `err_ctx()`.
	struct ErrCtx {
		std::optional<std::string_view> decl;
		std::optional<Span> span;
	};

	/// Create a context for `source` with an empty root scope, no resource
	/// bindings, no overrides, `ScopeKind::Function` and `ShaderStage::Const`
	/// (Rust `Context::new`).
	explicit Context(TranslationUnit const &source) : source_(&source) { }

	/// The translation unit being evaluated.
	[[nodiscard]] auto source() const -> TranslationUnit const & {
		return *source_;
	}

	// -- scope --

	[[nodiscard]] auto scope() -> Scope<Instance> & { return scope_; }
	[[nodiscard]] auto scope() const -> Scope<Instance> const & { return scope_; }

	// -- scope kind --

	[[nodiscard]] auto kind() const -> ScopeKind { return kind_; }
	void set_kind(ScopeKind kind) { kind_ = kind; }

	// -- shader stage --

	[[nodiscard]] auto stage() const -> ShaderStage { return stage_; }
	/// Set the current stage (Rust `Context::set_stage`).
	void set_stage(ShaderStage stage) { stage_ = stage; }

	/// The expression evaluator used for attribute arguments. See
	/// [`ExprEvaluator`].
	[[nodiscard]] auto expr_evaluator() const -> ExprEvaluator {
		return expr_evaluator_;
	}
	/// Install the expression evaluator used by `eval_expr`
	/// (`Eval::eval_value` in `eval.rs`).
	void set_expr_evaluator(ExprEvaluator evaluator) {
		expr_evaluator_ = evaluator;
	}
	/// Evaluate an attribute argument expression with the installed evaluator.
	[[nodiscard]] auto eval_expr(ExpressionNode const &expr)
	    -> std::expected<Instance, Error> {
		if (expr_evaluator_ == nullptr) {
			return std::unexpected(error_todo(to_string(expr)));
		}
		return expr_evaluator_(expr, *this);
	}

	// -- resources --

	[[nodiscard]] auto resources() -> Resources & { return resources_; }
	[[nodiscard]] auto resources() const -> Resources const & {
		return resources_;
	}

	/// Bind a resource to `@group(group) @binding(binding)` (Rust
	/// `Context::add_binding`).
	void add_binding(std::uint32_t group,
	                 std::uint32_t binding,
	                 RefInstance inst) {
		resources_.insert_or_assign({group, binding}, std::move(inst));
	}

	/// Bind every `((group, binding), instance)` of a range (Rust
	/// `Context::add_bindings`).
	template <typename Range>
	  requires requires(Range const &range) {
		  std::begin(range);
		  std::end(range);
	  }
	void add_bindings(Range const &bindings) {
		for (auto const &[key, inst] : bindings) {
			add_binding(key.first, key.second, inst);
		}
	}

	/// The resource bound to `@group(group) @binding(binding)`, or `nullptr`
	/// (Rust `Context::resource`).
	[[nodiscard]] auto resource(std::uint32_t group, std::uint32_t binding) const
	    -> RefInstance const * {
		auto const it = resources_.find({group, binding});
		return it == resources_.end() ? nullptr : &it->second;
	}

	// -- overrides --

	[[nodiscard]] auto overrides() -> Overrides & { return overrides_; }
	[[nodiscard]] auto overrides() const -> Overrides const & {
		return overrides_;
	}

	/// Add the `(name, value)` pairs of a range as overridable values (Rust
	/// `Context::add_overrides`).
	template <typename Range>
	  requires requires(Range const &range) {
		  std::begin(range);
		  std::end(range);
	  }
	void add_overrides(Range const &overrides) {
		for (auto const &[name, inst] : overrides) {
			add_overridable(std::string(name), inst);
		}
	}

	/// Add one pipeline-overridable value (Rust `Context::add_overridable`).
	void add_overridable(std::string name, Instance inst) {
		overrides_.insert_or_assign(std::move(name), std::move(inst));
	}

	/// The value bound to the override `name`, or `nullptr` (Rust
	/// `Context::overridable`).
	[[nodiscard]] auto overridable(std::string_view name) const
	    -> Instance const * {
		auto const it = overrides_.find(name);
		return it == overrides_.end() ? nullptr : &it->second;
	}

	// -- error context --

	/// Record the declaration an error came from. The first write wins (Rust
	/// `Context::set_err_decl_ctx`).
	void set_err_decl_ctx(std::string decl) {
		if (!err_decl_.has_value()) {
			err_decl_ = std::move(decl);
		}
	}

	/// Record the span an error came from. The first write wins (Rust
	/// `Context::set_err_span_ctx`).
	void set_err_span_ctx(Span span) {
		if (!err_span_.has_value()) {
			err_span_ = span;
		}
	}

	/// The recorded declaration name, or `nullopt`.
	[[nodiscard]] auto err_decl() const -> std::optional<std::string_view> {
		if (!err_decl_.has_value()) {
			return std::nullopt;
		}
		return std::string_view(*err_decl_);
	}

	/// The recorded span, or `nullopt`.
	[[nodiscard]] auto err_span() const -> std::optional<Span> {
		return err_span_;
	}

	/// Both error context fields (Rust `Context::err_ctx`).
	[[nodiscard]] auto err_ctx() const -> ErrCtx {
		return ErrCtx{.decl = err_decl(), .span = err_span_};
	}

 private:
	TranslationUnit const *source_;
	Scope<Instance> scope_;
	Resources resources_;
	Overrides overrides_;
	ScopeKind kind_ = ScopeKind::Function;
	ShaderStage stage_ = ShaderStage::Const;
	std::optional<std::string> err_decl_;
	std::optional<Span> err_span_;
	ExprEvaluator expr_evaluator_ = &eval_literal_expr;
};

// -----------------------
// 7. Stage guard
// -----------------------

/// Set the current stage for the lifetime of the guard and restore the
/// previous stage afterwards (Rust's `with_stage!` macro, `eval/exec.rs`).
class StageGuard {
 public:
	StageGuard(Context &ctx, ShaderStage stage)
	    : ctx_(&ctx), previous_(ctx.stage()) {
		ctx.set_stage(stage);
	}

	~StageGuard() { ctx_->set_stage(previous_); }

	StageGuard(StageGuard const &) = delete;
	auto operator=(StageGuard const &) -> StageGuard & = delete;
	StageGuard(StageGuard &&) = delete;
	auto operator=(StageGuard &&) -> StageGuard & = delete;

	/// The stage that was current when the guard was created.
	[[nodiscard]] auto previous() const -> ShaderStage { return previous_; }

 private:
	Context *ctx_;
	ShaderStage previous_;
};

/// Run `fn` with the current stage set to `stage`, restoring the previous
/// stage afterwards even if `fn` throws.
template <typename Fn>
auto with_stage(Context &ctx, ShaderStage stage, Fn &&fn)
    -> std::invoke_result_t<Fn> {
	auto const guard = StageGuard(ctx, stage);
	return std::forward<Fn>(fn)();
}

// -----------------------
// 8. Syntax lookup
// -----------------------

/// A declaration reference: either a user declaration of the translation unit
/// or an entry of the built-in prelude.
///
/// Rust's `SyntaxUtil::decl` returns `Option<&GlobalDeclaration>` because the
/// prelude is a parsed `TranslationUnit`; here the prelude is a table, so a
/// reference is a variant over the two sources. The `as_*` accessors return
/// `nullptr` unless the reference has that kind, which replaces the Rust
/// pattern `match decl(name) { Some(GlobalDeclaration::Function(f)) => ..., _
/// }`.
class DeclRef {
 public:
	using Node = std::variant<GlobalDeclaration const *,
	                          PreludeFn const *,
	                          PreludeStruct const *,
	                          PreludeAlias const *,
	                          PreludeConst const *>;

	/// The looked-up name.
	std::string_view name;
	/// The referenced node.
	Node node;

	/// Whether this is a user declaration of the translation unit.
	[[nodiscard]] auto is_user() const -> bool {
		return std::holds_alternative<GlobalDeclaration const *>(node);
	}

	/// The user declaration, or `nullptr` for a prelude entry.
	[[nodiscard]] auto as_global() const -> GlobalDeclaration const * {
		auto const *p = std::get_if<GlobalDeclaration const *>(&node);
		return p == nullptr ? nullptr : *p;
	}

	/// The user `Declaration` (`const`/`override`/`let`/`var`), or `nullptr`.
	[[nodiscard]] auto as_declaration() const -> Declaration const * {
		auto const *global = as_global();
		return global == nullptr ? nullptr : std::get_if<Declaration>(global);
	}

	/// The user `TypeAlias`, or `nullptr`.
	[[nodiscard]] auto as_alias() const -> TypeAlias const * {
		auto const *global = as_global();
		return global == nullptr ? nullptr : std::get_if<TypeAlias>(global);
	}

	/// The user `Struct`, or `nullptr`.
	[[nodiscard]] auto as_struct() const -> Struct const * {
		auto const *global = as_global();
		return global == nullptr ? nullptr : std::get_if<Struct>(global);
	}

	/// The user `Function`, or `nullptr`.
	[[nodiscard]] auto as_function() const -> Function const * {
		auto const *global = as_global();
		return global == nullptr ? nullptr : std::get_if<Function>(global);
	}

	/// The prelude function, or `nullptr`.
	[[nodiscard]] auto prelude_function() const -> PreludeFn const * {
		auto const *p = std::get_if<PreludeFn const *>(&node);
		return p == nullptr ? nullptr : *p;
	}

	/// The prelude struct, or `nullptr`.
	[[nodiscard]] auto prelude_struct() const -> PreludeStruct const * {
		auto const *p = std::get_if<PreludeStruct const *>(&node);
		return p == nullptr ? nullptr : *p;
	}

	/// The prelude alias, or `nullptr`.
	[[nodiscard]] auto prelude_alias() const -> PreludeAlias const * {
		auto const *p = std::get_if<PreludeAlias const *>(&node);
		return p == nullptr ? nullptr : *p;
	}

	/// The prelude `const` declaration, or `nullptr`.
	[[nodiscard]] auto prelude_const() const -> PreludeConst const * {
		auto const *p = std::get_if<PreludeConst const *>(&node);
		return p == nullptr ? nullptr : *p;
	}

	/// The kind of declaration, e.g. "function" (for diagnostics).
	[[nodiscard]] auto kind_name() const -> std::string_view {
		if (auto const *global = as_global(); global != nullptr) {
			if (std::holds_alternative<Declaration>(*global)) {
				return "declaration";
			}
			if (std::holds_alternative<TypeAlias>(*global)) {
				return "type alias";
			}
			if (std::holds_alternative<Struct>(*global)) {
				return "struct";
			}
			if (std::holds_alternative<Function>(*global)) {
				return "function";
			}
			if (std::holds_alternative<ConstAssert>(*global)) {
				return "const_assert";
			}
			if (std::holds_alternative<CompoundGlobalDeclaration>(*global)) {
				return "compound declaration";
			}
			return "void";
		}
		if (auto const *fn = prelude_function(); fn != nullptr) {
			return "function";
		}
		if (prelude_struct() != nullptr) {
			return "struct";
		}
		if (prelude_alias() != nullptr) {
			return "type alias";
		}
		if (prelude_const() != nullptr) {
			return "const";
		}
		return "";
	}
};

namespace eval_context_detail {

/// The name of a global declaration, if it has one (`Void`, `const_assert` and
/// compound declarations do not).
[[nodiscard]] inline auto global_decl_name(GlobalDeclaration const &decl)
    -> std::optional<std::string_view> {
	if (auto const *d = std::get_if<Declaration>(&decl)) {
		return std::string_view(d->ident.name());
	}
	if (auto const *d = std::get_if<TypeAlias>(&decl)) {
		return std::string_view(d->ident.name());
	}
	if (auto const *d = std::get_if<Struct>(&decl)) {
		return std::string_view(d->ident.name());
	}
	if (auto const *d = std::get_if<Function>(&decl)) {
		return std::string_view(d->ident.name());
	}
	return std::nullopt;
}

/// Bound on the prelude alias chain walk; upstream WESL validation rejects
/// alias cycles before evaluation, so this only guards against malformed input
/// (Rust would recurse until the stack overflows).
inline constexpr std::size_t k_alias_resolve_depth = 64;

}  // namespace eval_context_detail

/// Find a global declaration of the translation unit by name, ignoring the
/// prelude (Rust `SyntaxUtil::user_decl`).
[[nodiscard]] inline auto user_decl(TranslationUnit const &tu,
                                    std::string_view name)
    -> GlobalDeclaration const * {
	for (GlobalDeclarationNode const &node : tu.global_declarations) {
		auto const decl_name =
		    eval_context_detail::global_decl_name(node.node_ref());
		if (decl_name.has_value() && *decl_name == name) {
			return &node.node_ref();
		}
	}
	return nullptr;
}

/// Find the span of a global declaration of the translation unit by name
/// (Rust `SyntaxUtil::user_decl_span`).
[[nodiscard]] inline auto user_decl_span(TranslationUnit const &tu,
                                         std::string_view name)
    -> std::optional<Span> {
	for (GlobalDeclarationNode const &node : tu.global_declarations) {
		auto const decl_name =
		    eval_context_detail::global_decl_name(node.node_ref());
		if (decl_name.has_value() && *decl_name == name) {
			return node.span;
		}
	}
	return std::nullopt;
}

/// Find a global declaration by name. Declarations of the translation unit are
/// searched first, so user declarations shadow the prelude (Rust
/// `SyntaxUtil::decl`).
[[nodiscard]] inline auto decl(TranslationUnit const &tu, std::string_view name)
    -> std::optional<DeclRef> {
	if (GlobalDeclaration const *user = user_decl(tu, name); user != nullptr) {
		return DeclRef{.name = name, .node = user};
	}
	auto const prelude = prelude_decl(name);
	if (!prelude.has_value()) {
		return std::nullopt;
	}
	switch (prelude->kind) {
		case PreludeDecl::Kind::Function:
			return DeclRef{.name = name, .node = prelude->function};
		case PreludeDecl::Kind::Struct:
			return DeclRef{.name = name, .node = prelude->struct_type};
		case PreludeDecl::Kind::Alias:
			return DeclRef{.name = name, .node = prelude->alias};
		case PreludeDecl::Kind::Const:
			return DeclRef{.name = name, .node = prelude->constant};
	}
	return std::nullopt;
}

/// Find a `const`/`override`/`let`/`var` declaration by name (Rust
/// `SyntaxUtil::decl_decl`).
///
/// The prelude only contributes `const` declarations (the `naga` ray-tracing
/// flags); they are table entries, so use `prelude_const()` to read them.
[[nodiscard]] inline auto decl_decl(TranslationUnit const &tu,
                                    std::string_view name)
    -> std::optional<DeclRef> {
	auto ref = decl(tu, name);
	if (!ref.has_value()) {
		return std::nullopt;
	}
	if (ref->as_declaration() != nullptr || ref->prelude_const() != nullptr) {
		return ref;
	}
	return std::nullopt;
}

/// Find a type alias by name (Rust `SyntaxUtil::decl_alias`).
[[nodiscard]] inline auto decl_alias(TranslationUnit const &tu,
                                     std::string_view name)
    -> std::optional<DeclRef> {
	auto ref = decl(tu, name);
	if (!ref.has_value()) {
		return std::nullopt;
	}
	if (ref->as_alias() != nullptr || ref->prelude_alias() != nullptr) {
		return ref;
	}
	return std::nullopt;
}

/// Find a struct declaration by name (Rust `SyntaxUtil::decl_struct`).
/// Resolve aliases with [`resolve_alias`] before calling this.
[[nodiscard]] inline auto decl_struct(TranslationUnit const &tu,
                                      std::string_view name)
    -> std::optional<DeclRef> {
	auto ref = decl(tu, name);
	if (!ref.has_value()) {
		return std::nullopt;
	}
	if (ref->as_struct() != nullptr || ref->prelude_struct() != nullptr) {
		return ref;
	}
	return std::nullopt;
}

/// Find a function declaration by name (Rust `SyntaxUtil::decl_function`).
[[nodiscard]] inline auto decl_function(TranslationUnit const &tu,
                                        std::string_view name)
    -> std::optional<DeclRef> {
	auto ref = decl(tu, name);
	if (!ref.has_value()) {
		return std::nullopt;
	}
	if (ref->as_function() != nullptr || ref->prelude_function() != nullptr) {
		return ref;
	}
	return std::nullopt;
}

/// Resolve the type an alias stands for (Rust `SyntaxUtil::resolve_alias`).
///
/// Alias chains are followed while the target has no template arguments, so
/// `alias a = b; alias b = vec3<i32>;` resolves `a` to `vec3<i32>` and a
/// dangling `alias a = b;` resolves to `b` itself, exactly like upstream.
/// Returns `nullptr` if `name` is not an alias.
[[nodiscard]] inline auto resolve_alias(TranslationUnit const &tu,
                                        std::string_view name)
    -> TypeExpression const * {
	TypeExpression const *last = nullptr;
	std::string_view current = name;
	for (std::size_t depth = 0;
	     depth < eval_context_detail::k_alias_resolve_depth; ++depth) {
		auto const ref = decl_alias(tu, current);
		if (!ref.has_value()) {
			return last;
		}
		TypeExpression const *target = nullptr;
		if (auto const *alias = ref->as_alias(); alias != nullptr) {
			target = &alias->ty;
		} else {
			target = prelude_alias_ty(current);
		}
		if (target == nullptr) {
			return last;
		}
		if (target->template_args.has_value()) {
			return target;
		}
		last = target;
		current = target->ident.name();
	}
	return last;
}

/// Resolve the aliases of a type expression (Rust `SyntaxUtil::resolve_ty`).
/// Never null: the expression itself is returned when it is not an alias.
[[nodiscard]] inline auto resolve_ty(TranslationUnit const &tu,
                                     TypeExpression const &ty)
    -> TypeExpression const * {
	if (auto const *resolved = resolve_alias(tu, ty.ident.name());
	    resolved != nullptr) {
		return resolved;
	}
	return &ty;
}

// -----------------------
// 9. Attribute evaluation
// -----------------------

namespace eval_context_detail {

/// Fold a literal expression into an instance.
[[nodiscard]] inline auto literal_instance(LiteralExpression const &lit)
    -> Instance {
	if (auto const *v = std::get_if<bool>(&lit)) {
		return LiteralInstance::boolean(*v);
	}
	if (auto const *v = std::get_if<std::int64_t>(&lit)) {
		return LiteralInstance::abstract_int(*v);
	}
	if (auto const *v = std::get_if<double>(&lit)) {
		return LiteralInstance::abstract_float(*v);
	}
	if (auto const *v = std::get_if<std::int32_t>(&lit)) {
		return LiteralInstance::i32(*v);
	}
	if (auto const *v = std::get_if<std::uint32_t>(&lit)) {
		return LiteralInstance::u32(*v);
	}
	if (auto const *v = std::get_if<float>(&lit)) {
		return LiteralInstance::f32(*v);
	}
	return LiteralInstance::half(f16::from_f32(std::get<F16Lit>(lit).value));
}

/// Apply WGSL unary `-` to a scalar instance.
[[nodiscard]] inline auto negate_instance(Instance const &inst)
    -> std::expected<Instance, Error> {
	auto const *lit = std::get_if<LiteralInstance>(&inst);
	if (lit == nullptr) {
		return std::unexpected(error_unary(UnaryOperator::Negation, inst.ty()));
	}
	if (auto const *v = std::get_if<std::int64_t>(lit)) {
		if (*v == std::numeric_limits<std::int64_t>::min()) {
			return std::unexpected(error_neg_overflow());
		}
		return LiteralInstance::abstract_int(-*v);
	}
	if (auto const *v = std::get_if<std::int32_t>(lit)) {
		if (*v == std::numeric_limits<std::int32_t>::min()) {
			return std::unexpected(error_neg_overflow());
		}
		return LiteralInstance::i32(-*v);
	}
	if (auto const *v = std::get_if<double>(lit)) {
		return LiteralInstance::abstract_float(-*v);
	}
	if (auto const *v = std::get_if<float>(lit)) {
		return LiteralInstance::f32(-*v);
	}
	if (auto const *v = std::get_if<f16>(lit)) {
		return LiteralInstance::half(f16::from_f32(-v->to_f32()));
	}
	// `u32` cannot be negated in WGSL and `bool` has no negation operator.
	return std::unexpected(error_unary(UnaryOperator::Negation, lit->ty()));
}

}  // namespace eval_context_detail

/// Definition of the default attribute-argument evaluator; see the
/// declaration above.
[[nodiscard]] inline auto eval_literal_expr(ExpressionNode const &expr,
                                            Context &ctx)
    -> std::expected<Instance, Error> {
	Expression const &node = expr.node_ref();
	if (auto const *lit = std::get_if<LiteralExpression>(&node)) {
		return eval_context_detail::literal_instance(*lit);
	}
	if (auto const *paren = std::get_if<ParenthesizedExpression>(&node)) {
		return eval_literal_expr(paren->expression, ctx);
	}
	if (auto const *unary = std::get_if<UnaryExpression>(&node)) {
		auto operand = eval_literal_expr(unary->operand, ctx);
		if (!operand.has_value()) {
			return operand;
		}
		switch (unary->operator_) {
			case UnaryOperator::Negation:
				return eval_context_detail::negate_instance(*operand);
			case UnaryOperator::LogicalNegation:
				if (auto const *v =
				        std::get_if<bool>(std::get_if<LiteralInstance>(&*operand))) {
					return LiteralInstance::boolean(!*v);
				}
				return std::unexpected(error_unary(unary->operator_, operand->ty()));
			case UnaryOperator::BitwiseComplement:
			case UnaryOperator::AddressOf:
			case UnaryOperator::Indirection:
				break;
		}
		return std::unexpected(error_unary(unary->operator_, operand->ty()));
	}
	return std::unexpected(error_todo(to_string(node)));
}

/// Evaluate an attribute argument that must be a positive integer (Rust
/// `eval/attrs.rs::eval_positive_integer`).
///
/// The expression is evaluated at `ShaderStage::Const`; `AbstractInt`, `I32`
/// and `U32` results are accepted, negative values raise
/// `EvalError::NegativeAttr` and any other type raises `EvalError::Type`.
[[nodiscard]] inline auto eval_positive_integer(ExpressionNode const &expr,
                                                Context &ctx)
    -> std::expected<std::uint32_t, Error> {
	auto inst = with_stage(ctx, ShaderStage::Const,
	                       [&ctx, &expr] -> std::expected<Instance, Error> {
		                       return ctx.eval_expr(expr);
	                       });
	if (!inst.has_value()) {
		return std::unexpected(inst.error());
	}
	std::int64_t integer = 0;
	auto const *lit = std::get_if<LiteralInstance>(&*inst);
	if (lit == nullptr) {
		return std::unexpected(error_type(Type::u32(), inst->ty()));
	}
	if (auto const *abstract_int = std::get_if<std::int64_t>(lit)) {
		integer = *abstract_int;
	} else if (auto const *i32 = std::get_if<std::int32_t>(lit)) {
		integer = *i32;
	} else if (auto const *u32 = std::get_if<std::uint32_t>(lit)) {
		integer = *u32;
	} else {
		return std::unexpected(error_type(Type::u32(), lit->ty()));
	}
	if (integer < 0) {
		return std::unexpected(error_negative_attr(integer));
	}
	return static_cast<std::uint32_t>(integer);
}

/// The value of a `@workgroup_size` attribute (Rust's
/// `(u32, Option<u32>, Option<u32>)`).
struct WorkgroupSize {
	std::uint32_t x = 0;
	std::optional<std::uint32_t> y;
	std::optional<std::uint32_t> z;
};

namespace eval_context_detail {

/// The first attribute of type `Attr` in `attrs`, or `nullptr`.
template <typename Attr>
[[nodiscard]] inline auto find_attr(Attributes const &attrs) -> Attr const * {
	for (AttributeNode const &attr : attrs) {
		if (auto const *found = std::get_if<Attr>(&attr.node_ref())) {
			return found;
		}
	}
	return nullptr;
}

}  // namespace eval_context_detail

/// Attribute evaluation over any syntax node (Rust trait `EvalAttrs`,
/// `eval/attrs.rs`).
///
/// The Rust trait has a blanket impl for every `SyntaxNode`; C++ has neither
/// blanket impls nor a common node base, so this is a view over the node's
/// attribute list. Construct it from the node itself (anything with an
/// `attributes` member), from a `Spanned<Node>`, or from an `Attributes`
/// vector:
///
/// ```cpp
/// auto size = EvalAttrs(struct_decl).attr_size(ctx);
/// auto size = EvalAttrs(struct_decl.attributes).attr_size(ctx);
/// ```
class EvalAttrs {
 public:
	explicit EvalAttrs(Attributes const &attributes)
	    : attributes_(&attributes) { }

	template <typename Node>
	  requires requires(Node const &node) { node.attributes; }
	explicit EvalAttrs(Node const &node) : attributes_(&node.attributes) { }

	template <typename T>
	  requires requires(T const &node) { node.attributes; }
	explicit EvalAttrs(Spanned<T> const &spanned)
	    : attributes_(&spanned.node_ref().attributes) { }

	[[nodiscard]] auto attributes() const -> Attributes const & {
		return *attributes_;
	}

	/// `@align(n)` (Rust `EvalAttrs::attr_align`).
	[[nodiscard]] auto attr_align(Context &ctx) const
	    -> std::expected<std::optional<std::uint32_t>, Error> {
		auto const *attr = eval_context_detail::find_attr<AlignAttr>(*attributes_);
		if (attr == nullptr) {
			return std::optional<std::uint32_t>{};
		}
		auto value = eval_positive_integer(attr->value, ctx);
		if (!value.has_value()) {
			return std::unexpected(value.error());
		}
		return std::optional<std::uint32_t>{*value};
	}

	/// `@group(g) @binding(b)`; both are required (Rust
	/// `EvalAttrs::attr_group_binding`).
	[[nodiscard]] auto attr_group_binding(Context &ctx) const
	    -> std::expected<std::pair<std::uint32_t, std::uint32_t>, Error> {
		auto const *group = eval_context_detail::find_attr<GroupAttr>(*attributes_);
		auto const *binding =
		    eval_context_detail::find_attr<BindingAttr>(*attributes_);
		if (group == nullptr || binding == nullptr) {
			return std::unexpected(error_missing_bind_attr());
		}
		auto group_value = eval_positive_integer(group->value, ctx);
		if (!group_value.has_value()) {
			return std::unexpected(group_value.error());
		}
		auto binding_value = eval_positive_integer(binding->value, ctx);
		if (!binding_value.has_value()) {
			return std::unexpected(binding_value.error());
		}
		return std::pair<std::uint32_t, std::uint32_t>{*group_value,
		                                               *binding_value};
	}

	/// `@size(n)` (Rust `EvalAttrs::attr_size`).
	[[nodiscard]] auto attr_size(Context &ctx) const
	    -> std::expected<std::optional<std::uint32_t>, Error> {
		auto const *attr = eval_context_detail::find_attr<SizeAttr>(*attributes_);
		if (attr == nullptr) {
			return std::optional<std::uint32_t>{};
		}
		auto value = eval_positive_integer(attr->value, ctx);
		if (!value.has_value()) {
			return std::unexpected(value.error());
		}
		return std::optional<std::uint32_t>{*value};
	}

	/// `@id(n)` (Rust `EvalAttrs::attr_id`).
	[[nodiscard]] auto attr_id(Context &ctx) const
	    -> std::expected<std::optional<std::uint32_t>, Error> {
		auto const *attr = eval_context_detail::find_attr<IdAttr>(*attributes_);
		if (attr == nullptr) {
			return std::optional<std::uint32_t>{};
		}
		auto value = eval_positive_integer(attr->value, ctx);
		if (!value.has_value()) {
			return std::unexpected(value.error());
		}
		return std::optional<std::uint32_t>{*value};
	}

	/// `@location(n)` (Rust `EvalAttrs::attr_location`).
	[[nodiscard]] auto attr_location(Context &ctx) const
	    -> std::expected<std::optional<std::uint32_t>, Error> {
		auto const *attr =
		    eval_context_detail::find_attr<LocationAttr>(*attributes_);
		if (attr == nullptr) {
			return std::optional<std::uint32_t>{};
		}
		auto value = eval_positive_integer(attr->value, ctx);
		if (!value.has_value()) {
			return std::unexpected(value.error());
		}
		return std::optional<std::uint32_t>{*value};
	}

	/// `@workgroup_size(x, y, z)`; the attribute is required (Rust
	/// `EvalAttrs::attr_workgroup_size`).
	[[nodiscard]] auto attr_workgroup_size(Context &ctx) const
	    -> std::expected<WorkgroupSize, Error> {
		auto const *attr =
		    eval_context_detail::find_attr<WorkgroupSizeAttribute>(*attributes_);
		if (attr == nullptr) {
			return std::unexpected(error_missing_workgroup_size());
		}
		auto x = eval_positive_integer(attr->x, ctx);
		if (!x.has_value()) {
			return std::unexpected(x.error());
		}
		WorkgroupSize size{.x = *x, .y = std::nullopt, .z = std::nullopt};
		if (attr->y.has_value()) {
			auto y = eval_positive_integer(*attr->y, ctx);
			if (!y.has_value()) {
				return std::unexpected(y.error());
			}
			size.y = *y;
		}
		if (attr->z.has_value()) {
			auto z = eval_positive_integer(*attr->z, ctx);
			if (!z.has_value()) {
				return std::unexpected(z.error());
			}
			size.z = *z;
		}
		return size;
	}

	/// `@blend_src(0|1)` (Rust `EvalAttrs::attr_blend_src`).
	[[nodiscard]] auto attr_blend_src(Context &ctx) const
	    -> std::expected<std::optional<bool>, Error> {
		auto const *attr =
		    eval_context_detail::find_attr<BlendSrcAttr>(*attributes_);
		if (attr == nullptr) {
			return std::optional<bool>{};
		}
		auto value = eval_positive_integer(attr->value, ctx);
		if (!value.has_value()) {
			return std::unexpected(value.error());
		}
		switch (*value) {
			case 0:
				return std::optional<bool>{false};
			case 1:
				return std::optional<bool>{true};
			default:
				return std::unexpected(error_invalid_blend_src(*value));
		}
	}

	/// The `@builtin(...)` value, if any (Rust `EvalAttrs::attr_builtin`).
	[[nodiscard]] auto attr_builtin() const -> std::optional<BuiltinValue> {
		auto const *attr =
		    eval_context_detail::find_attr<BuiltinValue>(*attributes_);
		if (attr == nullptr) {
			return std::nullopt;
		}
		return *attr;
	}

 private:
	Attributes const *attributes_;
};

// Free-function spellings of the trait methods, so that call sites read like
// the Rust `node.attr_*(ctx)`.

/// `@align(n)` of a node or of an attribute list; see `EvalAttrs::attr_align`.
template <typename Node>
[[nodiscard]] auto attr_align(Node const &node, Context &ctx)
    -> std::expected<std::optional<std::uint32_t>, Error> {
	return EvalAttrs(node).attr_align(ctx);
}

/// `@group(g) @binding(b)` of a node or of an attribute list; see
/// `EvalAttrs::attr_group_binding`.
template <typename Node>
[[nodiscard]] auto attr_group_binding(Node const &node, Context &ctx)
    -> std::expected<std::pair<std::uint32_t, std::uint32_t>, Error> {
	return EvalAttrs(node).attr_group_binding(ctx);
}

/// `@size(n)` of a node or of an attribute list; see `EvalAttrs::attr_size`.
template <typename Node>
[[nodiscard]] auto attr_size(Node const &node, Context &ctx)
    -> std::expected<std::optional<std::uint32_t>, Error> {
	return EvalAttrs(node).attr_size(ctx);
}

/// `@id(n)` of a node or of an attribute list; see `EvalAttrs::attr_id`.
template <typename Node>
[[nodiscard]] auto attr_id(Node const &node, Context &ctx)
    -> std::expected<std::optional<std::uint32_t>, Error> {
	return EvalAttrs(node).attr_id(ctx);
}

/// `@location(n)` of a node or of an attribute list; see
/// `EvalAttrs::attr_location`.
template <typename Node>
[[nodiscard]] auto attr_location(Node const &node, Context &ctx)
    -> std::expected<std::optional<std::uint32_t>, Error> {
	return EvalAttrs(node).attr_location(ctx);
}

/// `@workgroup_size(x, y, z)` of a node or of an attribute list; see
/// `EvalAttrs::attr_workgroup_size`.
template <typename Node>
[[nodiscard]] auto attr_workgroup_size(Node const &node, Context &ctx)
    -> std::expected<WorkgroupSize, Error> {
	return EvalAttrs(node).attr_workgroup_size(ctx);
}

/// `@blend_src(0|1)` of a node or of an attribute list; see
/// `EvalAttrs::attr_blend_src`.
template <typename Node>
[[nodiscard]] auto attr_blend_src(Node const &node, Context &ctx)
    -> std::expected<std::optional<bool>, Error> {
	return EvalAttrs(node).attr_blend_src(ctx);
}

/// `@builtin(...)` of a node or of an attribute list; see
/// `EvalAttrs::attr_builtin`.
template <typename Node>
[[nodiscard]] auto attr_builtin(Node const &node)
    -> std::optional<BuiltinValue> {
	return EvalAttrs(node).attr_builtin();
}

}  // namespace wesl
