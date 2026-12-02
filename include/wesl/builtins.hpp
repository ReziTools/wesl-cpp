// Built-in functions, constructors and operators of the WESL value layer.
//
// Ported from wgsl-rs
// `crates/wgsl-types/src/builtin/{mod.rs, ops.rs, ctor.rs, call.rs}`
// (only the non-texture, non-sampler, non-derivative parts) plus the type
// templates of `crates/wgsl-types/src/tplt.rs` that those modules use.
//
// Layout of this header:
//   1. `ShaderStage`        - the shader creation/execution stage.
//   2. errors               - `Error` builders with the exact wgsl-types
//                             `Display` messages.
//   3. `Enumerant`, `TpltParam`, `CallSignature` - template arguments and the
//                             call signature used in `Error::Signature`.
//   4. type templates       - `array`/`vec`/`mat`/`ptr`/`atomic`/`bitcast`
//                             template parsers.
//   5. numeric helpers      - checked/wrapping integer arithmetic, `f16`
//                             arithmetic and saturating float-to-int casts.
//   6. `Compwise` helpers   - component-wise application on `vec`/`mat`.
//   7. operators            - `op_*` for `LiteralInstance`, `VecInstance`,
//                             `MatInstance` and `Instance`.
//   8. constructors         - `ctor::*`, `is_ctor`, `struct_ctor`,
//                             `typecheck_struct_ctor`, `type_ctor`,
//                             `call_ctor`.
//   9. builtin functions    - `call::*`, `call_builtin_fn`, `call_unary_op`,
//                             `call_binary_op`, `builtin_type`.
//
// Notes on the port:
// * Rust's inherent methods (`LiteralInstance::op_add`, `VecInstance::dot`,
//   ...) are free functions with the same names, overloaded on the receiver
//   type. The Rust modules `ctor` and `call` are flattened into the `wesl`
//   namespace; the constructor functions are prefixed with `ctor_` because
//   `bool`, `i32`, ... are keywords (so `ctor::bool` becomes `ctor_bool`).
// * The `naga-ext` feature is not ported: there is no `i64`/`u64`/`f64`
//   alternative in `LiteralInstance`, so every `#[cfg(feature = "naga-ext")]`
//   arm is omitted.
// * Fallible functions return `std::expected<T, Error>` (Rust `Result`), and
//   `call_builtin_fn` returns `std::expected<std::optional<Instance>, Error>`
//   to mirror `Result<Option<Instance>, E>` (`None` for statements such as
//   `atomicStore` and the barriers).
// * Textures, samplers and derivatives are not implemented: every such call
//   falls through to the `Signature` error, as requested by the port scope.
// * Rust `unreachable!()`/`todo!()` paths that cannot be reached for
//   well-formed values return `Error` values with the corresponding message
//   instead of panicking.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <limits>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "wesl/value.hpp"  // Type, Instance, Error, conversions, zero values

namespace wesl {

// -----------------------
// 1. shader stage
// -----------------------

/// `stage == Const || stage == Override` (wgsl-types' `is_const_or_override`).
[[nodiscard]] constexpr auto is_const_or_override(ShaderStage stage) -> bool {
	return stage == ShaderStage::Const || stage == ShaderStage::Override;
}

// -----------------------
// 2. errors
// -----------------------
// `value.hpp` provides the builders for the conversions, indexing and
// reference errors; the ones below are the remaining wgsl-types `Error`
// variants, with the exact `Display` message of `error.rs`.

/// `Error::Binary`: "cannot use binary operator `{op}` with operands `{lhs}`
/// and `{rhs}`".
[[nodiscard]] inline auto error_binary(BinaryOperator op,
                                       Type const &lhs,
                                       Type const &rhs) -> Error {
	return value_detail::eval_error(
	    "cannot use binary operator `" + to_string(op) + "` with operands `" +
	    to_string(lhs) + "` and `" + to_string(rhs) + "`");
}

/// `Error::CompwiseBinary`: "cannot apply component-wise binary operation on
/// operands `{ty_1}` and `{ty_2}`".
[[nodiscard]] inline auto error_compwise_binary(Type const &ty1,
                                                Type const &ty2) -> Error {
	return value_detail::eval_error(
	    "cannot apply component-wise binary operation on operands `" +
	    to_string(ty1) + "` and `" + to_string(ty2) + "`");
}

/// `Error::AddOverflow`: "attempt to add with overflow".
[[nodiscard]] inline auto error_add_overflow() -> Error {
	return value_detail::eval_error("attempt to add with overflow");
}

/// `Error::SubOverflow`: "attempt to subtract with overflow".
[[nodiscard]] inline auto error_sub_overflow() -> Error {
	return value_detail::eval_error("attempt to subtract with overflow");
}

/// `Error::MulOverflow`: "attempt to multiply with overflow".
[[nodiscard]] inline auto error_mul_overflow() -> Error {
	return value_detail::eval_error("attempt to multiply with overflow");
}

/// `Error::DivByZero`: "attempt to divide by zero".
[[nodiscard]] inline auto error_div_by_zero() -> Error {
	return value_detail::eval_error("attempt to divide by zero");
}

/// `Error::RemZeroDiv`: "attempt to calculate the remainder with a divisor of
/// zero".
[[nodiscard]] inline auto error_rem_zero_div() -> Error {
	return value_detail::eval_error(
	    "attempt to calculate the remainder with a divisor of zero");
}

/// `Error::ShlOverflow`: "attempt to shift left by `{num}`, which would
/// overflow `{value}`".
[[nodiscard]] inline auto error_shl_overflow(std::uint32_t num,
                                             LiteralInstance const &value)
    -> Error {
	return value_detail::eval_error(
	    "attempt to shift left by `" + std::to_string(num) +
	    "`, which would overflow `" + to_string(value) + "`");
}

/// `Error::ShrOverflow`: "attempt to shift right by `{num}`, which would
/// overflow `{value}`".
[[nodiscard]] inline auto error_shr_overflow(std::uint32_t num,
                                             LiteralInstance const &value)
    -> Error {
	return value_detail::eval_error(
	    "attempt to shift right by `" + std::to_string(num) +
	    "`, which would overflow `" + to_string(value) + "`");
}

/// `Error::Unreachable`: "unreachable code detected".
[[nodiscard]] inline auto error_unreachable() -> Error {
	return value_detail::eval_error("unreachable code detected");
}

/// `Error::Builtin`: the message is used verbatim.
[[nodiscard]] inline auto error_builtin(std::string message) -> Error {
	return value_detail::eval_error(std::move(message));
}

/// `Error::TemplateArgs`: "invalid template arguments to `{name}`".
[[nodiscard]] inline auto error_template_args(std::string const &name)
    -> Error {
	return value_detail::eval_error("invalid template arguments to `" + name +
	                                "`");
}

/// `Error::UnexpectedTemplate`: "type `{name}` does not take any template
/// arguments".
[[nodiscard]] inline auto error_unexpected_template(std::string const &name)
    -> Error {
	return value_detail::eval_error("type `" + name +
	                                "` does not take any template arguments");
}

/// `Error::MissingTemplate`: "missing template arguments for type `{name}`".
[[nodiscard]] inline auto error_missing_template(std::string const &name)
    -> Error {
	return value_detail::eval_error("missing template arguments for type `" +
	                                name + "`");
}

/// `Error::ConvOverflow`: "overflow while converting `{literal}` to `{ty}`".
[[nodiscard]] inline auto error_conv_overflow(LiteralInstance const &literal,
                                              Type const &ty) -> Error {
	return value_detail::eval_error("overflow while converting `" +
	                                to_string(literal) + "` to `" +
	                                to_string(ty) + "`");
}

/// `Error::ParamCount`: "incorrect number of arguments to `{name}`, expected
/// `{expected}`, got `{actual}`".
[[nodiscard]] inline auto error_param_count(std::string const &name,
                                            std::size_t expected,
                                            std::size_t actual) -> Error {
	return value_detail::eval_error("incorrect number of arguments to `" + name +
	                                "`, expected `" + std::to_string(expected) +
	                                "`, got `" + std::to_string(actual) + "`");
}

/// `Error::ParamType`: "invalid parameter type, expected `{expected}`, got
/// `{actual}`".
[[nodiscard]] inline auto error_param_type(Type const &expected,
                                           Type const &actual) -> Error {
	return value_detail::eval_error("invalid parameter type, expected `" +
	                                to_string(expected) + "`, got `" +
	                                to_string(actual) + "`");
}

/// `Error::PtrHandle`: "cannot create a pointer in `handle` address space".
[[nodiscard]] inline auto error_ptr_handle() -> Error {
	return value_detail::eval_error(
	    "cannot create a pointer in `handle` address space");
}

/// `Error::PtrVecComp`: "cannot create a pointer to a vector component".
[[nodiscard]] inline auto error_ptr_vec_comp() -> Error {
	return value_detail::eval_error(
	    "cannot create a pointer to a vector component");
}

// -----------------------
// 3. template parameters and call signatures
// -----------------------

/// An enumerant usable as a template argument (wgsl-types `Enumerant`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#template-lists-sec>
struct Enumerant {
	enum class Kind : std::uint8_t { AddressSpace, AccessMode, TexelFormat };

	Kind kind = Kind::AddressSpace;
	AddressSpace space = AddressSpace::Function;
	AccessMode access = AccessMode::Read;
	TexelFormat format = TexelFormat::R32Float;

	static auto address_space(AddressSpace value) -> Enumerant;
	static auto access_mode(AccessMode value) -> Enumerant;
	static auto texel_format(TexelFormat value) -> Enumerant;

	friend auto operator==(Enumerant const &, Enumerant const &)
	    -> bool = default;
};

inline auto Enumerant::address_space(AddressSpace value) -> Enumerant {
	Enumerant out;
	out.kind = Kind::AddressSpace;
	out.space = value;
	return out;
}

inline auto Enumerant::access_mode(AccessMode value) -> Enumerant {
	Enumerant out;
	out.kind = Kind::AccessMode;
	out.access = value;
	return out;
}

inline auto Enumerant::texel_format(TexelFormat value) -> Enumerant {
	Enumerant out;
	out.kind = Kind::TexelFormat;
	out.format = value;
	return out;
}

inline auto operator<<(std::ostream &os, Enumerant const &v) -> std::ostream & {
	switch (v.kind) {
		case Enumerant::Kind::AddressSpace:
			return os << v.space;
		case Enumerant::Kind::AccessMode:
			return os << v.access;
		case Enumerant::Kind::TexelFormat:
			return os << v.format;
	}
	return os;
}

/// A single template parameter (wgsl-types `TpltParam`).
struct TpltParam : std::variant<Type, Instance, Enumerant> {
	using variant::variant;

	static auto of_type(Type ty) -> TpltParam { return TpltParam{std::move(ty)}; }
	static auto of_instance(Instance inst) -> TpltParam {
		return TpltParam{std::move(inst)};
	}
	static auto of_enumerant(Enumerant enumerant) -> TpltParam {
		return TpltParam{enumerant};
	}

	[[nodiscard]] auto is_type() const -> bool { return index() == 0; }
	[[nodiscard]] auto is_instance() const -> bool { return index() == 1; }
	[[nodiscard]] auto is_enumerant() const -> bool { return index() == 2; }
	/// The type parameter, or `nullptr` for the other alternatives.
	[[nodiscard]] auto as_type() const -> Type const * {
		return std::get_if<Type>(this);
	}
	[[nodiscard]] auto as_instance() const -> Instance const * {
		return std::get_if<Instance>(this);
	}
	[[nodiscard]] auto as_enumerant() const -> Enumerant const * {
		return std::get_if<Enumerant>(this);
	}
};

inline auto operator<<(std::ostream &os, TpltParam const &v) -> std::ostream & {
	switch (v.index()) {
		case 0:
			return os << std::get<Type>(v);
		case 1:
			return os << std::get<Instance>(v);
		default:
			return os << std::get<Enumerant>(v);
	}
}

/// A call signature, used by `Error::Signature` (wgsl-types `CallSignature`).
struct CallSignature {
	std::string name;
	std::optional<std::vector<TpltParam>> tplt;
	std::vector<Type> args;
};

inline auto operator<<(std::ostream &os, CallSignature const &v)
    -> std::ostream & {
	os << v.name;
	if (v.tplt.has_value()) {
		os << '<';
		bool first = true;
		for (auto const &param : *v.tplt) {
			if (!first) {
				os << ", ";
			}
			first = false;
			os << param;
		}
		os << '>';
	}
	os << '(';
	bool first = true;
	for (auto const &arg : v.args) {
		if (!first) {
			os << ", ";
		}
		first = false;
		os << arg;
	}
	return os << ')';
}

/// `Error::Signature`: "invalid function call signature: `{signature}`".
[[nodiscard]] inline auto error_signature(CallSignature signature) -> Error {
	return value_detail::eval_error("invalid function call signature: `" +
	                                to_string(signature) + "`");
}

// -----------------------
// 4. type templates (tplt.rs)
// -----------------------

/// Parse an array element count template argument.
[[nodiscard]] inline auto tplt_array_count(TpltParam const &param,
                                           std::string_view name)
    -> std::expected<std::size_t, Error> {
	auto const *inst = param.as_instance();
	if (inst == nullptr) {
		return std::unexpected(error_builtin(
		    "the " + std::string{name} +
		    " element count must evaluate to a `u32` or a `i32` greater "
		    "than `0`"));
	}
	auto const *lit = std::get_if<LiteralInstance>(inst);
	if (lit == nullptr) {
		return std::unexpected(error_builtin(
		    "the " + std::string{name} +
		    " element count must evaluate to a `u32` or a `i32` greater "
		    "than `0`"));
	}
	switch (lit->index()) {
		case 1: {  // AbstractInt
			auto const n = lit->unwrap_abstract_int();
			if (n > 0) {
				return static_cast<std::size_t>(n);
			}
			break;
		}
		case 3: {  // I32
			auto const n = lit->unwrap_i32();
			if (n > 0) {
				return static_cast<std::size_t>(n);
			}
			break;
		}
		case 4: {  // U32
			auto const n = lit->unwrap_u32();
			if (n > 0) {
				return static_cast<std::size_t>(n);
			}
			break;
		}
		default:
			break;
	}
	return std::unexpected(error_builtin(
	    "the " + std::string{name} +
	    " element count must evaluate to a `u32` or a `i32` greater than `0`"));
}

/// An `array<T, N>` type-generator template (wgsl-types `ArrayTemplate`).
struct ArrayTemplate {
	Type element;
	std::optional<std::size_t> n;

	static auto parse(std::span<TpltParam const> tplt)
	    -> std::expected<ArrayTemplate, Error>;
	[[nodiscard]] auto ty() const -> Type { return Type::array(element, n); }
	[[nodiscard]] auto inner_ty() const -> Type { return element; }
};

inline auto ArrayTemplate::parse(std::span<TpltParam const> tplt)
    -> std::expected<ArrayTemplate, Error> {
	if (tplt.size() == 1 && tplt[0].is_type()) {
		return ArrayTemplate{.element = *tplt[0].as_type(), .n = std::nullopt};
	}
	if (tplt.size() == 2 && tplt[0].is_type() && tplt[1].is_instance()) {
		auto const n = tplt_array_count(tplt[1], "array");
		if (!n.has_value()) {
			return std::unexpected(n.error());
		}
		return ArrayTemplate{.element = *tplt[0].as_type(), .n = *n};
	}
	return std::unexpected(error_template_args("array"));
}

/// A `vecN<T>` type-generator template (wgsl-types `VecTemplate`).
struct VecTemplate {
	Type element;

	static auto parse(std::span<TpltParam const> tplt)
	    -> std::expected<VecTemplate, Error>;
	[[nodiscard]] auto ty(std::size_t n) const -> Type {
		return Type::vec(n, element);
	}
	[[nodiscard]] auto inner_ty() const -> Type { return element; }
};

inline auto VecTemplate::parse(std::span<TpltParam const> tplt)
    -> std::expected<VecTemplate, Error> {
	if (tplt.size() != 1 || !tplt[0].is_type()) {
		return std::unexpected(error_template_args("vector"));
	}
	auto const &ty = *tplt[0].as_type();
	if (ty.is_scalar() && ty.is_concrete()) {
		return VecTemplate{.element = ty};
	}
	return std::unexpected(
	    error_builtin("vector template type must be a scalar"));
}

/// A `matCxR<T>` type-generator template (wgsl-types `MatTemplate`).
struct MatTemplate {
	Type element;

	static auto parse(std::span<TpltParam const> tplt)
	    -> std::expected<MatTemplate, Error>;
	[[nodiscard]] auto ty(std::size_t c, std::size_t r) const -> Type {
		return Type::mat(c, r, element);
	}
	[[nodiscard]] auto inner_ty() const -> Type { return element; }
};

inline auto MatTemplate::parse(std::span<TpltParam const> tplt)
    -> std::expected<MatTemplate, Error> {
	if (tplt.size() != 1 || !tplt[0].is_type()) {
		return std::unexpected(error_template_args("matrix"));
	}
	auto const &ty = *tplt[0].as_type();
	if (ty.is_float()) {
		return MatTemplate{.element = ty};
	}
	return std::unexpected(
	    error_builtin("matrix template type must be f32 or f16"));
}

/// A `ptr<AS, T, AM>` type-generator template (wgsl-types `PtrTemplate`).
struct PtrTemplate {
	AddressSpace space = AddressSpace::Function;
	Type element;
	AccessMode access = AccessMode::ReadWrite;

	static auto parse(std::span<TpltParam const> tplt)
	    -> std::expected<PtrTemplate, Error>;
	[[nodiscard]] auto ty() const -> Type {
		return Type::ptr(space, element, access);
	}
};

inline auto PtrTemplate::parse(std::span<TpltParam const> tplt)
    -> std::expected<PtrTemplate, Error> {
	if (tplt.empty() || !tplt[0].is_enumerant()) {
		return std::unexpected(error_template_args("pointer"));
	}
	auto const *space = tplt[0].as_enumerant();
	if (space->kind != Enumerant::Kind::AddressSpace) {
		return std::unexpected(error_template_args("pointer"));
	}
	if (tplt.size() < 2 || tplt.size() > 3 || !tplt[1].is_type()) {
		return std::unexpected(error_template_args("pointer"));
	}
	if (tplt.size() == 3 && !tplt[2].is_enumerant()) {
		return std::unexpected(error_template_args("pointer"));
	}
	auto const &ty = *tplt[1].as_type();
	if (!ty.is_storable()) {
		return std::unexpected(error_builtin("pointer type must be storable"));
	}
	std::optional<AccessMode> const access =
	    tplt.size() == 3 ? std::optional{tplt[2].as_enumerant()->access}
			                 : std::nullopt;
	// selecting the default access mode per address space.
	// reference: <https://www.w3.org/TR/WGSL/#address-space>
	AccessMode resolved = AccessMode::ReadWrite;
	switch (space->space) {
		case AddressSpace::Function:
		case AddressSpace::Private:
		case AddressSpace::Workgroup:
			resolved = access.value_or(AccessMode::ReadWrite);
			break;
		case AddressSpace::Storage:
			resolved = access.value_or(AccessMode::Read);
			break;
		case AddressSpace::Uniform:
			if (!access.has_value() || *access == AccessMode::Read) {
				resolved = AccessMode::Read;
			} else {
				return std::unexpected(
				    error_builtin("pointer in uniform address space must have a `read` "
						              "access mode"));
			}
			break;
		case AddressSpace::Handle:
			// "handle address space cannot be spelled"
			return std::unexpected(error_unreachable());
		case AddressSpace::Immediate:
			return std::unexpected(error_todo("immediate"));
	}
	return PtrTemplate{.space = space->space, .element = ty, .access = resolved};
}

/// An `atomic<T>` type-generator template (wgsl-types `AtomicTemplate`).
struct AtomicTemplate {
	Type element;

	static auto parse(std::span<TpltParam const> tplt)
	    -> std::expected<AtomicTemplate, Error>;
	[[nodiscard]] auto ty() const -> Type { return Type::atomic(element); }
	[[nodiscard]] auto inner_ty() const -> Type { return element; }
};

inline auto AtomicTemplate::parse(std::span<TpltParam const> tplt)
    -> std::expected<AtomicTemplate, Error> {
	if (tplt.size() != 1 || !tplt[0].is_type()) {
		return std::unexpected(error_template_args("atomic"));
	}
	auto const &ty = *tplt[0].as_type();
	if (ty.is_i32() || ty.is_u32()) {
		return AtomicTemplate{.element = ty};
	}
	return std::unexpected(
	    error_builtin("atomic template type must be an integer"));
}

/// A `bitcast<T>()` function template (wgsl-types `BitcastTemplate`).
struct BitcastTemplate {
	Type element;

	static auto parse(std::span<TpltParam const> tplt)
	    -> std::expected<BitcastTemplate, Error>;
	[[nodiscard]] auto ty() const -> Type const & { return element; }
};

inline auto BitcastTemplate::parse(std::span<TpltParam const> tplt)
    -> std::expected<BitcastTemplate, Error> {
	if (tplt.size() != 1 || !tplt[0].is_type()) {
		return std::unexpected(error_template_args("bitcast"));
	}
	auto const &ty = *tplt[0].as_type();
	if (ty.is_numeric() || (ty.is_vec() && ty.inner_ty().is_numeric())) {
		return BitcastTemplate{.element = ty};
	}
	return std::unexpected(error_builtin(
	    "bitcast template type must be a numeric scalar or numeric vector"));
}

// -----------------------
// 5. numeric helpers
// -----------------------

namespace builtin_detail {

// -- wrapping integer arithmetic (Rust `wrapping_*`) --

[[nodiscard]] inline auto wrapping_add(std::int32_t a, std::int32_t b)
    -> std::int32_t {
	return static_cast<std::int32_t>(static_cast<std::uint32_t>(a) +
	                                 static_cast<std::uint32_t>(b));
}

[[nodiscard]] inline auto wrapping_sub(std::int32_t a, std::int32_t b)
    -> std::int32_t {
	return static_cast<std::int32_t>(static_cast<std::uint32_t>(a) -
	                                 static_cast<std::uint32_t>(b));
}

[[nodiscard]] inline auto wrapping_mul(std::int32_t a, std::int32_t b)
    -> std::int32_t {
	return static_cast<std::int32_t>(static_cast<std::uint32_t>(a) *
	                                 static_cast<std::uint32_t>(b));
}

[[nodiscard]] inline auto wrapping_neg(std::int32_t a) -> std::int32_t {
	return static_cast<std::int32_t>(0U - static_cast<std::uint32_t>(a));
}

[[nodiscard]] inline auto wrapping_neg(std::int64_t a) -> std::int64_t {
	return static_cast<std::int64_t>(std::uint64_t{0} -
	                                 static_cast<std::uint64_t>(a));
}

/// Rust's `wrapping_shl` for `i32`: shift by `n % 32`.
[[nodiscard]] inline auto wrapping_shl(std::int32_t a, std::uint32_t n)
    -> std::int32_t {
	return static_cast<std::int32_t>(static_cast<std::uint32_t>(a) << (n % 32U));
}

/// Rust's `wrapping_shr` for `i32`: arithmetic shift by `n % 32`.
[[nodiscard]] inline auto wrapping_shr(std::int32_t a, std::uint32_t n)
    -> std::int32_t {
	auto const shift = n % 32U;
	if (shift == 0U) {
		return a;
	}
	// `>>` on a negative signed value is arithmetic since C++20.
	return a >> shift;
}

/// Rust's `wrapping_shr` for `i64`: arithmetic shift by `n % 64`.
[[nodiscard]] inline auto wrapping_shr(std::int64_t a, std::uint32_t n)
    -> std::int64_t {
	auto const shift = static_cast<std::uint32_t>(n % 64U);
	if (shift == 0U) {
		return a;
	}
	return a >> shift;
}

// -- checked integer arithmetic (Rust `checked_*`) --

[[nodiscard]] inline auto checked_add(std::int64_t a, std::int64_t b)
    -> std::optional<std::int64_t> {
	constexpr auto MAX = std::numeric_limits<std::int64_t>::max();
	constexpr auto MIN = std::numeric_limits<std::int64_t>::min();
	if ((b > 0 && a > MAX - b) || (b < 0 && a < MIN - b)) {
		return std::nullopt;
	}
	return a + b;
}

[[nodiscard]] inline auto checked_add(std::int32_t a, std::int32_t b)
    -> std::optional<std::int32_t> {
	auto const res =
	    checked_add(static_cast<std::int64_t>(a), static_cast<std::int64_t>(b));
	if (!res.has_value()) {
		return std::nullopt;
	}
	return static_cast<std::int32_t>(*res);
}

[[nodiscard]] inline auto checked_sub(std::int64_t a, std::int64_t b)
    -> std::optional<std::int64_t> {
	constexpr auto MAX = std::numeric_limits<std::int64_t>::max();
	constexpr auto MIN = std::numeric_limits<std::int64_t>::min();
	if ((b > 0 && a < MIN + b) || (b < 0 && a > MAX + b)) {
		return std::nullopt;
	}
	return a - b;
}

[[nodiscard]] inline auto checked_mul(std::int64_t a, std::int64_t b)
    -> std::optional<std::int64_t> {
	constexpr auto MAX = std::numeric_limits<std::int64_t>::max();
	constexpr auto MIN = std::numeric_limits<std::int64_t>::min();
	if (a == 0 || b == 0) {
		return 0;
	}
	if (a == 1) {
		return b;
	}
	if (b == 1) {
		return a;
	}
	if (a == -1) {
		return a == MIN || b == MIN ? std::nullopt
		                            : std::optional<std::int64_t>(-b);
	}
	if (b == -1) {
		return a == MIN ? std::nullopt : std::optional<std::int64_t>(-a);
	}
	if (a > 0) {
		if (b > 0) {
			if (a > MAX / b) {
				return std::nullopt;
			}
		} else if (b < MIN / a) {
			return std::nullopt;
		}
	} else {
		if (b > 0) {
			if (a < MIN / b) {
				return std::nullopt;
			}
		} else if (a < MAX / b) {
			return std::nullopt;
		}
	}
	return a * b;
}

/// Rust's `i64::checked_div`: `None` on a zero divisor or `i64::MIN / -1`.
[[nodiscard]] inline auto checked_div(std::int64_t a, std::int64_t b)
    -> std::optional<std::int64_t> {
	constexpr auto MIN = std::numeric_limits<std::int64_t>::min();
	if (b == 0 || (a == MIN && b == -1)) {
		return std::nullopt;
	}
	return a / b;
}

[[nodiscard]] inline auto checked_div(std::int32_t a, std::int32_t b)
    -> std::optional<std::int32_t> {
	constexpr auto MIN = std::numeric_limits<std::int32_t>::min();
	if (b == 0 || (a == MIN && b == -1)) {
		return std::nullopt;
	}
	return a / b;
}

[[nodiscard]] inline auto checked_div(std::uint32_t a, std::uint32_t b)
    -> std::optional<std::uint32_t> {
	if (b == 0U) {
		return std::nullopt;
	}
	return a / b;
}

/// Rust's `i64::checked_rem`: `None` on a zero divisor or `i64::MIN % -1`.
[[nodiscard]] inline auto checked_rem(std::int64_t a, std::int64_t b)
    -> std::optional<std::int64_t> {
	constexpr auto MIN = std::numeric_limits<std::int64_t>::min();
	if (b == 0 || (a == MIN && b == -1)) {
		return std::nullopt;
	}
	return a % b;
}

[[nodiscard]] inline auto checked_rem(std::int32_t a, std::int32_t b)
    -> std::optional<std::int32_t> {
	constexpr auto MIN = std::numeric_limits<std::int32_t>::min();
	if (b == 0 || (a == MIN && b == -1)) {
		return std::nullopt;
	}
	return a % b;
}

[[nodiscard]] inline auto checked_rem(std::uint32_t a, std::uint32_t b)
    -> std::optional<std::uint32_t> {
	if (b == 0U) {
		return std::nullopt;
	}
	return a % b;
}

// -- f16 arithmetic --
//
// `half` on x86-64 implements `f16` arithmetic through `f32`
// (`f32_to_f16(f16_to_f32(a) op f16_to_f32(b))`), and its `num-traits`
// `Float` impl computes every transcendental function through `f32`.

[[nodiscard]] inline auto f16_add(f16 a, f16 b) -> f16 {
	return f16::from_f32(a.to_f32() + b.to_f32());
}
[[nodiscard]] inline auto f16_sub(f16 a, f16 b) -> f16 {
	return f16::from_f32(a.to_f32() - b.to_f32());
}
[[nodiscard]] inline auto f16_mul(f16 a, f16 b) -> f16 {
	return f16::from_f32(a.to_f32() * b.to_f32());
}
[[nodiscard]] inline auto f16_div(f16 a, f16 b) -> f16 {
	return f16::from_f32(a.to_f32() / b.to_f32());
}
[[nodiscard]] inline auto f16_rem(f16 a, f16 b) -> f16 {
	return f16::from_f32(std::fmod(a.to_f32(), b.to_f32()));
}
[[nodiscard]] inline auto f16_neg(f16 a) -> f16 {
	return f16::from_bits(static_cast<std::uint16_t>(a.to_bits() ^ 0x8000U));
}
[[nodiscard]] inline auto f16_abs(f16 a) -> f16 {
	return f16::from_bits(static_cast<std::uint16_t>(a.to_bits() & 0x7FFFU));
}
[[nodiscard]] inline auto f16_sqrt(f16 a) -> f16 {
	return f16::from_f32(std::sqrt(a.to_f32()));
}
[[nodiscard]] inline auto f16_signum(f16 a) -> f16 {
	return f16::from_f32(a.to_f32() < 0.0F || a.is_sign_negative() ? -1.0F
	                                                               : 1.0F);
}
// `half` implements `PartialOrd` for `f16` through `to_f32`.
[[nodiscard]] inline auto f16_lt(f16 a, f16 b) -> bool {
	return a.to_f32() < b.to_f32();
}
[[nodiscard]] inline auto f16_le(f16 a, f16 b) -> bool {
	return a.to_f32() <= b.to_f32();
}
[[nodiscard]] inline auto f16_gt(f16 a, f16 b) -> bool {
	return a.to_f32() > b.to_f32();
}
[[nodiscard]] inline auto f16_ge(f16 a, f16 b) -> bool {
	return a.to_f32() >= b.to_f32();
}
[[nodiscard]] inline auto f16_max(f16 a, f16 b) -> f16 {
	if (a.is_nan() || f16_gt(b, a)) {
		return b;
	}
	return a;
}
[[nodiscard]] inline auto f16_min(f16 a, f16 b) -> f16 {
	if (a.is_nan() || f16_lt(b, a)) {
		return b;
	}
	return a;
}

// -- saturating float-to-int casts (Rust `as` casts saturate) --

[[nodiscard]] inline auto saturating_i32(double value) -> std::int32_t {
	constexpr auto MAX = std::numeric_limits<std::int32_t>::max();
	constexpr auto MIN = std::numeric_limits<std::int32_t>::min();
	if (std::isnan(value)) {
		return 0;
	}
	if (value >= 2147483648.0) {
		return MAX;
	}
	if (value < -2147483648.0) {
		return MIN;
	}
	return static_cast<std::int32_t>(value);  // truncates toward zero
}

[[nodiscard]] inline auto saturating_u32(double value) -> std::uint32_t {
	constexpr auto MAX = std::numeric_limits<std::uint32_t>::max();
	if (std::isnan(value)) {
		return 0U;
	}
	if (value >= 4294967296.0) {
		return MAX;
	}
	if (value <= -1.0) {
		return 0U;
	}
	return static_cast<std::uint32_t>(value);  // truncates toward zero
}

}  // namespace builtin_detail

// -----------------------
// 6. Compwise (ops.rs)
// -----------------------

namespace builtin_detail {

/// Apply `fn` to every component of a `vec`.
template <typename Fn>
[[nodiscard]] inline auto compwise_unary(VecInstance const &v, Fn fn)
    -> std::expected<VecInstance, Error> {
	auto components = v.components;
	for (auto &component : components) {
		auto *const lit = std::get_if<LiteralInstance>(&component);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const res = fn(*lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		*lit = *res;
	}
	return VecInstance{std::move(components)};
}

/// Apply `fn` to every pair of components of two `vec`s.
template <typename Fn>
[[nodiscard]] inline auto compwise_binary(VecInstance const &lhs,
                                          VecInstance const &rhs,
                                          Fn fn)
    -> std::expected<VecInstance, Error> {
	if (lhs.n() != rhs.n()) {
		return std::unexpected(error_compwise_binary(lhs.ty(), rhs.ty()));
	}
	auto components = lhs.components;
	for (std::size_t i = 0; i < components.size(); ++i) {
		auto *const lit = std::get_if<LiteralInstance>(&components[i]);
		auto const *const other = rhs.get(i);
		if (lit == nullptr || other == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const rhs_lit = std::get_if<LiteralInstance>(other);
		if (rhs_lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const res = fn(*lit, *rhs_lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		*lit = *res;
	}
	return VecInstance{std::move(components)};
}

/// Apply `fn` to every component of a `mat`.
template <typename Fn>
[[nodiscard]] inline auto compwise_unary(MatInstance const &m, Fn fn)
    -> std::expected<MatInstance, Error> {
	auto columns = m.columns;
	for (auto &column : columns) {
		auto *const vec = std::get_if<VecInstance>(&column);
		if (vec == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const res = compwise_unary(*vec, fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		column = *res;
	}
	return MatInstance{std::move(columns)};
}

/// Apply `fn` to every pair of components of two `mat`s.
template <typename Fn>
[[nodiscard]] inline auto compwise_binary(MatInstance const &lhs,
                                          MatInstance const &rhs,
                                          Fn fn)
    -> std::expected<MatInstance, Error> {
	if (lhs.c() != rhs.c() || lhs.r() != rhs.r()) {
		return std::unexpected(error_compwise_binary(lhs.ty(), rhs.ty()));
	}
	auto columns = lhs.columns;
	for (std::size_t i = 0; i < columns.size(); ++i) {
		auto *const vec = std::get_if<VecInstance>(&columns[i]);
		auto const *const other = rhs.col(i);
		if (vec == nullptr || other == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const rhs_vec = std::get_if<VecInstance>(other);
		if (rhs_vec == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const res = compwise_binary(*vec, *rhs_vec, fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		columns[i] = *res;
	}
	return MatInstance{std::move(columns)};
}

}  // namespace builtin_detail

namespace builtin_detail {

/// The `conv::convert` overload-resolution rule for two instances of possibly
/// different `Ty` types: both are converted to their common type.
template <typename T1, typename T2>
[[nodiscard]] inline auto convert_pair(T1 const &i1, T2 const &i2)
    -> std::optional<std::pair<T1, T2>> {
	auto const ty = convert_ty(i1.ty(), i2.ty());
	if (!ty.has_value()) {
		return std::nullopt;
	}
	auto const c1 = Instance{i1}.convert_to(*ty);
	auto const c2 = Instance{i2}.convert_to(*ty);
	if (!c1.has_value() || !c2.has_value()) {
		return std::nullopt;
	}
	auto const *const p1 = std::get_if<T1>(&*c1);
	auto const *const p2 = std::get_if<T2>(&*c2);
	if (p1 == nullptr || p2 == nullptr) {
		return std::nullopt;
	}
	return std::make_pair(*p1, *p2);
}

/// The `conv::convert_inner` rule for two instances of possibly different
/// `Ty` types (e.g. `array<u32>` and `array<f32>` become `array<f32>`).
template <typename T1, typename T2>
[[nodiscard]] inline auto convert_inner_pair(T1 const &i1, T2 const &i2)
    -> std::optional<std::pair<T1, T2>> {
	auto const ty = convert_ty(i1.inner_ty(), i2.inner_ty());
	if (!ty.has_value()) {
		return std::nullopt;
	}
	auto const c1 = Instance{i1}.convert_inner_to(*ty);
	auto const c2 = Instance{i2}.convert_inner_to(*ty);
	if (!c1.has_value() || !c2.has_value()) {
		return std::nullopt;
	}
	auto const *const p1 = std::get_if<T1>(&*c1);
	auto const *const p2 = std::get_if<T2>(&*c2);
	if (p1 == nullptr || p2 == nullptr) {
		return std::nullopt;
	}
	return std::make_pair(*p1, *p2);
}

}  // namespace builtin_detail

// -----------------------
// 7. operators (ops.rs)
// -----------------------

// -- logical expressions --
// reference: <https://www.w3.org/TR/WGSL/#logical-expr>

[[nodiscard]] inline auto op_not(LiteralInstance const &self)
    -> std::expected<LiteralInstance, Error> {
	if (self.is_bool()) {
		return LiteralInstance::boolean(!self.unwrap_bool());
	}
	return std::unexpected(
	    error_unary(UnaryOperator::LogicalNegation, self.ty()));
}

// -- arithmetic expressions --
// reference: <https://www.w3.org/TR/WGSL/#arithmetic-expr>

[[nodiscard]] inline auto op_neg(LiteralInstance const &self)
    -> std::expected<LiteralInstance, Error> {
	using namespace builtin_detail;
	switch (self.index()) {
		case 1:
			return LiteralInstance::abstract_int(
			    wrapping_neg(self.unwrap_abstract_int()));
		case 2:
			return LiteralInstance::abstract_float(-self.unwrap_abstract_float());
		case 3:
			return LiteralInstance::i32(wrapping_neg(self.unwrap_i32()));
		case 5:
			return LiteralInstance::f32(-self.unwrap_f32());
		case 6:
			return LiteralInstance::half(f16_neg(self.unwrap_f16()));
		default:
			return std::unexpected(error_unary(UnaryOperator::Negation, self.ty()));
	}
}

[[nodiscard]] inline auto op_or(LiteralInstance const &self,
                                LiteralInstance const &rhs)
    -> std::expected<LiteralInstance, Error> {
	auto const err = [&] {
		return error_binary(BinaryOperator::ShortCircuitOr, self.ty(), rhs.ty());
	};
	if (self.is_bool() && rhs.is_bool()) {
		return LiteralInstance::boolean(self.unwrap_bool() || rhs.unwrap_bool());
	}
	return std::unexpected(err());
}

[[nodiscard]] inline auto op_and(LiteralInstance const &self,
                                 LiteralInstance const &rhs)
    -> std::expected<LiteralInstance, Error> {
	auto const err = [&] {
		return error_binary(BinaryOperator::ShortCircuitAnd, self.ty(), rhs.ty());
	};
	if (self.is_bool() && rhs.is_bool()) {
		return LiteralInstance::boolean(self.unwrap_bool() && rhs.unwrap_bool());
	}
	return std::unexpected(err());
}

[[nodiscard]] inline auto op_add(LiteralInstance const &self,
                                 LiteralInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<LiteralInstance, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::Addition, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 1: {
			auto const res =
			    checked_add(lhs.unwrap_abstract_int(), other.unwrap_abstract_int());
			if (!res.has_value()) {
				return std::unexpected(error_add_overflow());
			}
			return LiteralInstance::abstract_int(*res);
		}
		case 2: {
			auto const res =
			    lhs.unwrap_abstract_float() + other.unwrap_abstract_float();
			if (!std::isfinite(res)) {
				return std::unexpected(error_add_overflow());
			}
			return LiteralInstance::abstract_float(res);
		}
		case 3:
			return LiteralInstance::i32(
			    wrapping_add(lhs.unwrap_i32(), other.unwrap_i32()));
		case 4:
			return LiteralInstance::u32(lhs.unwrap_u32() + other.unwrap_u32());
		case 5: {
			auto const res = lhs.unwrap_f32() + other.unwrap_f32();
			if (stage == ShaderStage::Const && !std::isfinite(res)) {
				return std::unexpected(error_add_overflow());
			}
			return LiteralInstance::f32(res);
		}
		case 6: {
			auto const res = f16_add(lhs.unwrap_f16(), other.unwrap_f16());
			if (stage == ShaderStage::Const && !res.is_finite()) {
				return std::unexpected(error_add_overflow());
			}
			return LiteralInstance::half(res);
		}
		default:
			return std::unexpected(err());
	}
}

[[nodiscard]] inline auto op_sub(LiteralInstance const &self,
                                 LiteralInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<LiteralInstance, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::Subtraction, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 1: {
			auto const res =
			    checked_sub(lhs.unwrap_abstract_int(), other.unwrap_abstract_int());
			if (!res.has_value()) {
				return std::unexpected(error_sub_overflow());
			}
			return LiteralInstance::abstract_int(*res);
		}
		case 2: {
			auto const res =
			    lhs.unwrap_abstract_float() - other.unwrap_abstract_float();
			if (!std::isfinite(res)) {
				return std::unexpected(error_sub_overflow());
			}
			return LiteralInstance::abstract_float(res);
		}
		case 3:
			return LiteralInstance::i32(
			    wrapping_sub(lhs.unwrap_i32(), other.unwrap_i32()));
		case 4:
			return LiteralInstance::u32(lhs.unwrap_u32() - other.unwrap_u32());
		case 5: {
			auto const res = lhs.unwrap_f32() - other.unwrap_f32();
			if (stage == ShaderStage::Const && !std::isfinite(res)) {
				return std::unexpected(error_sub_overflow());
			}
			return LiteralInstance::f32(res);
		}
		case 6: {
			auto const res = f16_sub(lhs.unwrap_f16(), other.unwrap_f16());
			if (stage == ShaderStage::Const && !res.is_finite()) {
				return std::unexpected(error_sub_overflow());
			}
			return LiteralInstance::half(res);
		}
		default:
			return std::unexpected(err());
	}
}

[[nodiscard]] inline auto op_mul(LiteralInstance const &self,
                                 LiteralInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<LiteralInstance, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 1: {
			auto const res =
			    checked_mul(lhs.unwrap_abstract_int(), other.unwrap_abstract_int());
			if (!res.has_value()) {
				return std::unexpected(error_mul_overflow());
			}
			return LiteralInstance::abstract_int(*res);
		}
		case 2: {
			auto const res =
			    lhs.unwrap_abstract_float() * other.unwrap_abstract_float();
			if (!std::isfinite(res)) {
				return std::unexpected(error_mul_overflow());
			}
			return LiteralInstance::abstract_float(res);
		}
		case 3:
			return LiteralInstance::i32(
			    wrapping_mul(lhs.unwrap_i32(), other.unwrap_i32()));
		case 4:
			return LiteralInstance::u32(lhs.unwrap_u32() * other.unwrap_u32());
		case 5: {
			auto const res = lhs.unwrap_f32() * other.unwrap_f32();
			if (stage == ShaderStage::Const && !std::isfinite(res)) {
				return std::unexpected(error_mul_overflow());
			}
			return LiteralInstance::f32(res);
		}
		case 6: {
			auto const res = f16_mul(lhs.unwrap_f16(), other.unwrap_f16());
			if (stage == ShaderStage::Const && !res.is_finite()) {
				return std::unexpected(error_mul_overflow());
			}
			return LiteralInstance::half(res);
		}
		default:
			return std::unexpected(err());
	}
}

[[nodiscard]] inline auto op_div(LiteralInstance const &self,
                                 LiteralInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<LiteralInstance, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::Division, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	std::expected<LiteralInstance, Error> res =
	    std::unexpected(error_div_by_zero());
	switch (lhs.index()) {
		case 1: {
			auto const value =
			    checked_div(lhs.unwrap_abstract_int(), other.unwrap_abstract_int());
			if (!value.has_value()) {
				res = std::unexpected(error_div_by_zero());
			} else {
				res = LiteralInstance::abstract_int(*value);
			}
			break;
		}
		case 2: {
			auto const value =
			    lhs.unwrap_abstract_float() / other.unwrap_abstract_float();
			if (!std::isfinite(value)) {
				res = std::unexpected(error_div_by_zero());
			} else {
				res = LiteralInstance::abstract_float(value);
			}
			break;
		}
		case 3: {
			auto const value = checked_div(lhs.unwrap_i32(), other.unwrap_i32());
			if (!value.has_value()) {
				res = std::unexpected(error_div_by_zero());
			} else {
				res = LiteralInstance::i32(*value);
			}
			break;
		}
		case 4: {
			auto const value = checked_div(lhs.unwrap_u32(), other.unwrap_u32());
			if (!value.has_value()) {
				res = std::unexpected(error_div_by_zero());
			} else {
				res = LiteralInstance::u32(*value);
			}
			break;
		}
		case 5: {
			auto const value = lhs.unwrap_f32() / other.unwrap_f32();
			if (!std::isfinite(value)) {
				res = std::unexpected(error_div_by_zero());
			} else {
				res = LiteralInstance::f32(value);
			}
			break;
		}
		case 6: {
			auto const value = f16_div(lhs.unwrap_f16(), other.unwrap_f16());
			if (!value.is_finite()) {
				res = std::unexpected(error_div_by_zero());
			} else {
				res = LiteralInstance::half(value);
			}
			break;
		}
		default:
			return std::unexpected(err());
	}
	if (stage == ShaderStage::Exec) {
		// runtime expressions return lhs when the operation fails
		if (!res.has_value()) {
			return self;
		}
		return res;
	}
	return res;
}

[[nodiscard]] inline auto op_rem(LiteralInstance const &self,
                                 LiteralInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<LiteralInstance, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::Remainder, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 1: {
			auto const value =
			    checked_rem(lhs.unwrap_abstract_int(), other.unwrap_abstract_int());
			if (stage == ShaderStage::Const) {
				if (!value.has_value()) {
					return std::unexpected(error_rem_zero_div());
				}
				return LiteralInstance::abstract_int(*value);
			}
			return LiteralInstance::abstract_int(value.value_or(0));
		}
		case 2: {
			auto const value =
			    std::fmod(lhs.unwrap_abstract_float(), other.unwrap_abstract_float());
			if (!std::isfinite(value)) {
				return std::unexpected(error_rem_zero_div());
			}
			return LiteralInstance::abstract_float(value);
		}
		case 3: {
			auto const value = checked_rem(lhs.unwrap_i32(), other.unwrap_i32());
			if (stage == ShaderStage::Const) {
				if (!value.has_value()) {
					return std::unexpected(error_rem_zero_div());
				}
				return LiteralInstance::i32(*value);
			}
			return LiteralInstance::i32(value.value_or(0));
		}
		case 4: {
			auto const value = checked_rem(lhs.unwrap_u32(), other.unwrap_u32());
			if (stage == ShaderStage::Const) {
				if (!value.has_value()) {
					return std::unexpected(error_rem_zero_div());
				}
				return LiteralInstance::u32(*value);
			}
			return LiteralInstance::u32(value.value_or(0U));
		}
		case 5: {
			auto const value = std::fmod(lhs.unwrap_f32(), other.unwrap_f32());
			if (stage == ShaderStage::Const && !std::isfinite(value)) {
				return std::unexpected(error_rem_zero_div());
			}
			return LiteralInstance::f32(value);
		}
		case 6: {
			auto const value = f16_rem(lhs.unwrap_f16(), other.unwrap_f16());
			if (stage == ShaderStage::Const && !value.is_finite()) {
				return std::unexpected(error_rem_zero_div());
			}
			return LiteralInstance::half(value);
		}
		default:
			return std::unexpected(err());
	}
}

// -- comparison expressions --
// reference: <https://www.w3.org/TR/WGSL/#comparison-expr>

[[nodiscard]] inline auto op_eq(LiteralInstance const &self,
                                LiteralInstance const &rhs)
    -> std::expected<bool, Error> {
	auto const err = [&] {
		return error_binary(BinaryOperator::Equality, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	return converted->first == converted->second;
}

[[nodiscard]] inline auto op_ne(LiteralInstance const &self,
                                LiteralInstance const &rhs)
    -> std::expected<bool, Error> {
	auto const err = [&] {
		return error_binary(BinaryOperator::Inequality, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	return converted->first != converted->second;
}

[[nodiscard]] inline auto op_lt(LiteralInstance const &self,
                                LiteralInstance const &rhs)
    -> std::expected<bool, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::LessThan, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 0:
			return !lhs.unwrap_bool() && other.unwrap_bool();
		case 1:
			return lhs.unwrap_abstract_int() < other.unwrap_abstract_int();
		case 2:
			return lhs.unwrap_abstract_float() < other.unwrap_abstract_float();
		case 3:
			return lhs.unwrap_i32() < other.unwrap_i32();
		case 4:
			return lhs.unwrap_u32() < other.unwrap_u32();
		case 5:
			return lhs.unwrap_f32() < other.unwrap_f32();
		default:
			return f16_lt(lhs.unwrap_f16(), other.unwrap_f16());
	}
}

[[nodiscard]] inline auto op_le(LiteralInstance const &self,
                                LiteralInstance const &rhs)
    -> std::expected<bool, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::LessThanEqual, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 0:
			return !lhs.unwrap_bool() || other.unwrap_bool();
		case 1:
			return lhs.unwrap_abstract_int() <= other.unwrap_abstract_int();
		case 2:
			return lhs.unwrap_abstract_float() <= other.unwrap_abstract_float();
		case 3:
			return lhs.unwrap_i32() <= other.unwrap_i32();
		case 4:
			return lhs.unwrap_u32() <= other.unwrap_u32();
		case 5:
			return lhs.unwrap_f32() <= other.unwrap_f32();
		default:
			return f16_le(lhs.unwrap_f16(), other.unwrap_f16());
	}
}

[[nodiscard]] inline auto op_gt(LiteralInstance const &self,
                                LiteralInstance const &rhs)
    -> std::expected<bool, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::GreaterThan, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 0:
			return lhs.unwrap_bool() && !other.unwrap_bool();
		case 1:
			return lhs.unwrap_abstract_int() > other.unwrap_abstract_int();
		case 2:
			return lhs.unwrap_abstract_float() > other.unwrap_abstract_float();
		case 3:
			return lhs.unwrap_i32() > other.unwrap_i32();
		case 4:
			return lhs.unwrap_u32() > other.unwrap_u32();
		case 5:
			return lhs.unwrap_f32() > other.unwrap_f32();
		default:
			return f16_gt(lhs.unwrap_f16(), other.unwrap_f16());
	}
}

[[nodiscard]] inline auto op_ge(LiteralInstance const &self,
                                LiteralInstance const &rhs)
    -> std::expected<bool, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::GreaterThanEqual, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 0:
			return lhs.unwrap_bool() >= other.unwrap_bool();
		case 1:
			return lhs.unwrap_abstract_int() >= other.unwrap_abstract_int();
		case 2:
			return lhs.unwrap_abstract_float() >= other.unwrap_abstract_float();
		case 3:
			return lhs.unwrap_i32() >= other.unwrap_i32();
		case 4:
			return lhs.unwrap_u32() >= other.unwrap_u32();
		case 5:
			return lhs.unwrap_f32() >= other.unwrap_f32();
		default:
			return f16_ge(lhs.unwrap_f16(), other.unwrap_f16());
	}
}

// -- bit expressions --
// reference: <https://www.w3.org/TR/WGSL/#bit-expr>

[[nodiscard]] inline auto op_bitnot(LiteralInstance const &self)
    -> std::expected<LiteralInstance, Error> {
	switch (self.index()) {
		case 1:
			return LiteralInstance::abstract_int(~self.unwrap_abstract_int());
		case 3:
			return LiteralInstance::i32(~self.unwrap_i32());
		case 4:
			return LiteralInstance::u32(~self.unwrap_u32());
		default:
			return std::unexpected(
			    error_unary(UnaryOperator::BitwiseComplement, self.ty()));
	}
}

/// Note: this is both the "bitwise OR" and "logical OR" operator.
[[nodiscard]] inline auto op_bitor(LiteralInstance const &self,
                                   LiteralInstance const &rhs)
    -> std::expected<LiteralInstance, Error> {
	auto const err = [&] {
		return error_binary(BinaryOperator::BitwiseOr, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 0:
			return LiteralInstance::boolean(lhs.unwrap_bool() || other.unwrap_bool());
		case 1:
			return LiteralInstance::abstract_int(lhs.unwrap_abstract_int() |
			                                     other.unwrap_abstract_int());
		case 3:
			return LiteralInstance::i32(lhs.unwrap_i32() | other.unwrap_i32());
		case 4:
			return LiteralInstance::u32(lhs.unwrap_u32() | other.unwrap_u32());
		default:
			return std::unexpected(err());
	}
}

/// Note: this is both the "bitwise AND" and "logical AND" operator.
[[nodiscard]] inline auto op_bitand(LiteralInstance const &self,
                                    LiteralInstance const &rhs)
    -> std::expected<LiteralInstance, Error> {
	auto const err = [&] {
		return error_binary(BinaryOperator::BitwiseAnd, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 0:
			return LiteralInstance::boolean(lhs.unwrap_bool() && other.unwrap_bool());
		case 1:
			return LiteralInstance::abstract_int(lhs.unwrap_abstract_int() &
			                                     other.unwrap_abstract_int());
		case 3:
			return LiteralInstance::i32(lhs.unwrap_i32() & other.unwrap_i32());
		case 4:
			return LiteralInstance::u32(lhs.unwrap_u32() & other.unwrap_u32());
		default:
			return std::unexpected(err());
	}
}

[[nodiscard]] inline auto op_bitxor(LiteralInstance const &self,
                                    LiteralInstance const &rhs)
    -> std::expected<LiteralInstance, Error> {
	auto const err = [&] {
		return error_binary(BinaryOperator::BitwiseXor, self.ty(), rhs.ty());
	};
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value() ||
	    converted->first.index() != converted->second.index()) {
		return std::unexpected(err());
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	switch (lhs.index()) {
		case 1:
			return LiteralInstance::abstract_int(lhs.unwrap_abstract_int() ^
			                                     other.unwrap_abstract_int());
		case 3:
			return LiteralInstance::i32(lhs.unwrap_i32() ^ other.unwrap_i32());
		case 4:
			return LiteralInstance::u32(lhs.unwrap_u32() ^ other.unwrap_u32());
		default:
			return std::unexpected(err());
	}
}

[[nodiscard]] inline auto op_shl(LiteralInstance const &self,
                                 LiteralInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<LiteralInstance, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::ShiftLeft, self.ty(), rhs.ty());
	};
	auto const converted = rhs.convert_to(Type::u32());
	if (!converted.has_value()) {
		return std::unexpected(err());
	}
	auto const r = converted->unwrap_u32();
	auto const checked = is_const_or_override(stage);

	// in const and override expressions, the shift must not overflow (all
	// discarded bits must be 0 in positive expressions and 1 in negative
	// expressions). Only abstract types can be shifted by more than the bit
	// width of the operand.
	switch (self.index()) {
		case 1: {
			auto const l = self.unwrap_abstract_int();
			if (r == 0U) {
				return self;  // shift by 0 is a no-op
			}
			if (r > 63U) {
				return LiteralInstance::abstract_int(
				    0);  // shifting that much returns 0
			}
			auto const msb_mask = ~std::uint64_t{0} << (63U - r);
			auto const msb_bits = static_cast<std::uint64_t>(l) & msb_mask;
			if (checked &&
			    ((l >= 0 && msb_bits != 0U) || (l < 0 && msb_bits != msb_mask))) {
				return std::unexpected(error_shl_overflow(r, self));
			}
			return LiteralInstance::abstract_int(
			    static_cast<std::int64_t>(static_cast<std::uint64_t>(l) << r));
		}
		case 3: {
			auto const l = self.unwrap_i32();
			// "the number of bits to shift is the value of e2, modulo the bit
			// width of e1"
			auto const rr = r % 32U;
			if (rr == 0U) {
				return self;
			}
			auto const msb_mask = ~std::uint32_t{0} << (31U - rr);
			auto const msb_bits = static_cast<std::uint32_t>(l) & msb_mask;
			if (checked &&
			    ((l >= 0 && msb_bits != 0U) || (l < 0 && msb_bits != msb_mask))) {
				return std::unexpected(error_shl_overflow(rr, self));
			}
			if (checked) {
				if (rr >= 32U) {
					return std::unexpected(error_shl_overflow(rr, self));
				}
				return LiteralInstance::i32(wrapping_shl(l, rr));
			}
			return LiteralInstance::i32(wrapping_shl(l, rr));
		}
		case 4: {
			auto const l = self.unwrap_u32();
			auto const rr = r % 32U;
			if (rr == 0U) {
				return self;
			}
			auto const msb_mask = ~std::uint32_t{0} << (32U - rr);
			auto const msb_bits = l & msb_mask;
			if (checked && msb_bits != 0U) {
				return std::unexpected(error_shl_overflow(rr, self));
			}
			if (checked && rr >= 32U) {
				return std::unexpected(error_shl_overflow(rr, self));
			}
			return LiteralInstance::u32(l << rr);
		}
		default:
			return std::unexpected(err());
	}
}

[[nodiscard]] inline auto op_shr(LiteralInstance const &self,
                                 LiteralInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<LiteralInstance, Error> {
	using namespace builtin_detail;
	auto const err = [&] {
		return error_binary(BinaryOperator::ShiftRight, self.ty(), rhs.ty());
	};
	auto const converted = rhs.convert_to(Type::u32());
	if (!converted.has_value()) {
		return std::unexpected(err());
	}
	auto const r = converted->unwrap_u32();
	auto const checked = is_const_or_override(stage);

	// shift by 0 is a no-op
	if (r == 0U) {
		return self;
	}

	// contrary to shl, it is not an error to overflow (discard non-zero bits).
	// But it is an error to shift by more than the bit width.
	switch (self.index()) {
		case 1: {
			// we shift twice because `x >> 64` panics with an overflow, and
			// `wrapping_shr` only allows `x >> 63`.
			auto const l = self.unwrap_abstract_int();
			auto const half = static_cast<std::int64_t>(l >> 1);
			return LiteralInstance::abstract_int(wrapping_shr(half, r - 1U));
		}
		case 3: {
			auto const l = self.unwrap_i32();
			if (checked && r >= 32U) {
				return std::unexpected(error_shr_overflow(r, self));
			}
			return LiteralInstance::i32(wrapping_shr(l, r));
		}
		case 4: {
			auto const l = self.unwrap_u32();
			if (checked && r >= 32U) {
				return std::unexpected(error_shr_overflow(r, self));
			}
			return LiteralInstance::u32(static_cast<std::uint32_t>(l) >> (r % 32U));
		}
		default:
			return std::unexpected(err());
	}
}

// -- pointer expressions --
// reference: <https://www.w3.org/TR/WGSL/#address-of-expr>
// reference: <https://www.w3.org/TR/WGSL/#indirection-expr>

[[nodiscard]] inline auto op_ref(Instance const &self)
    -> std::expected<Instance, Error> {
	auto const *const ref = std::get_if<RefInstance>(&self);
	if (ref == nullptr) {
		return std::unexpected(error_unary(UnaryOperator::AddressOf, self.ty()));
	}
	if (ref->space == AddressSpace::Handle) {
		// "It is a shader-creation error if AS is the handle address space."
		return std::unexpected(error_ptr_handle());
	}
	if (ref->ptr == nullptr) {
		return std::unexpected(error_invalid_reference());
	}
	if (ref->ptr->get().ty().is_vec() && !ref->view.is_whole()) {
		// "It is a shader-creation error if r is a reference to a vector
		// component."
		return std::unexpected(error_ptr_vec_comp());
	}
	return Instance{PtrInstance{*ref}};
}

[[nodiscard]] inline auto op_deref(Instance const &self)
    -> std::expected<Instance, Error> {
	auto const *const ptr = std::get_if<PtrInstance>(&self);
	if (ptr == nullptr) {
		return std::unexpected(error_unary(UnaryOperator::Indirection, self.ty()));
	}
	return Instance{ptr->ptr};
}

namespace builtin_detail {

/// Convert a fallible `LiteralInstance`/`VecInstance`/`MatInstance` into a
/// fallible `Instance`.
template <typename T>
[[nodiscard]] inline auto as_instance(std::expected<T, Error> res)
    -> std::expected<Instance, Error> {
	if (!res.has_value()) {
		return std::unexpected(res.error());
	}
	return Instance{std::move(*res)};
}

}  // namespace builtin_detail

// -- vec operators --

[[nodiscard]] inline auto op_not(VecInstance const &self)
    -> std::expected<VecInstance, Error> {
	return builtin_detail::compwise_unary(
	    self, [](LiteralInstance const &c) { return op_not(c); });
}

[[nodiscard]] inline auto op_neg(VecInstance const &self)
    -> std::expected<VecInstance, Error> {
	return builtin_detail::compwise_unary(
	    self, [](LiteralInstance const &c) { return op_neg(c); });
}

[[nodiscard]] inline auto op_add(VecInstance const &self,
                                 VecInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Addition, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_add(l, r, stage);
	    });
}

[[nodiscard]] inline auto op_sub(VecInstance const &self,
                                 VecInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Subtraction, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_sub(l, r, stage);
	    });
}

[[nodiscard]] inline auto op_mul(VecInstance const &self,
                                 VecInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_mul(l, r, stage);
	    });
}

[[nodiscard]] inline auto op_div(VecInstance const &self,
                                 VecInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Division, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_div(l, r, stage);
	    });
}

[[nodiscard]] inline auto op_rem(VecInstance const &self,
                                 VecInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Remainder, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_rem(l, r, stage);
	    });
}

[[nodiscard]] inline auto op_add_sca(VecInstance const &self,
                                     LiteralInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Addition, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    lhs, [&other, stage](LiteralInstance const &l) {
		    return op_add(l, other, stage);
	    });
}

[[nodiscard]] inline auto op_sub_sca(VecInstance const &self,
                                     LiteralInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Subtraction, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    lhs, [&other, stage](LiteralInstance const &l) {
		    return op_sub(l, other, stage);
	    });
}

[[nodiscard]] inline auto op_mul_sca(VecInstance const &self,
                                     LiteralInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    lhs, [&other, stage](LiteralInstance const &l) {
		    return op_mul(l, other, stage);
	    });
}

[[nodiscard]] inline auto op_div_sca(VecInstance const &self,
                                     LiteralInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Division, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    lhs, [&other, stage](LiteralInstance const &l) {
		    return op_div(l, other, stage);
	    });
}

[[nodiscard]] inline auto op_rem_sca(VecInstance const &self,
                                     LiteralInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Remainder, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    lhs, [&other, stage](LiteralInstance const &l) {
		    return op_rem(l, other, stage);
	    });
}

// -- vec comparisons --

[[nodiscard]] inline auto op_eq(VecInstance const &self, VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Equality, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [](LiteralInstance const &l,
			   LiteralInstance const &r) -> std::expected<LiteralInstance, Error> {
		    auto const res = op_eq(l, r);
		    if (!res.has_value()) {
			    return std::unexpected(res.error());
		    }
		    return LiteralInstance::boolean(*res);
	    });
}

[[nodiscard]] inline auto op_ne(VecInstance const &self, VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Inequality, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [](LiteralInstance const &l,
			   LiteralInstance const &r) -> std::expected<LiteralInstance, Error> {
		    auto const res = op_ne(l, r);
		    if (!res.has_value()) {
			    return std::unexpected(res.error());
		    }
		    return LiteralInstance::boolean(*res);
	    });
}

[[nodiscard]] inline auto op_lt(VecInstance const &self, VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::LessThan, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [](LiteralInstance const &l,
			   LiteralInstance const &r) -> std::expected<LiteralInstance, Error> {
		    auto const res = op_lt(l, r);
		    if (!res.has_value()) {
			    return std::unexpected(res.error());
		    }
		    return LiteralInstance::boolean(*res);
	    });
}

[[nodiscard]] inline auto op_le(VecInstance const &self, VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::LessThanEqual, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [](LiteralInstance const &l,
			   LiteralInstance const &r) -> std::expected<LiteralInstance, Error> {
		    auto const res = op_le(l, r);
		    if (!res.has_value()) {
			    return std::unexpected(res.error());
		    }
		    return LiteralInstance::boolean(*res);
	    });
}

[[nodiscard]] inline auto op_gt(VecInstance const &self, VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::GreaterThan, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [](LiteralInstance const &l,
			   LiteralInstance const &r) -> std::expected<LiteralInstance, Error> {
		    auto const res = op_gt(l, r);
		    if (!res.has_value()) {
			    return std::unexpected(res.error());
		    }
		    return LiteralInstance::boolean(*res);
	    });
}

[[nodiscard]] inline auto op_ge(VecInstance const &self, VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::GreaterThanEqual, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [](LiteralInstance const &l,
			   LiteralInstance const &r) -> std::expected<LiteralInstance, Error> {
		    auto const res = op_ge(l, r);
		    if (!res.has_value()) {
			    return std::unexpected(res.error());
		    }
		    return LiteralInstance::boolean(*res);
	    });
}

// -- vec bit expressions --

[[nodiscard]] inline auto op_bitnot(VecInstance const &self)
    -> std::expected<VecInstance, Error> {
	return builtin_detail::compwise_unary(
	    self, [](LiteralInstance const &c) { return op_bitnot(c); });
}

/// Note: this is both the "bitwise OR" and "logical OR" operator.
[[nodiscard]] inline auto op_bitor(VecInstance const &self,
                                   VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	return builtin_detail::compwise_binary(
	    self, rhs, [](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_bitor(l, r);
	    });
}

/// Note: this is both the "bitwise AND" and "logical AND" operator.
[[nodiscard]] inline auto op_bitand(VecInstance const &self,
                                    VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	return builtin_detail::compwise_binary(
	    self, rhs, [](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_bitand(l, r);
	    });
}

[[nodiscard]] inline auto op_bitxor(VecInstance const &self,
                                    VecInstance const &rhs)
    -> std::expected<VecInstance, Error> {
	return builtin_detail::compwise_binary(
	    self, rhs, [](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_bitxor(l, r);
	    });
}

[[nodiscard]] inline auto op_shl(VecInstance const &self,
                                 VecInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	return builtin_detail::compwise_binary(
	    self, rhs, [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_shl(l, r, stage);
	    });
}

[[nodiscard]] inline auto op_shr(VecInstance const &self,
                                 VecInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	return builtin_detail::compwise_binary(
	    self, rhs, [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_shr(l, r, stage);
	    });
}

/// Dot product of two vectors (parity with `VecInstance::dot`).
///
/// Warning: this function does not check operand types.
[[nodiscard]] inline auto dot(VecInstance const &self,
                              VecInstance const &rhs,
                              ShaderStage stage)
    -> std::expected<LiteralInstance, Error> {
	auto const products = builtin_detail::compwise_binary(
	    self, rhs, [stage](LiteralInstance const &a, LiteralInstance const &b) {
		    return op_mul(a, b, stage);
	    });
	if (!products.has_value()) {
		return std::unexpected(products.error());
	}
	if (products->components.empty()) {
		return std::unexpected(error_unreachable());
	}
	auto first = std::get_if<LiteralInstance>(&products->components.front());
	if (first == nullptr) {
		return std::unexpected(error_unreachable());
	}
	std::expected<LiteralInstance, Error> acc = *first;
	for (std::size_t i = 1; i < products->components.size(); ++i) {
		if (!acc.has_value()) {
			return acc;
		}
		auto const *const next =
		    std::get_if<LiteralInstance>(&products->components[i]);
		if (next == nullptr) {
			return std::unexpected(error_unreachable());
		}
		acc = op_add(*acc, *next, stage);
	}
	return acc;
}

// -- literal (scalar) with vec/mat --

// forward declaration: the mat overload is defined below
[[nodiscard]] inline auto op_mul_sca(MatInstance const &self,
                                     LiteralInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<MatInstance, Error>;

[[nodiscard]] inline auto op_add_vec(LiteralInstance const &self,
                                     VecInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	return op_add_sca(rhs, self, stage);
}

[[nodiscard]] inline auto op_sub_vec(LiteralInstance const &self,
                                     VecInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Subtraction, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    other, [&lhs, stage](LiteralInstance const &r) {
		    return op_sub(lhs, r, stage);
	    });
}

[[nodiscard]] inline auto op_mul_vec(LiteralInstance const &self,
                                     VecInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	return op_mul_sca(rhs, self, stage);
}

[[nodiscard]] inline auto op_div_vec(LiteralInstance const &self,
                                     VecInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Division, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    other, [&lhs, stage](LiteralInstance const &r) {
		    return op_div(lhs, r, stage);
	    });
}

[[nodiscard]] inline auto op_rem_vec(LiteralInstance const &self,
                                     VecInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Remainder, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    other, [&lhs, stage](LiteralInstance const &r) {
		    return op_rem(lhs, r, stage);
	    });
}

[[nodiscard]] inline auto op_mul_mat(LiteralInstance const &self,
                                     MatInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<MatInstance, Error> {
	return op_mul_sca(rhs, self, stage);
}

// -- mat operators --

/// Transpose a matrix (parity with `MatInstance::transpose`).
[[nodiscard]] inline auto transpose(MatInstance const &self) -> MatInstance {
	std::vector<Instance> columns;
	for (std::size_t j = 0; j < self.r(); ++j) {
		std::vector<Instance> components;
		for (std::size_t i = 0; i < self.c(); ++i) {
			auto const *const component = self.get(i, j);
			if (component == nullptr) {
				continue;
			}
			components.push_back(*component);
		}
		columns.push_back(Instance{VecInstance{std::move(components)}});
	}
	return MatInstance{std::move(columns)};
}

[[nodiscard]] inline auto op_add(MatInstance const &self,
                                 MatInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<MatInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Addition, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_add(l, r, stage);
	    });
}

[[nodiscard]] inline auto op_sub(MatInstance const &self,
                                 MatInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<MatInstance, Error> {
	auto const converted = builtin_detail::convert_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Subtraction, self.ty(), rhs.ty()));
	}
	return builtin_detail::compwise_binary(
	    converted->first, converted->second,
	    [stage](LiteralInstance const &l, LiteralInstance const &r) {
		    return op_sub(l, r, stage);
	    });
}

[[nodiscard]] inline auto op_mul_sca(MatInstance const &self,
                                     LiteralInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<MatInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	return builtin_detail::compwise_unary(
	    lhs, [&other, stage](LiteralInstance const &l) {
		    return op_mul(l, other, stage);
	    });
}

[[nodiscard]] inline auto op_mul_vec(MatInstance const &self,
                                     VecInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty()));
	}
	auto const &lhs = converted->first;
	auto const &other = converted->second;
	if (lhs.c() != other.n()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty()));
	}
	std::expected<VecInstance, Error> acc = std::unexpected(error_unreachable());
	for (std::size_t i = 0; i < lhs.c(); ++i) {
		auto const *const col = lhs.col(i);
		auto const *const comp = other.get(i);
		if (col == nullptr || comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const vec = std::get_if<VecInstance>(col);
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (vec == nullptr || lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto scaled = op_mul_sca(*vec, *lit, stage);
		if (!scaled.has_value()) {
			return std::unexpected(scaled.error());
		}
		if (i == 0) {
			acc = *scaled;
			continue;
		}
		if (!acc.has_value()) {
			return acc;
		}
		acc = op_add(*acc, *scaled, stage);
	}
	return acc;
}

[[nodiscard]] inline auto op_mul(MatInstance const &self,
                                 MatInstance const &rhs,
                                 ShaderStage stage)
    -> std::expected<MatInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty()));
	}
	auto const lhs = transpose(converted->first);
	auto const &other = converted->second;

	std::vector<Instance> columns;
	for (std::size_t j = 0; j < other.c(); ++j) {
		auto const *const col = other.col(j);
		if (col == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const col_vec = std::get_if<VecInstance>(col);
		if (col_vec == nullptr) {
			return std::unexpected(error_unreachable());
		}
		std::vector<Instance> components;
		for (std::size_t i = 0; i < lhs.c(); ++i) {
			auto const *const row = lhs.col(i);
			if (row == nullptr) {
				return std::unexpected(error_unreachable());
			}
			auto const *const row_vec = std::get_if<VecInstance>(row);
			if (row_vec == nullptr) {
				return std::unexpected(error_unreachable());
			}
			auto const res = dot(*col_vec, *row_vec, stage);
			if (!res.has_value()) {
				return std::unexpected(res.error());
			}
			components.push_back(Instance{*res});
		}
		columns.push_back(Instance{VecInstance{std::move(components)}});
	}
	return MatInstance{std::move(columns)};
}

[[nodiscard]] inline auto op_mul_mat(VecInstance const &self,
                                     MatInstance const &rhs,
                                     ShaderStage stage)
    -> std::expected<VecInstance, Error> {
	auto const converted = builtin_detail::convert_inner_pair(self, rhs);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty()));
	}
	auto const &vec = converted->first;
	auto const mat = transpose(converted->second);
	if (vec.n() != mat.c()) {
		return std::unexpected(
		    error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty()));
	}

	std::expected<VecInstance, Error> acc = std::unexpected(error_unreachable());
	for (std::size_t i = 0; i < vec.n(); ++i) {
		auto const *const comp = vec.get(i);
		auto const *const column = mat.col(i);
		if (comp == nullptr || column == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		auto const *const column_vec = std::get_if<VecInstance>(column);
		if (lit == nullptr || column_vec == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto scaled = op_mul_sca(*column_vec, *lit, stage);
		if (!scaled.has_value()) {
			return std::unexpected(scaled.error());
		}
		if (i == 0) {
			acc = *scaled;
			continue;
		}
		if (!acc.has_value()) {
			return acc;
		}
		acc = op_add(*acc, *scaled, stage);
	}
	return acc;
}

// -- instance operators --

[[nodiscard]] inline auto op_not(Instance const &self)
    -> std::expected<Instance, Error> {
	if (auto const *const lit = std::get_if<LiteralInstance>(&self)) {
		return builtin_detail::as_instance(op_not(*lit));
	}
	if (auto const *const vec = std::get_if<VecInstance>(&self)) {
		return builtin_detail::as_instance(op_not(*vec));
	}
	return std::unexpected(
	    error_unary(UnaryOperator::LogicalNegation, self.ty()));
}

[[nodiscard]] inline auto op_neg(Instance const &self)
    -> std::expected<Instance, Error> {
	if (auto const *const lit = std::get_if<LiteralInstance>(&self)) {
		return builtin_detail::as_instance(op_neg(*lit));
	}
	if (auto const *const vec = std::get_if<VecInstance>(&self)) {
		return builtin_detail::as_instance(op_neg(*vec));
	}
	return std::unexpected(error_unary(UnaryOperator::Negation, self.ty()));
}

[[nodiscard]] inline auto op_or(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return builtin_detail::as_instance(op_or(*lhs_lit, *rhs_lit));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::ShortCircuitOr, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_and(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		// NOTE: wgsl-types calls `op_or` here, which evaluates `a && b` as
		// `a || b`. That is an upstream bug; this port evaluates the
		// conjunction instead of reproducing it.
		return builtin_detail::as_instance(op_and(*lhs_lit, *rhs_lit));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::ShortCircuitAnd, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_add(Instance const &self,
                                 Instance const &rhs,
                                 ShaderStage stage)
    -> std::expected<Instance, Error> {
	using builtin_detail::as_instance;
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return as_instance(op_add(*lhs_lit, *rhs_lit, stage));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_lit != nullptr) {
		return as_instance(op_add_sca(*lhs_vec, *rhs_lit, stage));
	}
	if (lhs_lit != nullptr && rhs_vec != nullptr) {
		return as_instance(op_add_vec(*lhs_lit, *rhs_vec, stage));
	}
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return as_instance(op_add(*lhs_vec, *rhs_vec, stage));
	}
	auto const *const lhs_mat = std::get_if<MatInstance>(&self);
	auto const *const rhs_mat = std::get_if<MatInstance>(&rhs);
	if (lhs_mat != nullptr && rhs_mat != nullptr) {
		return as_instance(op_add(*lhs_mat, *rhs_mat, stage));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::Addition, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_sub(Instance const &self,
                                 Instance const &rhs,
                                 ShaderStage stage)
    -> std::expected<Instance, Error> {
	using builtin_detail::as_instance;
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return as_instance(op_sub(*lhs_lit, *rhs_lit, stage));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_lit != nullptr) {
		return as_instance(op_sub_sca(*lhs_vec, *rhs_lit, stage));
	}
	if (lhs_lit != nullptr && rhs_vec != nullptr) {
		return as_instance(op_sub_vec(*lhs_lit, *rhs_vec, stage));
	}
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return as_instance(op_sub(*lhs_vec, *rhs_vec, stage));
	}
	auto const *const lhs_mat = std::get_if<MatInstance>(&self);
	auto const *const rhs_mat = std::get_if<MatInstance>(&rhs);
	if (lhs_mat != nullptr && rhs_mat != nullptr) {
		return as_instance(op_sub(*lhs_mat, *rhs_mat, stage));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::Subtraction, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_mul(Instance const &self,
                                 Instance const &rhs,
                                 ShaderStage stage)
    -> std::expected<Instance, Error> {
	using builtin_detail::as_instance;
	auto const err = [&] {
		return error_binary(BinaryOperator::Multiplication, self.ty(), rhs.ty());
	};
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return as_instance(op_mul(*lhs_lit, *rhs_lit, stage));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_lit != nullptr) {
		return as_instance(op_mul_sca(*lhs_vec, *rhs_lit, stage));
	}
	if (lhs_lit != nullptr && rhs_vec != nullptr) {
		return as_instance(op_mul_vec(*lhs_lit, *rhs_vec, stage));
	}
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return as_instance(op_mul(*lhs_vec, *rhs_vec, stage));
	}
	auto const *const lhs_mat = std::get_if<MatInstance>(&self);
	auto const *const rhs_mat = std::get_if<MatInstance>(&rhs);
	if (lhs_mat != nullptr && rhs_lit != nullptr) {
		return as_instance(op_mul_sca(*lhs_mat, *rhs_lit, stage));
	}
	if (lhs_lit != nullptr && rhs_mat != nullptr) {
		return as_instance(op_mul_mat(*lhs_lit, *rhs_mat, stage));
	}
	if (lhs_mat != nullptr && rhs_vec != nullptr) {
		return as_instance(op_mul_vec(*lhs_mat, *rhs_vec, stage));
	}
	if (lhs_vec != nullptr && rhs_mat != nullptr) {
		return as_instance(op_mul_mat(*lhs_vec, *rhs_mat, stage));
	}
	if (lhs_mat != nullptr && rhs_mat != nullptr) {
		return as_instance(op_mul(*lhs_mat, *rhs_mat, stage));
	}
	return std::unexpected(err());
}

[[nodiscard]] inline auto op_div(Instance const &self,
                                 Instance const &rhs,
                                 ShaderStage stage)
    -> std::expected<Instance, Error> {
	using builtin_detail::as_instance;
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return as_instance(op_div(*lhs_lit, *rhs_lit, stage));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_vec != nullptr) {
		auto const res = builtin_detail::compwise_unary(
		    *rhs_vec, [&lhs_lit, stage](LiteralInstance const &k) {
			    return op_div(*lhs_lit, k, stage);
		    });
		return as_instance(res);
	}
	if (lhs_vec != nullptr && rhs_lit != nullptr) {
		auto const res = builtin_detail::compwise_unary(
		    *lhs_vec, [&rhs_lit, stage](LiteralInstance const &k) {
			    return op_div(k, *rhs_lit, stage);
		    });
		return as_instance(res);
	}
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return as_instance(op_div(*lhs_vec, *rhs_vec, stage));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::Division, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_rem(Instance const &self,
                                 Instance const &rhs,
                                 ShaderStage stage)
    -> std::expected<Instance, Error> {
	using builtin_detail::as_instance;
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return as_instance(op_rem(*lhs_lit, *rhs_lit, stage));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_vec != nullptr) {
		auto const res = builtin_detail::compwise_unary(
		    *rhs_vec, [&lhs_lit, stage](LiteralInstance const &k) {
			    return op_rem(*lhs_lit, k, stage);
		    });
		return as_instance(res);
	}
	if (lhs_vec != nullptr && rhs_lit != nullptr) {
		auto const res = builtin_detail::compwise_unary(
		    *lhs_vec, [&rhs_lit, stage](LiteralInstance const &k) {
			    return op_rem(k, *rhs_lit, stage);
		    });
		return as_instance(res);
	}
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return as_instance(op_rem(*lhs_vec, *rhs_vec, stage));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::Remainder, self.ty(), rhs.ty()));
}

// -- instance comparisons --

[[nodiscard]] inline auto op_eq(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		auto const res = op_eq(*lhs_lit, *rhs_lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{LiteralInstance::boolean(*res)};
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_eq(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::Equality, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_ne(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		auto const res = op_ne(*lhs_lit, *rhs_lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{LiteralInstance::boolean(*res)};
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_ne(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::Inequality, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_lt(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		auto const res = op_lt(*lhs_lit, *rhs_lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{LiteralInstance::boolean(*res)};
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_lt(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::LessThan, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_le(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		auto const res = op_le(*lhs_lit, *rhs_lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{LiteralInstance::boolean(*res)};
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_le(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::LessThanEqual, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_gt(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		auto const res = op_gt(*lhs_lit, *rhs_lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{LiteralInstance::boolean(*res)};
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_gt(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::GreaterThan, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_ge(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		auto const res = op_ge(*lhs_lit, *rhs_lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{LiteralInstance::boolean(*res)};
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_ge(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::GreaterThanEqual, self.ty(), rhs.ty()));
}

// -- instance bit expressions --

[[nodiscard]] inline auto op_bitnot(Instance const &self)
    -> std::expected<Instance, Error> {
	if (auto const *const lit = std::get_if<LiteralInstance>(&self)) {
		return builtin_detail::as_instance(op_bitnot(*lit));
	}
	if (auto const *const vec = std::get_if<VecInstance>(&self)) {
		return builtin_detail::as_instance(op_bitnot(*vec));
	}
	return std::unexpected(
	    error_unary(UnaryOperator::BitwiseComplement, self.ty()));
}

[[nodiscard]] inline auto op_bitor(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return builtin_detail::as_instance(op_bitor(*lhs_lit, *rhs_lit));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_bitor(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::BitwiseOr, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_bitand(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return builtin_detail::as_instance(op_bitand(*lhs_lit, *rhs_lit));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_bitand(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::BitwiseAnd, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_bitxor(Instance const &self, Instance const &rhs)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return builtin_detail::as_instance(op_bitxor(*lhs_lit, *rhs_lit));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_bitxor(*lhs_vec, *rhs_vec));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::BitwiseXor, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_shl(Instance const &self,
                                 Instance const &rhs,
                                 ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return builtin_detail::as_instance(op_shl(*lhs_lit, *rhs_lit, stage));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_shl(*lhs_vec, *rhs_vec, stage));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::ShiftLeft, self.ty(), rhs.ty()));
}

[[nodiscard]] inline auto op_shr(Instance const &self,
                                 Instance const &rhs,
                                 ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const *const lhs_lit = std::get_if<LiteralInstance>(&self);
	auto const *const rhs_lit = std::get_if<LiteralInstance>(&rhs);
	if (lhs_lit != nullptr && rhs_lit != nullptr) {
		return builtin_detail::as_instance(op_shr(*lhs_lit, *rhs_lit, stage));
	}
	auto const *const lhs_vec = std::get_if<VecInstance>(&self);
	auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
	if (lhs_vec != nullptr && rhs_vec != nullptr) {
		return builtin_detail::as_instance(op_shr(*lhs_vec, *rhs_vec, stage));
	}
	return std::unexpected(
	    error_binary(BinaryOperator::ShiftRight, self.ty(), rhs.ty()));
}

// -----------------------
// 8. constructors (ctor.rs)
// -----------------------
// reference: <https://www.w3.org/TR/WGSL/#constructor-builtin-function>

/// Check if a function name could correspond to a built-in constructor
/// function.
///
/// Warning: WGSL allows shadowing built-in functions. Check that a
/// user-defined function does not shadow the built-in one.
[[nodiscard]] inline auto is_ctor(std::string_view name) -> bool {
	static constexpr std::array<std::string_view, 18> CTORS = {
	    "array",  "bool",   "i32",    "u32",    "f32",    "f16",
	    "mat2x2", "mat2x3", "mat2x4", "mat3x2", "mat3x3", "mat3x4",
	    "mat4x2", "mat4x3", "mat4x4", "vec2",   "vec3",   "vec4"};
	for (auto const ctor : CTORS) {
		if (name == ctor) {
			return true;
		}
	}
	return false;
}

/// `array<T,N>()` constructor (wgsl-types `ctor::array_t`).
[[nodiscard]] inline auto ctor_array_t(Type const &tplt_ty,
                                       std::size_t tplt_n,
                                       std::span<Instance const> args)
    -> std::expected<Instance, Error> {
	std::vector<Instance> converted;
	converted.reserve(args.size());
	for (auto const &arg : args) {
		auto const value = arg.convert_to(tplt_ty);
		if (!value.has_value()) {
			return std::unexpected(error_param_type(tplt_ty, arg.ty()));
		}
		converted.push_back(*value);
	}
	if (converted.size() != tplt_n) {
		return std::unexpected(
		    error_param_count("array", tplt_n, converted.size()));
	}
	return Instance{ArrayInstance{std::move(converted), false}};
}

/// `array()` constructor (wgsl-types `ctor::array`).
[[nodiscard]] inline auto ctor_array(std::span<Instance const> args)
    -> std::expected<Instance, Error> {
	if (args.empty()) {
		return std::unexpected(
		    error_builtin("array constructor expects at least 1 argument"));
	}
	auto const converted = convert_all(args);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("array elements are incompatible"));
	}
	return Instance{ArrayInstance{*converted, false}};
}

/// `bool()` constructor (wgsl-types `ctor::bool`).
[[nodiscard]] inline auto ctor_bool(Instance const &a1)
    -> std::expected<Instance, Error> {
	auto const *const lit = std::get_if<LiteralInstance>(&a1);
	if (lit == nullptr) {
		return std::unexpected(
		    error_builtin("bool constructor expects a scalar argument"));
	}
	auto const zero = LiteralInstance::zero_value(lit->ty());
	if (!zero.has_value()) {
		return std::unexpected(zero.error());
	}
	return Instance{LiteralInstance::boolean(*lit != *zero)};
}

/// `i32()` constructor (wgsl-types `ctor::i32`).
[[nodiscard]] inline auto ctor_i32(Instance const &a1)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const *const lit = std::get_if<LiteralInstance>(&a1);
	if (lit == nullptr) {
		return std::unexpected(
		    error_builtin("i32 constructor expects a scalar argument"));
	}
	constexpr auto MAX = std::numeric_limits<std::int32_t>::max();
	constexpr auto MIN = std::numeric_limits<std::int32_t>::min();
	std::optional<std::int32_t> value;
	switch (lit->index()) {
		case 0:
			value = lit->unwrap_bool() ? 1 : 0;
			break;
		case 1: {  // identity if representable
			auto const n = lit->unwrap_abstract_int();
			if (n >= MIN && n <= static_cast<std::int64_t>(MAX)) {
				value = static_cast<std::int32_t>(n);
			}
			break;
		}
		case 2:  // rounding towards 0
			value = saturating_i32(lit->unwrap_abstract_float());
			break;
		case 3:  // identity operation
			value = lit->unwrap_i32();
			break;
		case 4:  // reinterpretation of bits
			value = std::bit_cast<std::int32_t>(lit->unwrap_u32());
			break;
		case 5:  // rounding towards 0 AND representable in f32
			value = std::min(saturating_i32(lit->unwrap_f32()), 2147483520);
			break;
		default:  // rounding towards 0 AND representable in f16
			value =
			    std::clamp(saturating_i32(lit->unwrap_f16().to_f32()), -65504, 65504);
			break;
	}
	if (!value.has_value()) {
		return std::unexpected(error_conv_overflow(*lit, Type::i32()));
	}
	return Instance{LiteralInstance::i32(*value)};
}

/// `u32()` constructor (wgsl-types `ctor::u32`).
[[nodiscard]] inline auto ctor_u32(Instance const &a1)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const *const lit = std::get_if<LiteralInstance>(&a1);
	if (lit == nullptr) {
		return std::unexpected(
		    error_builtin("u32 constructor expects a scalar argument"));
	}
	constexpr auto MAX = std::numeric_limits<std::uint32_t>::max();
	std::optional<std::uint32_t> value;
	switch (lit->index()) {
		case 0:
			value = lit->unwrap_bool() ? 1U : 0U;
			break;
		case 1: {  // identity if representable
			auto const n = lit->unwrap_abstract_int();
			if (n >= 0 && static_cast<std::uint64_t>(n) <= MAX) {
				value = static_cast<std::uint32_t>(n);
			}
			break;
		}
		case 2:  // rounding towards 0
			value = saturating_u32(lit->unwrap_abstract_float());
			break;
		case 3:  // reinterpretation of bits
			value = std::bit_cast<std::uint32_t>(lit->unwrap_i32());
			break;
		case 4:  // identity operation
			value = lit->unwrap_u32();
			break;
		case 5:  // rounding towards 0 AND representable in f32
			value = std::min(saturating_u32(lit->unwrap_f32()), 4294967040U);
			break;
		default:  // rounding towards 0 AND representable in f16
			value = std::min(saturating_u32(lit->unwrap_f16().to_f32()), 65504U);
			break;
	}
	if (!value.has_value()) {
		return std::unexpected(error_conv_overflow(*lit, Type::u32()));
	}
	return Instance{LiteralInstance::u32(*value)};
}

/// `f32()` constructor (wgsl-types `ctor::f32`).
[[nodiscard]] inline auto ctor_f32(Instance const &a1, ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const *const lit = std::get_if<LiteralInstance>(&a1);
	if (lit == nullptr) {
		return std::unexpected(
		    error_builtin("f32 constructor expects a scalar argument"));
	}
	std::optional<float> value;
	switch (lit->index()) {
		case 0:
			value = lit->unwrap_bool() ? 1.0F : 0.0F;
			break;
		case 1:  // i64 never leaves f32's finite range
			value = static_cast<float>(lit->unwrap_abstract_int());
			break;
		case 2: {
			// shader-creation error if it overflows f32's finite range
			// during const-eval. NOTE: NaN is out of range, like Rust's
			// `(min..=max).contains(&n)`.
			auto const n = lit->unwrap_abstract_float();
			auto const in_range =
			    n >= static_cast<double>(std::numeric_limits<float>::lowest()) &&
			    n <= static_cast<double>(std::numeric_limits<float>::max());
			if (stage == ShaderStage::Const && !in_range) {
				value = std::nullopt;
			} else {
				value = static_cast<float>(n);
			}
			break;
		}
		case 3:  // i32 never leaves f32's finite range
			value = static_cast<float>(lit->unwrap_i32());
			break;
		case 4:  // u32 never leaves f32's finite range
			value = static_cast<float>(lit->unwrap_u32());
			break;
		case 5:  // identity operation
			value = lit->unwrap_f32();
			break;
		default:  // exactly representable
			value = lit->unwrap_f16().to_f32();
			break;
	}
	if (!value.has_value()) {
		return std::unexpected(error_conv_overflow(*lit, Type::f32()));
	}
	return Instance{LiteralInstance::f32(*value)};
}

/// `f16()` constructor (wgsl-types `ctor::f16`).
[[nodiscard]] inline auto ctor_f16(Instance const &a1, ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const *const lit = std::get_if<LiteralInstance>(&a1);
	if (lit == nullptr) {
		return std::unexpected(
		    error_builtin("f16 constructor expects a scalar argument"));
	}
	// `f16::MIN`/`f16::MAX` expressed in the source type.
	constexpr auto MIN_I64 = std::int64_t{-65504};
	constexpr auto MAX_I64 = std::int64_t{65504};
	constexpr auto MAX_U32 = std::uint32_t{65504};
	constexpr auto MIN_F32 = -65504.0F;
	constexpr auto MAX_F32 = 65504.0F;
	constexpr auto MIN_F64 = -65504.0;
	constexpr auto MAX_F64 = 65504.0;
	auto const checked = stage == ShaderStage::Const;
	std::optional<f16> value;
	switch (lit->index()) {
		case 0:
			value = lit->unwrap_bool() ? f16::from_f32(1.0F) : f16::from_f32(0.0F);
			break;
		case 1: {
			auto const n = lit->unwrap_abstract_int();
			if (checked && (n < MIN_I64 || n > MAX_I64)) {
				value = std::nullopt;
			} else {
				value = f16::from_f32(static_cast<float>(n));
			}
			break;
		}
		case 2: {
			auto const n = lit->unwrap_abstract_float();
			if (checked && !(n >= MIN_F64 && n <= MAX_F64)) {
				value = std::nullopt;
			} else {
				value = f16::from_f32(static_cast<float>(n));
			}
			break;
		}
		case 3: {
			auto const n = lit->unwrap_i32();
			if (checked && (n < MIN_I64 || n > MAX_I64)) {
				value = std::nullopt;
			} else {
				value = f16::from_f32(static_cast<float>(n));
			}
			break;
		}
		case 4: {
			auto const n = lit->unwrap_u32();
			if (checked && n > MAX_U32) {
				value = std::nullopt;
			} else {
				value = f16::from_f32(static_cast<float>(n));
			}
			break;
		}
		case 5: {
			auto const n = lit->unwrap_f32();
			if (checked && !(n >= MIN_F32 && n <= MAX_F32)) {
				value = std::nullopt;
			} else {
				value = f16::from_f32(n);
			}
			break;
		}
		default:  // identity operation
			value = lit->unwrap_f16();
			break;
	}
	if (!value.has_value()) {
		return std::unexpected(error_conv_overflow(*lit, Type::half()));
	}
	return Instance{LiteralInstance::half(*value)};
}

namespace builtin_detail {

/// The `matCxR`/`vecN` parameter-name spelling used by `Error::ParamCount`.
[[nodiscard]] inline auto mat_name(std::size_t c, std::size_t r)
    -> std::string {
	return "mat" + std::to_string(c) + "x" + std::to_string(r);
}

/// Convert every argument instance to `ty`.
[[nodiscard]] inline auto convert_all_or_type_error(
    std::span<Instance const> args,
    Type const &ty) -> std::expected<std::vector<Instance>, Error> {
	std::vector<Instance> converted;
	converted.reserve(args.size());
	for (auto const &arg : args) {
		auto const value = arg.convert_to(ty);
		if (!value.has_value()) {
			return std::unexpected(error_param_type(ty, arg.ty()));
		}
		converted.push_back(*value);
	}
	return converted;
}

}  // namespace builtin_detail

/// `matCxR<T>()` constructor (wgsl-types `ctor::mat_t`).
///
/// Expects `tplt_ty` to be valid (a float).
[[nodiscard]] inline auto ctor_mat_t(std::size_t c,
                                     std::size_t r,
                                     Type const &tplt_ty,
                                     std::span<Instance const> args,
                                     ShaderStage stage)
    -> std::expected<Instance, Error> {
	// overload 1: mat conversion constructor
	if (args.size() == 1) {
		if (auto const *const m = std::get_if<MatInstance>(&args[0])) {
			auto const ty = Type::mat(c, r, tplt_ty);
			if (m->c() != c || m->r() != r) {
				return std::unexpected(error_conversion(m->ty(), ty));
			}
			std::expected<Instance, Error> (*conv_fn)(Instance const &, ShaderStage) =
			    nullptr;
			if (tplt_ty.is_f32()) {
				conv_fn = &ctor_f32;
			} else if (tplt_ty.is_f16()) {
				conv_fn = &ctor_f16;
			} else {
				return std::unexpected(
				    error_builtin("matrix type must be a f32 or f16"));
			}
			std::vector<Instance> columns;
			for (std::size_t i = 0; i < m->c(); ++i) {
				auto const *const col = m->col(i);
				if (col == nullptr) {
					return std::unexpected(error_unreachable());
				}
				auto const *const vec = std::get_if<VecInstance>(col);
				if (vec == nullptr) {
					return std::unexpected(error_unreachable());
				}
				std::vector<Instance> components;
				for (std::size_t j = 0; j < vec->n(); ++j) {
					auto const *const comp = vec->get(j);
					if (comp == nullptr) {
						return std::unexpected(error_unreachable());
					}
					auto const res = conv_fn(*comp, stage);
					if (!res.has_value()) {
						return std::unexpected(res.error());
					}
					components.push_back(*res);
				}
				columns.push_back(Instance{VecInstance{std::move(components)}});
			}
			return Instance{MatInstance{std::move(columns)}};
		}
	}

	if (args.empty()) {
		return std::unexpected(
		    error_builtin("matrix constructor expects arguments"));
	}
	auto const ty0 = args.front().ty();
	auto const ty = ty0.convert_inner_to(tplt_ty);
	if (!ty.has_value()) {
		return std::unexpected(error_conversion(ty0.inner_ty(), tplt_ty));
	}
	auto const converted = builtin_detail::convert_all_or_type_error(args, *ty);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("matrix components are incompatible"));
	}

	if (ty->is_vec()) {
		// overload 2: mat from column vectors
		if (ty->vec_n() != r) {
			return std::unexpected(
			    error_builtin("column vector dimension does not match matrix row "
					              "dimension"));
		}
		if (converted->size() != c) {
			return std::unexpected(error_param_count(builtin_detail::mat_name(c, r),
			                                         c, converted->size()));
		}
		return Instance{MatInstance{*converted}};
	}
	if (ty->is_float()) {
		// overload 3: mat from float values
		if (converted->size() != c * r) {
			return std::unexpected(error_param_count(builtin_detail::mat_name(c, r),
			                                         c * r, converted->size()));
		}
		std::vector<Instance> columns;
		for (std::size_t i = 0; i < c; ++i) {
			std::vector<Instance> components;
			for (std::size_t j = 0; j < r; ++j) {
				components.push_back((*converted)[(i * r) + j]);
			}
			columns.push_back(Instance{VecInstance{std::move(components)}});
		}
		return Instance{MatInstance{std::move(columns)}};
	}
	return std::unexpected(error_builtin(
	    "matrix constructor expects float or vector of float arguments"));
}

/// `matCxR()` constructor (wgsl-types `ctor::mat`).
[[nodiscard]] inline auto ctor_mat(std::size_t c,
                                   std::size_t r,
                                   std::span<Instance const> args)
    -> std::expected<Instance, Error> {
	// overload 1: mat conversion constructor
	if (args.size() == 1) {
		if (auto const *const m = std::get_if<MatInstance>(&args[0])) {
			if (m->c() != c || m->r() != r) {
				return std::unexpected(
				    error_conversion(m->ty(), Type::mat(c, r, m->inner_ty())));
			}
			// note: `matCxR(e: matCxR<S>) -> matCxR<S>` is a no-op
			return Instance{*m};
		}
	}

	if (args.empty()) {
		return std::unexpected(
		    error_builtin("zero-value matrix constructor requires a template"));
	}
	std::vector<Type> tys;
	tys.reserve(args.size());
	for (auto const &arg : args) {
		tys.push_back(arg.ty());
	}
	auto const converted_ty = convert_all_ty(tys);
	if (!converted_ty.has_value()) {
		return std::unexpected(error_builtin("matrix components are incompatible"));
	}
	auto inner_ty = converted_ty->inner_ty();
	if (inner_ty.is_abstract_int()) {
		// force conversion from AbstractInt to a float type
		inner_ty = Type::abstract_float();
	} else if (!inner_ty.is_float()) {
		return std::unexpected(error_builtin(
		    "matrix constructor expects float or vector of float arguments"));
	}

	auto const converted = convert_all_inner_to(args, inner_ty);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("matrix components are incompatible"));
	}

	if (converted_ty->is_vec()) {
		// overload 2: mat from column vectors
		if (converted->size() != c) {
			return std::unexpected(error_param_count(builtin_detail::mat_name(c, r),
			                                         c, converted->size()));
		}
		return Instance{MatInstance{*converted}};
	}
	if (converted_ty->is_float() || converted_ty->is_abstract_int()) {
		// overload 3: mat from float values
		if (converted->size() != c * r) {
			return std::unexpected(error_param_count(builtin_detail::mat_name(c, r),
			                                         c * r, converted->size()));
		}
		std::vector<Instance> columns;
		for (std::size_t i = 0; i < c; ++i) {
			std::vector<Instance> components;
			for (std::size_t j = 0; j < r; ++j) {
				components.push_back((*converted)[(i * r) + j]);
			}
			columns.push_back(Instance{VecInstance{std::move(components)}});
		}
		return Instance{MatInstance{std::move(columns)}};
	}
	return std::unexpected(error_builtin(
	    "matrix constructor expects float or vector of float arguments"));
}

namespace builtin_detail {

/// Flatten `vecN` arguments into their components (overload 3 of the `vecN`
/// constructors).
[[nodiscard]] inline auto flatten_vec_args(std::span<Instance const> args)
    -> std::vector<Instance const *> {
	std::vector<Instance const *> out;
	for (auto const &arg : args) {
		if (auto const *const vec = std::get_if<VecInstance>(&arg)) {
			for (std::size_t i = 0; i < vec->n(); ++i) {
				out.push_back(vec->get(i));
			}
		} else {
			out.push_back(&arg);
		}
	}
	return out;
}

[[nodiscard]] inline auto vec_name(std::size_t n) -> std::string {
	return "vec" + std::to_string(n);
}

}  // namespace builtin_detail

/// `vecN<T>()` constructor (wgsl-types `ctor::vec_t`).
///
/// Expects `tplt_ty` to be valid (a scalar).
[[nodiscard]] inline auto ctor_vec_t(std::size_t n,
                                     Type const &tplt_ty,
                                     std::span<Instance const> args,
                                     ShaderStage stage)
    -> std::expected<Instance, Error> {
	// overload 1: vec init from a single scalar value
	if (args.size() == 1) {
		if (auto const *const lit = std::get_if<LiteralInstance>(&args[0])) {
			auto const converted = lit->convert_to(tplt_ty);
			if (!converted.has_value()) {
				return std::unexpected(error_param_type(tplt_ty, lit->ty()));
			}
			std::vector<Instance> components(n, Instance{*converted});
			return Instance{VecInstance{std::move(components)}};
		}
	}

	// overload 2: vec conversion constructor
	if (args.size() == 1) {
		if (auto const *const vec = std::get_if<VecInstance>(&args[0])) {
			auto const ty = Type::vec(n, tplt_ty);
			if (vec->n() != n) {
				return std::unexpected(error_conversion(vec->ty(), ty));
			}
			std::expected<Instance, Error> (*conv_fn)(Instance const &, ShaderStage) =
			    nullptr;
			if (tplt_ty.is_bool()) {
				conv_fn = [](Instance const &i, ShaderStage) { return ctor_bool(i); };
			} else if (tplt_ty.is_i32()) {
				conv_fn = [](Instance const &i, ShaderStage) { return ctor_i32(i); };
			} else if (tplt_ty.is_u32()) {
				conv_fn = [](Instance const &i, ShaderStage) { return ctor_u32(i); };
			} else if (tplt_ty.is_f32()) {
				conv_fn = [](Instance const &i, ShaderStage s) {
					return ctor_f32(i, s);
				};
			} else if (tplt_ty.is_f16()) {
				conv_fn = [](Instance const &i, ShaderStage s) {
					return ctor_f16(i, s);
				};
			} else {
				return std::unexpected(error_builtin("vector type must be a scalar"));
			}
			std::vector<Instance> components;
			for (std::size_t i = 0; i < vec->n(); ++i) {
				auto const *const comp = vec->get(i);
				if (comp == nullptr) {
					return std::unexpected(error_unreachable());
				}
				auto const res = conv_fn(*comp, stage);
				if (!res.has_value()) {
					return std::unexpected(res.error());
				}
				components.push_back(*res);
			}
			return Instance{VecInstance{std::move(components)}};
		}
	}

	// overload 3: vec init from component values
	auto const flat = builtin_detail::flatten_vec_args(args);
	if (flat.size() != n) {
		return std::unexpected(
		    error_param_count(builtin_detail::vec_name(n), n, flat.size()));
	}
	std::vector<Instance> components;
	components.reserve(flat.size());
	for (auto const *const arg : flat) {
		if (arg == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const converted = arg->convert_to(tplt_ty);
		if (!converted.has_value()) {
			return std::unexpected(error_param_type(tplt_ty, arg->ty()));
		}
		components.push_back(*converted);
	}
	return Instance{VecInstance{std::move(components)}};
}

/// `vecN()` constructor (wgsl-types `ctor::vec`).
[[nodiscard]] inline auto ctor_vec(std::size_t n,
                                   std::span<Instance const> args)
    -> std::expected<Instance, Error> {
	// overload 1: vec init from a single scalar value
	if (args.size() == 1) {
		if (auto const *const lit = std::get_if<LiteralInstance>(&args[0])) {
			if (!lit->ty().is_scalar()) {
				return std::unexpected(
				    error_builtin("vec constructor expects scalar arguments"));
			}
			std::vector<Instance> components(n, Instance{*lit});
			return Instance{VecInstance{std::move(components)}};
		}
	}

	// overload 2: vec conversion constructor
	if (args.size() == 1) {
		if (auto const *const vec = std::get_if<VecInstance>(&args[0])) {
			if (vec->n() != n) {
				return std::unexpected(
				    error_conversion(vec->ty(), Type::vec(n, vec->ty().inner_ty())));
			}
			// note: `vecN(e: vecN<S>) -> vecN<S>` is a no-op
			return Instance{*vec};
		}
	}

	// overload 3: vec init from component values
	if (!args.empty()) {
		auto const flat = builtin_detail::flatten_vec_args(args);
		if (flat.size() != n) {
			return std::unexpected(
			    error_param_count(builtin_detail::vec_name(n), n, flat.size()));
		}
		std::vector<Instance> values;
		values.reserve(flat.size());
		for (auto const *const arg : flat) {
			if (arg == nullptr) {
				return std::unexpected(error_unreachable());
			}
			values.push_back(*arg);
		}
		auto const converted =
		    convert_all(std::span<Instance const>{values.data(), values.size()});
		if (!converted.has_value()) {
			return std::unexpected(
			    error_builtin("vector components are incompatible"));
		}
		if (converted->empty() || !converted->front().ty().is_scalar()) {
			return std::unexpected(
			    error_builtin("vec constructor expects scalar arguments"));
		}
		return Instance{VecInstance{*converted}};
	}

	// overload 3: zero-vec
	return Instance::zero_value(Type::vec(n, Type::abstract_int()));
}

/// User-defined struct constructor (wgsl-types `ctor::struct_ctor`).
[[nodiscard]] inline auto struct_ctor(StructType const &struct_ty,
                                      std::span<Instance const> args)
    -> std::expected<StructInstance, Error> {
	auto const struct_ptr = std::make_shared<StructType const>(struct_ty);
	if (args.empty()) {
		return value_detail::struct_zero_value(struct_ptr, false);
	}
	if (args.size() != struct_ty.members.size()) {
		return std::unexpected(error_param_count(
		    struct_ty.name, struct_ty.members.size(), args.size()));
	}
	std::vector<Instance> members;
	members.reserve(args.size());
	for (std::size_t i = 0; i < args.size(); ++i) {
		auto const &member_ty = struct_ty.members[i];
		auto const converted = args[i].convert_to(member_ty.ty);
		if (!converted.has_value()) {
			return std::unexpected(error_param_type(member_ty.ty, args[i].ty()));
		}
		members.push_back(*converted);
	}
	return StructInstance{struct_ptr, std::move(members)};
}

/// Check a struct constructor call signature (wgsl-types
/// `ctor::typecheck_struct_ctor`).
[[nodiscard]] inline auto typecheck_struct_ctor(StructType const &struct_ty,
                                                std::span<Type const> args)
    -> std::expected<void, Error> {
	if (args.empty()) {
		// zero-value constructor
		return {};
	}
	if (args.size() != struct_ty.members.size()) {
		return std::unexpected(error_param_count(
		    struct_ty.name, struct_ty.members.size(), args.size()));
	}
	for (std::size_t i = 0; i < args.size(); ++i) {
		if (!args[i].is_convertible_to(struct_ty.members[i].ty)) {
			return std::unexpected(
			    error_param_type(struct_ty.members[i].ty, args[i]));
		}
	}
	return {};
}

// -- constructor return types (wgsl-types `ctor.rs` CONSTRUCTOR TYPES) --

namespace builtin_detail {

/// `array<T,N>()` constructor return type.
[[nodiscard]] inline auto array_ctor_ty_t(Type const &tplt_ty,
                                          std::size_t tplt_n,
                                          std::span<Type const> args)
    -> std::expected<Type, Error> {
	for (auto const &arg : args) {
		if (!arg.is_convertible_to(tplt_ty)) {
			return std::unexpected(error_conversion(arg, tplt_ty));
		}
	}
	return Type::array(tplt_ty, tplt_n);
}

/// `array()` constructor return type.
[[nodiscard]] inline auto array_ctor_ty(std::span<Type const> args)
    -> std::expected<Type, Error> {
	auto const ty = convert_all_ty(args);
	if (!ty.has_value()) {
		return std::unexpected(error_builtin("array elements are incompatible"));
	}
	return Type::array(*ty, args.size());
}

/// `matCxR<T>()` constructor return type.
[[nodiscard]] inline auto mat_ctor_ty_t(std::size_t c,
                                        std::size_t r,
                                        Type const &tplt_ty,
                                        std::span<Type const> args)
    -> std::expected<Type, Error> {
	if (args.size() == 1 && args[0].is_mat()) {
		// overload 1: mat conversion constructor
		// note: this is an explicit conversion, not an automatic conversion
		if (args[0].mat_cols() != c || args[0].mat_rows() != r) {
			return std::unexpected(
			    error_conversion(args[0], Type::mat(c, r, tplt_ty)));
		}
	} else {
		if (args.empty()) {
			return std::unexpected(
			    error_builtin("matrix constructor expects arguments"));
		}
		auto const ty = convert_all_ty(args);
		if (!ty.has_value()) {
			return std::unexpected(
			    error_builtin("matrix components are incompatible"));
		}
		auto const inner = ty->convert_inner_to(tplt_ty);
		if (!inner.has_value()) {
			return std::unexpected(error_conversion(ty->inner_ty(), tplt_ty));
		}
		if (inner->is_vec()) {
			// overload 2: mat from column vectors
			if (inner->vec_n() != r) {
				return std::unexpected(
				    error_builtin("column vector dimension does not match matrix row "
						              "dimension"));
			}
			if (args.size() != c) {
				return std::unexpected(
				    error_param_count(mat_name(c, r), c, args.size()));
			}
		} else if (inner->is_float()) {
			// overload 3: mat from float values
			if (args.size() != c * r) {
				return std::unexpected(
				    error_param_count(mat_name(c, r), c * r, args.size()));
			}
		} else {
			return std::unexpected(
			    error_builtin("matrix constructor expects float or vector of float "
					              "arguments"));
		}
	}
	return Type::mat(c, r, tplt_ty);
}

/// `matCxR()` constructor return type.
[[nodiscard]] inline auto mat_ctor_ty(std::size_t c,
                                      std::size_t r,
                                      std::span<Type const> args)
    -> std::expected<Type, Error> {
	if (args.size() == 1 && args[0].is_mat()) {
		// overload 1: mat conversion constructor
		// note: this is an explicit conversion, not an automatic conversion
		if (args[0].mat_cols() != c || args[0].mat_rows() != r) {
			return std::unexpected(
			    error_conversion(args[0], Type::mat(c, r, args[0].inner_ty())));
		}
		return args[0];
	}

	if (args.empty()) {
		return std::unexpected(
		    error_builtin("zero-value matrix constructor requires a template"));
	}
	auto const ty = convert_all_ty(args);
	if (!ty.has_value()) {
		return std::unexpected(error_builtin("matrix components are incompatible"));
	}
	auto inner_ty = ty->inner_ty();
	if (inner_ty.is_abstract_int()) {
		// force conversion from AbstractInt to a float type
		inner_ty = Type::abstract_float();
	} else if (!inner_ty.is_float()) {
		return std::unexpected(error_builtin(
		    "matrix constructor expects float or vector of float arguments"));
	}

	if (ty->is_vec()) {
		// overload 2: mat from column vectors
		if (args.size() != c) {
			return std::unexpected(error_param_count(mat_name(c, r), c, args.size()));
		}
	} else if (ty->is_float() || ty->is_abstract_int()) {
		// overload 3: mat from float values
		if (args.size() != c * r) {
			return std::unexpected(
			    error_param_count(mat_name(c, r), c * r, args.size()));
		}
	} else {
		return std::unexpected(error_builtin(
		    "matrix constructor expects float or vector of float arguments"));
	}
	return Type::mat(c, r, inner_ty);
}

/// `vecN<T>()` constructor return type.
[[nodiscard]] inline auto vec_ctor_ty_t(std::size_t n,
                                        Type const &tplt_ty,
                                        std::span<Type const> args)
    -> std::expected<Type, Error> {
	if (args.size() == 1) {
		// overload 1: vec init from a single scalar value
		if (args[0].is_scalar()) {
			if (!args[0].is_convertible_to(tplt_ty)) {
				return std::unexpected(error_conversion(args[0], tplt_ty));
			}
		} else if (args[0].is_vec() && n == args[0].vec_n()) {
			// overload 2: vec conversion constructor
			// note: this is an explicit conversion, not an automatic
			// conversion
		} else {
			return std::unexpected(error_conversion(args[0], tplt_ty));
		}
	} else {
		// overload 3: vec init from component values
		std::size_t count = 0;
		for (auto const &arg : args) {
			if (arg.is_scalar()) {
				if (!arg.is_convertible_to(tplt_ty)) {
					return std::unexpected(
					    error_builtin("vector constructor expects scalar or vector "
							              "arguments"));
				}
				++count;
			} else if (arg.is_vec() && arg.inner_ty().is_convertible_to(tplt_ty)) {
				count += arg.vec_n();
			} else {
				return std::unexpected(
				    error_builtin("vector constructor expects scalar or vector "
						              "arguments"));
			}
		}
		if (count != n) {
			return std::unexpected(error_param_count(vec_name(n), n, args.size()));
		}
	}
	return Type::vec(n, tplt_ty);
}

/// `vecN()` constructor return type.
[[nodiscard]] inline auto vec_ctor_ty(std::size_t n, std::span<Type const> args)
    -> std::expected<Type, Error> {
	if (args.size() == 1) {
		// overload 1: vec init from a single scalar value
		if (args[0].is_scalar()) {
			// the component type is the argument's type
		} else if (args[0].is_vec() && n == args[0].vec_n()) {
			// overload 2: vec conversion constructor
			// note: `vecN(e: vecN<S>) -> vecN<S>` is a no-op
		} else {
			return std::unexpected(error_builtin(
			    "vector constructor expects scalar or vector arguments"));
		}
		return Type::vec(n, args[0].inner_ty());
	}
	if (!args.empty()) {
		// overload 3: vec init from component values
		std::size_t count = 0;
		for (auto const &arg : args) {
			if (arg.is_scalar()) {
				++count;
			} else if (arg.is_vec()) {
				count += arg.vec_n();
			} else {
				return std::unexpected(
				    error_builtin("vector constructor expects scalar or vector "
						              "arguments"));
			}
		}
		if (count != n) {
			return std::unexpected(error_param_count(vec_name(n), n, args.size()));
		}
		std::vector<Type> inner;
		inner.reserve(args.size());
		for (auto const &arg : args) {
			inner.push_back(arg.inner_ty());
		}
		auto const ty = convert_all_ty(inner);
		if (!ty.has_value()) {
			return std::unexpected(
			    error_builtin("vector components are incompatible"));
		}
		return Type::vec(n, *ty);
	}
	// overload 3: zero-vec
	return Type::vec(n, Type::abstract_int());
}

}  // namespace builtin_detail

/// Compute the return type of calling a built-in constructor function
/// (wgsl-types `ctor::type_ctor`).
///
/// Includes built-in constructors and zero-value constructors, *but not* the
/// struct constructors, since they require knowledge of the struct type.
/// You can type-check a struct constructor call with
/// [`typecheck_struct_ctor`].
[[nodiscard]] inline auto type_ctor(
    std::string_view name,
    std::optional<std::span<TpltParam const>> tplt,
    std::span<Type const> args) -> std::expected<Type, Error> {
	using namespace builtin_detail;
	auto const tplt_args =
	    tplt.has_value() ? *tplt : std::span<TpltParam const>{};
	auto const has_tplt = tplt.has_value();
	auto const signature_error = [&] {
		CallSignature signature;
		signature.name = std::string{name};
		if (has_tplt) {
			signature.tplt =
			    std::vector<TpltParam>(tplt_args.begin(), tplt_args.end());
		}
		signature.args = std::vector<Type>(args.begin(), args.end());
		return error_signature(std::move(signature));
	};

	if (name == "array") {
		if (has_tplt) {
			auto const t = ArrayTemplate::parse(tplt_args);
			if (!t.has_value()) {
				return std::unexpected(t.error());
			}
			if (args.empty()) {
				if (!t->n.has_value()) {
					return std::unexpected(error_template_args("array"));
				}
				return t->ty();
			}
			if (!t->n.has_value()) {
				return std::unexpected(error_template_args("array"));
			}
			return array_ctor_ty_t(t->inner_ty(), *t->n, args);
		}
		return array_ctor_ty(args);
	}
	if (name == "bool") {
		if (!has_tplt && args.size() <= 1 &&
		    (args.empty() || args[0].is_scalar())) {
			return Type::boolean();
		}
		return std::unexpected(signature_error());
	}
	if (name == "i32") {
		if (!has_tplt && args.size() <= 1 &&
		    (args.empty() || args[0].is_scalar())) {
			return Type::i32();
		}
		return std::unexpected(signature_error());
	}
	if (name == "u32") {
		if (!has_tplt && args.size() <= 1 &&
		    (args.empty() || args[0].is_scalar())) {
			return Type::u32();
		}
		return std::unexpected(signature_error());
	}
	if (name == "f32") {
		if (!has_tplt && args.size() <= 1 &&
		    (args.empty() || args[0].is_scalar())) {
			return Type::f32();
		}
		return std::unexpected(signature_error());
	}
	if (name == "f16") {
		if (!has_tplt && args.size() <= 1 &&
		    (args.empty() || args[0].is_scalar())) {
			return Type::half();
		}
		return std::unexpected(signature_error());
	}
	// matrices and vectors: `matCxR<T>` / `matCxR`, `vecN<T>` / `vecN`
	struct Dim {
		std::size_t c;
		std::size_t r;
	};
	static constexpr std::array<std::pair<std::string_view, Dim>, 9> MATS = {
	    {{"mat2x2", {2, 2}},
			 {"mat2x3", {2, 3}},
			 {"mat2x4", {2, 4}},
			 {"mat3x2", {3, 2}},
			 {"mat3x3", {3, 3}},
			 {"mat3x4", {3, 4}},
			 {"mat4x2", {4, 2}},
			 {"mat4x3", {4, 3}},
			 {"mat4x4", {4, 4}}}};
	for (auto const &[mat_name_str, dim] : MATS) {
		if (name != mat_name_str) {
			continue;
		}
		if (!has_tplt) {
			return mat_ctor_ty(dim.c, dim.r, args);
		}
		auto const t = MatTemplate::parse(tplt_args);
		if (!t.has_value()) {
			return std::unexpected(t.error());
		}
		if (args.empty()) {
			return t->ty(dim.c, dim.r);
		}
		return mat_ctor_ty_t(dim.c, dim.r, t->inner_ty(), args);
	}
	if (name == "vec2" || name == "vec3" || name == "vec4") {
		auto const n = static_cast<std::size_t>(name.back() - '0');
		if (!has_tplt) {
			return vec_ctor_ty(n, args);
		}
		auto const t = VecTemplate::parse(tplt_args);
		if (!t.has_value()) {
			return std::unexpected(t.error());
		}
		if (args.empty()) {
			return t->ty(n);
		}
		return vec_ctor_ty_t(n, t->inner_ty(), args);
	}
	return std::unexpected(signature_error());
}

/// Call a constructor (wgsl-types `call_ctor`).
///
/// The arguments must be loaded.
[[nodiscard]] inline auto call_ctor(Type const &ty,
                                    std::span<Instance const> args,
                                    ShaderStage stage)
    -> std::expected<Instance, Error> {
	if (args.empty()) {
		return Instance::zero_value(ty);
	}
	std::vector<Type> arg_tys;
	arg_tys.reserve(args.size());
	for (auto const &arg : args) {
		arg_tys.push_back(arg.ty());
	}
	if (args.size() == 1) {
		switch (ty.kind()) {
			case TypeKind::Bool:
				return ctor_bool(args[0]);
			case TypeKind::I32:
				return ctor_i32(args[0]);
			case TypeKind::U32:
				return ctor_u32(args[0]);
			case TypeKind::F32:
				return ctor_f32(args[0], stage);
			case TypeKind::F16:
				return ctor_f16(args[0], stage);
			default:
				break;
		}
	}
	switch (ty.kind()) {
		case TypeKind::Struct: {
			auto const res = struct_ctor(ty.struct_type(), args);
			if (!res.has_value()) {
				return std::unexpected(res.error());
			}
			return Instance{*res};
		}
		case TypeKind::Array: {
			if (ty.array_size().has_value()) {
				return ctor_array_t(ty.element(), *ty.array_size(), args);
			}
			if (args.empty()) {
				return Instance::zero_value(ty);
			}
			auto const res = ctor_array_t(ty.element(), args.size(), args);
			return res;
		}
		case TypeKind::Vec:
			return ctor_vec_t(ty.vec_n(), ty.element(), args, stage);
		case TypeKind::Mat:
			return ctor_mat_t(ty.mat_cols(), ty.mat_rows(), ty.element(), args,
			                  stage);
		case TypeKind::Bool:
		case TypeKind::I32:
		case TypeKind::U32:
		case TypeKind::F32:
		case TypeKind::F16: {
			CallSignature signature;
			signature.name = to_string(ty);
			signature.args = std::move(arg_tys);
			return std::unexpected(error_signature(std::move(signature)));
		}
		default:
			return std::unexpected(error_not_constructible(ty));
	}
}

// -----------------------
// 9. builtin functions (call.rs)
// -----------------------

namespace builtin_detail {

/// Apply the concretization rule (`Instance::concretize`).
[[nodiscard]] inline auto concretize(Instance const &inst)
    -> std::optional<Instance> {
	return inst.convert_to(inst.ty().concretize());
}

/// The little-endian bytes of a concrete literal.
[[nodiscard]] inline auto lit_bytes(LiteralInstance const &l)
    -> std::expected<std::vector<std::uint8_t>, Error> {
	auto const push = [](std::vector<std::uint8_t> &out, std::uint64_t bits,
	                     std::size_t n) {
		for (std::size_t i = 0; i < n; ++i) {
			out.push_back(static_cast<std::uint8_t>((bits >> (8U * i)) & 0xFFU));
		}
	};
	std::vector<std::uint8_t> out;
	switch (l.index()) {
		case 0:
			return std::unexpected(error_builtin("bitcast argument cannot be bool"));
		case 1:
		case 2:
			return std::unexpected(error_unreachable());
		case 3:
			push(out, static_cast<std::uint32_t>(l.unwrap_i32()), 4);
			return out;
		case 4:
			push(out, l.unwrap_u32(), 4);
			return out;
		case 5:
			push(out, std::bit_cast<std::uint32_t>(l.unwrap_f32()), 4);
			return out;
		default:
			push(out, l.unwrap_f16().to_bits(), 2);
			return out;
	}
}

[[nodiscard]] inline auto read_le(std::span<std::uint8_t const> bytes,
                                  std::size_t n) -> std::uint32_t {
	auto bits = std::uint32_t{0};
	for (std::size_t i = 0; i < n; ++i) {
		bits |= static_cast<std::uint32_t>(bytes[i]) << (8U * i);
	}
	return bits;
}

/// A saturating `f32` -> `i8` cast (Rust's `as i8` saturates).
[[nodiscard]] inline auto saturating_i8(double value) -> std::int8_t {
	if (std::isnan(value)) {
		return 0;
	}
	return static_cast<std::int8_t>(std::clamp(value, -128.0, 127.0));
}

/// A saturating `f32` -> `i16` cast (Rust's `as i16` saturates).
[[nodiscard]] inline auto saturating_i16(double value) -> std::int16_t {
	if (std::isnan(value)) {
		return 0;
	}
	return static_cast<std::int16_t>(std::clamp(value, -32768.0, 32767.0));
}

/// Apply the `impl_call_float_unary!` rule to a literal.
template <typename Fn>
[[nodiscard]] inline auto float_unary_lit(std::string_view name,
                                          LiteralInstance const &l)
    -> std::expected<LiteralInstance, Error> {
	auto const err = [&] {
		return error_builtin("`" + std::string{name} +
		                     "` expects a float or vector of float "
		                     "argument");
	};
	switch (l.index()) {
		case 0:
			return std::unexpected(err());
		case 1: {
			auto const converted = l.convert_to(Type::abstract_float());
			if (!converted.has_value()) {
				return std::unexpected(
				    error_conversion(Type::abstract_int(), Type::abstract_float()));
			}
			return LiteralInstance::abstract_float(
			    Fn{}(converted->unwrap_abstract_float()));
		}
		case 2:
			return LiteralInstance::abstract_float(Fn{}(l.unwrap_abstract_float()));
		case 3:
		case 4:
			return std::unexpected(err());
		case 5:
			return LiteralInstance::f32(Fn{}(l.unwrap_f32()));
		default:
			return LiteralInstance::half(Fn{}(l.unwrap_f16()));
	}
}

/// Apply the `impl_call_float_unary!` rule to an instance.
template <typename Fn>
[[nodiscard]] inline auto float_unary(std::string_view name, Instance const &e)
    -> std::expected<Instance, Error> {
	auto const err = [&] {
		return error_builtin("`" + std::string{name} +
		                     "` expects a float or vector of float argument");
	};
	if (auto const *lit = std::get_if<LiteralInstance>(&e)) {
		auto const res = float_unary_lit<Fn>(name, *lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&e)) {
		auto const res = compwise_unary(*vec, [&](LiteralInstance const &c) {
			return float_unary_lit<Fn>(name, c);
		});
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err());
}

/// `frexp` on an `f64` (from libm's `frexp`).
///
/// Reference: <https://docs.rs/libm/latest/src/libm/math/frexp.rs.html#1-20>
[[nodiscard]] inline auto frexp_f64(double x)
    -> std::pair<double, std::int32_t> {
	auto y = std::bit_cast<std::uint64_t>(x);
	auto const ee = static_cast<std::int32_t>((y >> 52U) & 0x7FFU);
	if (ee == 0) {
		if (x != 0.0) {
			auto const x1p64 =
			    std::bit_cast<double>(std::uint64_t{0x43F0000000000000});
			auto const inner = frexp_f64(x * x1p64);
			return {inner.first, inner.second - 64};
		}
		return {x, 0};
	}
	if (ee == 0x7FF) {
		return {x, 0};
	}
	auto const exp = ee - 0x3FE;
	y &= std::uint64_t{0x800FFFFFFFFFFFFF};
	y |= std::uint64_t{0x3FE0000000000000};
	return {std::bit_cast<double>(y), exp};
}

/// `frexp`'s result struct type name.
[[nodiscard]] inline auto frexp_struct_name(Type const &ty)
    -> std::optional<std::string> {
	if (ty.is_abstract()) {
		return std::string{"__frexp_result_abstract"};
	}
	if (ty.is_f32()) {
		return std::string{"__frexp_result_f32"};
	}
	if (ty.is_f16()) {
		return std::string{"__frexp_result_f16"};
	}
	if (ty.is_vec()) {
		auto const n = ty.vec_n();
		auto const &inner = ty.element();
		std::string suffix;
		if (inner.is_abstract()) {
			suffix = "abstract";
		} else if (inner.is_f32()) {
			suffix = "f32";
		} else if (inner.is_f16()) {
			suffix = "f16";
		} else {
			return std::nullopt;
		}
		return "__frexp_result_vec" + std::to_string(n) + "_" + suffix;
	}
	return std::nullopt;
}

/// `frexp`'s result struct type (wgsl-types `frexp_struct_type`).
[[nodiscard]] inline auto frexp_struct_type(Type const &ty)
    -> std::optional<StructType> {
	auto const name = frexp_struct_name(ty);
	if (!name.has_value()) {
		return std::nullopt;
	}
	auto const exp_inner_ty =
	    ty.is_abstract() ? Type::abstract_int() : Type::i32();
	auto const exp_ty =
	    ty.is_vec() ? Type::vec(ty.vec_n(), exp_inner_ty) : exp_inner_ty;
	StructType out;
	out.name = *name;
	out.members.push_back(StructMemberType{"fract", ty});
	out.members.push_back(StructMemberType{"exp", exp_ty});
	return out;
}

/// The `__atomic_compare_exchange_result` struct type.
[[nodiscard]] inline auto atomic_compare_exchange_struct_type(Type const &ty)
    -> StructType {
	StructType out;
	out.name = "__atomic_compare_exchange_result";
	out.members.push_back(StructMemberType{"old_value", ty});
	out.members.push_back(StructMemberType{"exchanged", Type::boolean()});
	return out;
}

}  // namespace builtin_detail

// -------
// BITCAST
// -------
// reference: <https://www.w3.org/TR/WGSL/#bit-reinterp-builtin-functions>

/// `bitcast<T>()` builtin function (wgsl-types `call::bitcast_t`).
///
/// Expects `tplt_ty` to be valid (a numeric scalar or vector).
[[nodiscard]] inline auto bitcast_t(Type const &tplt_ty, Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const size_err =
	    error_builtin("`bitcast` input and output types must have the same size");

	auto const inner_ty = tplt_ty.inner_ty();
	std::optional<Instance> converted;
	if (inner_ty.is_u32() && e.inner_ty().is_abstract_int()) {
		// there is a special overload `bitcast<u32>(AbstractInt)` which
		// prevents `AbstractInt` from being automatically converted to `i32`,
		// then `u32`.
		converted = e.convert_inner_to(Type::u32());
	} else {
		converted = concretize(e);
	}
	if (!converted.has_value()) {
		return std::unexpected(
		    error_builtin("`bitcast` expects a numeric scalar or vector argument"));
	}

	std::expected<std::vector<std::uint8_t>, Error> bytes = std::unexpected(
	    error_builtin("`bitcast` expects a numeric scalar or vector argument"));
	if (auto const *lit = std::get_if<LiteralInstance>(&*converted)) {
		bytes = lit_bytes(*lit);
	} else if (auto const *vec = std::get_if<VecInstance>(&*converted)) {
		std::vector<std::uint8_t> out;
		for (std::size_t i = 0; i < vec->n(); ++i) {
			auto const *const comp = vec->get(i);
			if (comp == nullptr) {
				return std::unexpected(error_unreachable());
			}
			auto const *const comp_lit = std::get_if<LiteralInstance>(comp);
			if (comp_lit == nullptr) {
				return std::unexpected(
				    error_builtin("`bitcast` expects a numeric scalar or vector "
						              "argument"));
			}
			auto const part = lit_bytes(*comp_lit);
			if (!part.has_value()) {
				return std::unexpected(part.error());
			}
			out.insert(out.end(), part->begin(), part->end());
		}
		bytes = out;
	}
	if (!bytes.has_value()) {
		return std::unexpected(bytes.error());
	}

	auto const &raw = *bytes;
	switch (tplt_ty.kind()) {
		case TypeKind::I32: {
			if (raw.size() != 4) {
				return std::unexpected(size_err);
			}
			return Instance{
			    LiteralInstance::i32(std::bit_cast<std::int32_t>(read_le(raw, 4)))};
		}
		case TypeKind::U32: {
			if (raw.size() != 4) {
				return std::unexpected(size_err);
			}
			return Instance{LiteralInstance::u32(read_le(raw, 4))};
		}
		case TypeKind::F32: {
			if (raw.size() != 4) {
				return std::unexpected(size_err);
			}
			return Instance{
			    LiteralInstance::f32(std::bit_cast<float>(read_le(raw, 4)))};
		}
		case TypeKind::F16: {
			if (raw.size() != 2) {
				return std::unexpected(size_err);
			}
			return Instance{LiteralInstance::half(
			    f16::from_bits(static_cast<std::uint16_t>(read_le(raw, 2))))};
		}
		case TypeKind::Vec: {
			auto const n = tplt_ty.vec_n();
			auto const &element = tplt_ty.element();
			std::vector<Instance> components;
			if (element.is_i32() && raw.size() == 4 * n) {
				for (std::size_t i = 0; i < n; ++i) {
					components.push_back(
					    Instance{LiteralInstance::i32(std::bit_cast<std::int32_t>(
					        read_le(std::span{raw}.subspan(4 * i, 4), 4)))});
				}
				return Instance{VecInstance{std::move(components)}};
			}
			if (element.is_u32() && raw.size() == 4 * n) {
				for (std::size_t i = 0; i < n; ++i) {
					components.push_back(Instance{LiteralInstance::u32(
					    read_le(std::span{raw}.subspan(4 * i, 4), 4))});
				}
				return Instance{VecInstance{std::move(components)}};
			}
			if (element.is_f32() && raw.size() == 4 * n) {
				for (std::size_t i = 0; i < n; ++i) {
					components.push_back(
					    Instance{LiteralInstance::f32(std::bit_cast<float>(
					        read_le(std::span{raw}.subspan(4 * i, 4), 4)))});
				}
				return Instance{VecInstance{std::move(components)}};
			}
			if (element.is_f16() && raw.size() == 2 * n) {
				for (std::size_t i = 0; i < n; ++i) {
					components.push_back(Instance{
					    LiteralInstance::half(f16::from_bits(static_cast<std::uint16_t>(
					        read_le(std::span{raw}.subspan(2 * i, 2), 2))))});
				}
				return Instance{VecInstance{std::move(components)}};
			}
			return std::unexpected(size_err);
		}
		default:
			return std::unexpected(error_builtin("invalid `bitcast` template"));
	}
}

// -------
// LOGICAL
// -------
// reference: <https://www.w3.org/TR/WGSL/#logical-builtin-functions>

/// `all()` builtin function.
[[nodiscard]] inline auto all(Instance const &e)
    -> std::expected<Instance, Error> {
	auto const err =
	    error_builtin("`all` expects a boolean or vector of boolean argument");
	if (auto const *lit = std::get_if<LiteralInstance>(&e)) {
		if (lit->is_bool()) {
			return e;
		}
		return std::unexpected(err);
	}
	if (auto const *vec = std::get_if<VecInstance>(&e)) {
		if (!vec->inner_ty().is_bool()) {
			return std::unexpected(err);
		}
		bool result = true;
		for (std::size_t i = 0; i < vec->n(); ++i) {
			auto const *const comp = vec->get(i);
			if (comp == nullptr) {
				return std::unexpected(error_unreachable());
			}
			auto const *const b = std::get_if<LiteralInstance>(comp);
			if (b == nullptr) {
				return std::unexpected(error_unreachable());
			}
			result = result && b->unwrap_bool();
		}
		return Instance{LiteralInstance::boolean(result)};
	}
	return std::unexpected(err);
}

/// `any()` builtin function.
[[nodiscard]] inline auto any(Instance const &e)
    -> std::expected<Instance, Error> {
	auto const err =
	    error_builtin("`any` expects a boolean or vector of boolean argument");
	if (auto const *lit = std::get_if<LiteralInstance>(&e)) {
		if (lit->is_bool()) {
			return e;
		}
		return std::unexpected(err);
	}
	if (auto const *vec = std::get_if<VecInstance>(&e)) {
		if (!vec->inner_ty().is_bool()) {
			return std::unexpected(err);
		}
		bool result = false;
		for (std::size_t i = 0; i < vec->n(); ++i) {
			auto const *const comp = vec->get(i);
			if (comp == nullptr) {
				return std::unexpected(error_unreachable());
			}
			auto const *const b = std::get_if<LiteralInstance>(comp);
			if (b == nullptr) {
				return std::unexpected(error_unreachable());
			}
			result = result || b->unwrap_bool();
		}
		return Instance{LiteralInstance::boolean(result)};
	}
	return std::unexpected(err);
}

/// `select()` builtin function.
[[nodiscard]] inline auto select(Instance const &f,
                                 Instance const &t,
                                 Instance const &cond)
    -> std::expected<Instance, Error> {
	auto const converted = convert(f, t);
	if (!converted.has_value()) {
		return std::unexpected(
		    error_builtin("`select` 1st and 2nd arguments are incompatible"));
	}
	auto const &lhs = converted->first;
	auto const &rhs = converted->second;

	if (auto const *cond_lit = std::get_if<LiteralInstance>(&cond)) {
		if (cond_lit->is_bool()) {
			return cond_lit->unwrap_bool() ? rhs : lhs;
		}
		return std::unexpected(error_builtin(
		    "`select` 3rd argument must be a boolean or vector of boolean"));
	}
	auto const *const cond_vec = std::get_if<VecInstance>(&cond);
	if (cond_vec != nullptr && cond_vec->inner_ty().is_bool()) {
		auto const *const lhs_vec = std::get_if<VecInstance>(&lhs);
		auto const *const rhs_vec = std::get_if<VecInstance>(&rhs);
		if (lhs_vec == nullptr || rhs_vec == nullptr) {
			return std::unexpected(error_builtin(
			    "`select` arguments must be vectors when the condition is "
			    "a vector"));
		}
		if (lhs_vec->n() != cond_vec->n()) {
			return std::unexpected(error_builtin(
			    "`select` vector arguments must have the same number of "
			    "components"));
		}
		std::vector<Instance> components;
		for (std::size_t i = 0; i < cond_vec->n(); ++i) {
			auto const *const b = cond_vec->get(i);
			auto const *const f_comp = lhs_vec->get(i);
			auto const *const t_comp = rhs_vec->get(i);
			if (b == nullptr || f_comp == nullptr || t_comp == nullptr) {
				return std::unexpected(error_unreachable());
			}
			auto const *const lit = std::get_if<LiteralInstance>(b);
			if (lit == nullptr) {
				return std::unexpected(error_unreachable());
			}
			components.push_back(lit->unwrap_bool() ? *t_comp : *f_comp);
		}
		return Instance{VecInstance{std::move(components)}};
	}
	return std::unexpected(error_builtin(
	    "`select` 3rd argument must be a boolean or vector of boolean"));
}

// -----
// ARRAY
// -----
// reference: <https://www.w3.org/TR/WGSL/#array-builtin-functions>

/// `arrayLength()` builtin function.
[[nodiscard]] inline auto arrayLength(Instance const &p)
    -> std::expected<Instance, Error> {
	auto const err =
	    error_builtin("`arrayLength` expects a pointer to array argument");
	auto const *const ptr = std::get_if<PtrInstance>(&p);
	if (ptr == nullptr) {
		return std::unexpected(err);
	}
	auto const target = ptr->ptr.read();
	if (!target.has_value()) {
		return std::unexpected(target.error());
	}
	auto const *const array = std::get_if<ArrayInstance>(*target);
	if (array == nullptr) {
		return std::unexpected(err);
	}
	return Instance{LiteralInstance::u32(static_cast<std::uint32_t>(array->n()))};
}

// -------
// NUMERIC
// -------
// reference: <https://www.w3.org/TR/WGSL/#numeric-builtin-function>

/// Define a float-unary function object, mirroring the closed-over `$expr` of
/// the Rust `impl_call_float_unary!` macro. `EXPR64` is evaluated on a `f64`
/// value `v`, `EXPR32` on a `f32` value and `EXPR16` on an `f16` value.
#define WESL_FLOAT_UNARY_FN(FN, EXPR64, EXPR32, EXPR16)                        \
	struct FN {                                                                  \
		[[nodiscard]] auto operator()(double v) const -> double {                  \
			return (EXPR64);                                                         \
		}                                                                          \
		[[nodiscard]] auto operator()(float v) const -> float { return (EXPR32); } \
		[[nodiscard]] auto operator()(f16 v) const -> f16 { return (EXPR16); }     \
	}

namespace builtin_detail {

// `f32::to_degrees`/`f32::to_radians` constants (Rust std).
inline constexpr float PIS_IN_180 = 57.2957795130823208767981548141051703F;
inline constexpr float RADS_PER_DEG = 0.017453292519943295769236907684886F;

WESL_FLOAT_UNARY_FN(AcosFn,
                    std::acos(v),
                    std::acos(v),
                    f16::from_f32(std::acos(v.to_f32())));
WESL_FLOAT_UNARY_FN(AcoshFn,
                    std::acosh(v),
                    std::acosh(v),
                    f16::from_f32(std::acosh(v.to_f32())));
WESL_FLOAT_UNARY_FN(AsinFn,
                    std::asin(v),
                    std::asin(v),
                    f16::from_f32(std::asin(v.to_f32())));
WESL_FLOAT_UNARY_FN(AsinhFn,
                    std::asinh(v),
                    std::asinh(v),
                    f16::from_f32(std::asinh(v.to_f32())));
WESL_FLOAT_UNARY_FN(AtanFn,
                    std::atan(v),
                    std::atan(v),
                    f16::from_f32(std::atan(v.to_f32())));
WESL_FLOAT_UNARY_FN(AtanhFn,
                    std::atanh(v),
                    std::atanh(v),
                    f16::from_f32(std::atanh(v.to_f32())));
WESL_FLOAT_UNARY_FN(CeilFn,
                    std::ceil(v),
                    std::ceil(v),
                    f16::from_f32(std::ceil(v.to_f32())));
WESL_FLOAT_UNARY_FN(CosFn,
                    std::cos(v),
                    std::cos(v),
                    f16::from_f32(std::cos(v.to_f32())));
WESL_FLOAT_UNARY_FN(CoshFn,
                    std::cosh(v),
                    std::cosh(v),
                    f16::from_f32(std::cosh(v.to_f32())));
WESL_FLOAT_UNARY_FN(DegreesFn,
                    57.2957795130823208767981548141051703 * v,
                    PIS_IN_180 *v,
                    f16::from_f32(PIS_IN_180 *v.to_f32()));
WESL_FLOAT_UNARY_FN(ExpFn,
                    std::exp(v),
                    std::exp(v),
                    f16::from_f32(std::exp(v.to_f32())));
WESL_FLOAT_UNARY_FN(Exp2Fn,
                    std::exp2(v),
                    std::exp2(v),
                    f16::from_f32(std::exp2(v.to_f32())));
WESL_FLOAT_UNARY_FN(FloorFn,
                    std::floor(v),
                    std::floor(v),
                    f16::from_f32(std::floor(v.to_f32())));
WESL_FLOAT_UNARY_FN(LogFn,
                    std::log(v),
                    std::log(v),
                    f16::from_f32(std::log(v.to_f32())));
WESL_FLOAT_UNARY_FN(Log2Fn,
                    std::log2(v),
                    std::log2(v),
                    f16::from_f32(std::log2(v.to_f32())));
WESL_FLOAT_UNARY_FN(RadiansFn,
                    0.017453292519943295769236907684886 * v,
                    RADS_PER_DEG *v,
                    f16::from_f32(RADS_PER_DEG *v.to_f32()));
WESL_FLOAT_UNARY_FN(RoundFn,
                    std::nearbyint(v),
                    std::nearbyint(v),
                    f16::from_f32(std::nearbyint(v.to_f32())));
WESL_FLOAT_UNARY_FN(SinFn,
                    std::sin(v),
                    std::sin(v),
                    f16::from_f32(std::sin(v.to_f32())));
WESL_FLOAT_UNARY_FN(SinhFn,
                    std::sinh(v),
                    std::sinh(v),
                    f16::from_f32(std::sinh(v.to_f32())));
WESL_FLOAT_UNARY_FN(SqrtFn,
                    std::sqrt(v),
                    std::sqrt(v),
                    f16::from_f32(std::sqrt(v.to_f32())));
WESL_FLOAT_UNARY_FN(TanFn,
                    std::tan(v),
                    std::tan(v),
                    f16::from_f32(std::tan(v.to_f32())));
WESL_FLOAT_UNARY_FN(TanhFn,
                    std::tanh(v),
                    std::tanh(v),
                    f16::from_f32(std::tanh(v.to_f32())));
WESL_FLOAT_UNARY_FN(TruncFn,
                    std::trunc(v),
                    std::trunc(v),
                    f16::from_f32(std::trunc(v.to_f32())));

}  // namespace builtin_detail

/// `abs()` builtin function.
// TODO(upstream): use checked_abs
[[nodiscard]] inline auto abs(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err =
	    error_builtin("`abs` expects a scalar or vector of scalar argument");
	auto const lit_abs =
	    [&](LiteralInstance const &l) -> std::expected<LiteralInstance, Error> {
		switch (l.index()) {
			case 0:
				return std::unexpected(err);
			case 1: {
				auto const n = l.unwrap_abstract_int();
				return LiteralInstance::abstract_int(n < 0 ? wrapping_neg(n) : n);
			}
			case 2:
				return LiteralInstance::abstract_float(
				    std::fabs(l.unwrap_abstract_float()));
			case 3: {
				auto const n = l.unwrap_i32();
				return LiteralInstance::i32(n < 0 ? wrapping_neg(n) : n);
			}
			case 4:
				return l;
			case 5:
				return LiteralInstance::f32(std::fabs(l.unwrap_f32()));
			default:
				return LiteralInstance::half(f16_abs(l.unwrap_f16()));
		}
	};
	if (auto const *lit = std::get_if<LiteralInstance>(&e)) {
		auto const res = lit_abs(*lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&e)) {
		auto const res = compwise_unary(*vec, lit_abs);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `acos()` builtin function.
[[nodiscard]] inline auto acos(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::AcosFn>("acos", e);
}

/// `acosh()` builtin function.
[[nodiscard]] inline auto acosh(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::AcoshFn>("acosh", e);
}

/// `asin()` builtin function.
[[nodiscard]] inline auto asin(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::AsinFn>("asin", e);
}

/// `asinh()` builtin function.
[[nodiscard]] inline auto asinh(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::AsinhFn>("asinh", e);
}

/// `atan()` builtin function.
[[nodiscard]] inline auto atan(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::AtanFn>("atan", e);
}

/// `atanh()` builtin function.
[[nodiscard]] inline auto atanh(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::AtanhFn>("atanh", e);
}

/// `ceil()` builtin function.
[[nodiscard]] inline auto ceil(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::CeilFn>("ceil", e);
}

/// `cos()` builtin function.
[[nodiscard]] inline auto cos(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::CosFn>("cos", e);
}

/// `cosh()` builtin function.
[[nodiscard]] inline auto cosh(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::CoshFn>("cosh", e);
}

/// `degrees()` builtin function.
[[nodiscard]] inline auto degrees(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::DegreesFn>("degrees", e);
}

/// `exp()` builtin function.
[[nodiscard]] inline auto exp(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::ExpFn>("exp", e);
}

/// `exp2()` builtin function.
[[nodiscard]] inline auto exp2(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::Exp2Fn>("exp2", e);
}

/// `floor()` builtin function.
[[nodiscard]] inline auto floor(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::FloorFn>("floor", e);
}

/// `log()` builtin function.
[[nodiscard]] inline auto log(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::LogFn>("log", e);
}

/// `log2()` builtin function.
[[nodiscard]] inline auto log2(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::Log2Fn>("log2", e);
}

/// `radians()` builtin function.
[[nodiscard]] inline auto radians(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::RadiansFn>("radians", e);
}

/// `round()` builtin function.
[[nodiscard]] inline auto round(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::RoundFn>("round", e);
}

/// `sin()` builtin function.
[[nodiscard]] inline auto sin(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::SinFn>("sin", e);
}

/// `sinh()` builtin function.
[[nodiscard]] inline auto sinh(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::SinhFn>("sinh", e);
}

/// `sqrt()` builtin function.
[[nodiscard]] inline auto sqrt(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::SqrtFn>("sqrt", e);
}

/// `tan()` builtin function.
[[nodiscard]] inline auto tan(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::TanFn>("tan", e);
}

/// `tanh()` builtin function.
[[nodiscard]] inline auto tanh(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::TanhFn>("tanh", e);
}

/// `trunc()` builtin function.
[[nodiscard]] inline auto trunc(Instance const &e)
    -> std::expected<Instance, Error> {
	return builtin_detail::float_unary<builtin_detail::TruncFn>("trunc", e);
}

/// `atan2()` builtin function.
[[nodiscard]] inline auto atan2(Instance const &y, Instance const &x)
    -> std::expected<Instance, Error> {
	auto const err =
	    error_builtin("`atan2` expects a float or vector of float argument");
	auto const lit_atan2 =
	    [&](LiteralInstance const &lhs,
			    LiteralInstance const &rhs) -> std::expected<LiteralInstance, Error> {
		switch (lhs.index()) {
			case 0:
				return std::unexpected(err);
			case 1: {
				auto const a = lhs.convert_to(Type::abstract_float());
				auto const b = rhs.convert_to(Type::abstract_float());
				if (!a.has_value() || !b.has_value()) {
					return std::unexpected(
					    error_conversion(Type::abstract_int(), Type::abstract_float()));
				}
				return LiteralInstance::abstract_float(
				    std::atan2(a->unwrap_abstract_float(), b->unwrap_abstract_float()));
			}
			case 2:
				return LiteralInstance::abstract_float(std::atan2(
				    lhs.unwrap_abstract_float(), rhs.unwrap_abstract_float()));
			case 3:
			case 4:
				return std::unexpected(err);
			case 5:
				return LiteralInstance::f32(
				    std::atan2(lhs.unwrap_f32(), rhs.unwrap_f32()));
			default:
				return LiteralInstance::half(f16::from_f32(
				    std::atan2(lhs.unwrap_f16().to_f32(), rhs.unwrap_f16().to_f32())));
		}
	};
	auto const converted = convert(y, x);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("`atan2` arguments are incompatible"));
	}
	if (auto const *lit = std::get_if<LiteralInstance>(&converted->first)) {
		auto const *const other = std::get_if<LiteralInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = lit_atan2(*lit, *other);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&converted->first)) {
		auto const *const other = std::get_if<VecInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = builtin_detail::compwise_binary(*vec, *other, lit_atan2);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

// forward declarations: `clamp` is defined before `min` and `max` (and ADL
// would otherwise pick `std::max` for `Instance`, which derives from
// `std::variant`).
[[nodiscard]] inline auto max(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error>;
[[nodiscard]] inline auto min(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error>;

/// `clamp()` builtin function.
[[nodiscard]] inline auto clamp(Instance const &e,
                                Instance const &low,
                                Instance const &high)
    -> std::expected<Instance, Error> {
	auto const err = error_builtin("`clamp` arguments are incompatible");
	std::array<Type, 3> const tys = {e.ty(), low.ty(), high.ty()};
	auto const ty = convert_all_ty(tys);
	if (!ty.has_value()) {
		return std::unexpected(err);
	}
	auto const value = e.convert_to(*ty);
	auto const lo = low.convert_to(*ty);
	auto const hi = high.convert_to(*ty);
	if (!value.has_value() || !lo.has_value() || !hi.has_value()) {
		return std::unexpected(err);
	}
	auto const clamped_low = max(*value, *lo);
	if (!clamped_low.has_value()) {
		return std::unexpected(clamped_low.error());
	}
	return min(*clamped_low, *hi);
}

/// `countLeadingZeros()` builtin function.
[[nodiscard]] inline auto countLeadingZeros(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err = error_builtin(
	    "`countLeadingZeros` expects an integer scalar or vector argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l) -> std::expected<LiteralInstance, Error> {
		switch (l.index()) {
			case 0:
				return std::unexpected(err);
			case 1:
			case 2:
				return std::unexpected(error_unreachable());
			case 3: {
				auto const n = l.unwrap_i32();
				if (n == 0) {
					return LiteralInstance::i32(32);
				}
				return LiteralInstance::i32(static_cast<std::int32_t>(
				    std::countl_zero(static_cast<std::uint32_t>(n))));
			}
			case 4: {
				auto const n = l.unwrap_u32();
				if (n == 0U) {
					return LiteralInstance::u32(32U);
				}
				return LiteralInstance::u32(
				    static_cast<std::uint32_t>(std::countl_zero(n)));
			}
			default:
				return std::unexpected(err);
		}
	};
	auto const converted = concretize(e);
	if (!converted.has_value()) {
		return std::unexpected(err);
	}
	if (auto const *lit = std::get_if<LiteralInstance>(&*converted)) {
		auto const res = lit_fn(*lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&*converted)) {
		auto const res = compwise_unary(*vec, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `countOneBits()` builtin function.
[[nodiscard]] inline auto countOneBits(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err = error_builtin(
	    "`countOneBits` expects an integer scalar or vector argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l) -> std::expected<LiteralInstance, Error> {
		switch (l.index()) {
			case 0:
				return std::unexpected(err);
			case 1:
			case 2:
				return std::unexpected(error_unreachable());
			case 3:
				return LiteralInstance::i32(static_cast<std::int32_t>(
				    std::popcount(static_cast<std::uint32_t>(l.unwrap_i32()))));
			case 4:
				return LiteralInstance::u32(
				    static_cast<std::uint32_t>(std::popcount(l.unwrap_u32())));
			default:
				return std::unexpected(err);
		}
	};
	auto const converted = concretize(e);
	if (!converted.has_value()) {
		return std::unexpected(err);
	}
	if (auto const *lit = std::get_if<LiteralInstance>(&*converted)) {
		auto const res = lit_fn(*lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&*converted)) {
		auto const res = compwise_unary(*vec, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `countTrailingZeros()` builtin function.
[[nodiscard]] inline auto countTrailingZeros(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err = error_builtin(
	    "`countTrailingZeros` expects an integer scalar or vector argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l) -> std::expected<LiteralInstance, Error> {
		switch (l.index()) {
			case 0:
				return std::unexpected(err);
			case 1:
			case 2:
				return std::unexpected(error_unreachable());
			case 3: {
				auto const n = l.unwrap_i32();
				if (n == 0) {
					return LiteralInstance::i32(32);
				}
				return LiteralInstance::i32(static_cast<std::int32_t>(
				    std::countr_zero(static_cast<std::uint32_t>(n))));
			}
			case 4: {
				auto const n = l.unwrap_u32();
				if (n == 0U) {
					return LiteralInstance::u32(32U);
				}
				return LiteralInstance::u32(
				    static_cast<std::uint32_t>(std::countr_zero(n)));
			}
			default:
				return std::unexpected(err);
		}
	};
	auto const converted = concretize(e);
	if (!converted.has_value()) {
		return std::unexpected(err);
	}
	if (auto const *lit = std::get_if<LiteralInstance>(&*converted)) {
		auto const res = lit_fn(*lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&*converted)) {
		auto const res = compwise_unary(*vec, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `cross()` builtin function.
[[nodiscard]] inline auto cross(Instance const &a,
                                Instance const &b,
                                ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const converted = convert(a, b);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("`cross` arguments are incompatible"));
	}
	auto const err =
	    error_builtin("`cross` expects a 3-component vector of float arguments");
	auto const *const lhs = std::get_if<VecInstance>(&converted->first);
	auto const *const rhs = std::get_if<VecInstance>(&converted->second);
	if (lhs == nullptr || rhs == nullptr || lhs->n() != 3 || rhs->n() != 3) {
		return std::unexpected(err);
	}
	auto const *const a0 = lhs->get(0);
	auto const *const a1 = lhs->get(1);
	auto const *const a2 = lhs->get(2);
	auto const *const b0 = rhs->get(0);
	auto const *const b1 = rhs->get(1);
	auto const *const b2 = rhs->get(2);
	if (a0 == nullptr || a1 == nullptr || a2 == nullptr || b0 == nullptr ||
	    b1 == nullptr || b2 == nullptr) {
		return std::unexpected(error_unreachable());
	}
	auto const mul_sub = [stage](Instance const &l1, Instance const &r1,
	                             Instance const &l2, Instance const &r2) {
		return op_mul(l1, r1, stage).and_then([&](Instance const &first) {
			return op_mul(l2, r2, stage).and_then([&](Instance const &second) {
				return op_sub(first, second, stage);
			});
		});
	};
	auto const s1 = mul_sub(*a1, *b2, *a2, *b1);
	auto const s2 = mul_sub(*a2, *b0, *a0, *b2);
	auto const s3 = mul_sub(*a0, *b1, *a1, *b0);
	if (!s1.has_value()) {
		return std::unexpected(s1.error());
	}
	if (!s2.has_value()) {
		return std::unexpected(s2.error());
	}
	if (!s3.has_value()) {
		return std::unexpected(s3.error());
	}
	std::vector<Instance> components = {*s1, *s2, *s3};
	return Instance{VecInstance{std::move(components)}};
}

/// `determinant()` builtin function.
[[nodiscard]] inline auto determinant(Instance const & /*a1*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("determinant"));
}

/// `distance()` builtin function.
[[nodiscard]] inline auto distance(Instance const &e1,
                                   Instance const &e2,
                                   ShaderStage stage)
    -> std::expected<Instance, Error>;
/// `length()` builtin function.
[[nodiscard]] inline auto length(Instance const &e)
    -> std::expected<Instance, Error>;

/// `distance()` builtin function.
[[nodiscard]] inline auto distance(Instance const &e1,
                                   Instance const &e2,
                                   ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const diff = op_sub(e1, e2, stage);
	if (!diff.has_value()) {
		return std::unexpected(diff.error());
	}
	return length(*diff);
}

/// `dot()` builtin function.
[[nodiscard]] inline auto dot(Instance const &e1,
                              Instance const &e2,
                              ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const converted = convert(e1, e2);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("`dot` arguments are incompatible"));
	}
	auto const *const lhs = std::get_if<VecInstance>(&converted->first);
	auto const *const rhs = std::get_if<VecInstance>(&converted->second);
	if (lhs == nullptr || rhs == nullptr) {
		return std::unexpected(error_builtin("`dot` expects vector arguments"));
	}
	auto const res = dot(*lhs, *rhs, stage);
	if (!res.has_value()) {
		return std::unexpected(res.error());
	}
	return Instance{*res};
}

/// `dot4U8Packed()` builtin function.
[[nodiscard]] inline auto dot4U8Packed(Instance const & /*a1*/,
                                       Instance const & /*a2*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("dot4U8Packed"));
}

/// `dot4I8Packed()` builtin function.
[[nodiscard]] inline auto dot4I8Packed(Instance const & /*a1*/,
                                       Instance const & /*a2*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("dot4I8Packed"));
}

/// `extractBits()` builtin function.
[[nodiscard]] inline auto extractBits(Instance const & /*a1*/,
                                      Instance const & /*a2*/,
                                      Instance const & /*a3*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("extractBits"));
}

/// `faceForward()` builtin function.
[[nodiscard]] inline auto faceForward(Instance const & /*a1*/,
                                      Instance const & /*a2*/,
                                      Instance const & /*a3*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("faceForward"));
}

/// `firstLeadingBit()` builtin function.
[[nodiscard]] inline auto firstLeadingBit(Instance const & /*a1*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("firstLeadingBit"));
}

/// `firstTrailingBit()` builtin function.
[[nodiscard]] inline auto firstTrailingBit(Instance const & /*a1*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("firstTrailingBit"));
}

/// `fma()` builtin function.
[[nodiscard]] inline auto fma(Instance const & /*a1*/,
                              Instance const & /*a2*/,
                              Instance const & /*a3*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("fma"));
}

/// `fract()` builtin function.
[[nodiscard]] inline auto fract(Instance const &e, ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const floored = floor(e);
	if (!floored.has_value()) {
		return std::unexpected(floored.error());
	}
	return op_sub(e, *floored, stage);
}

/// `frexp()` builtin function.
///
/// TODO(upstream): this built-in is only partially implemented.
[[nodiscard]] inline auto frexp(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err =
	    error_builtin("`frexp` expects a float or vector of float argument");

	auto const make_frexp_inst = [](Instance fract, Instance exp) -> Instance {
		auto const struct_ty = frexp_struct_type(fract.ty());
		if (!struct_ty.has_value()) {
			return Instance{OpaqueInstance{fract.ty()}};
		}
		return Instance{StructInstance{
		    std::make_shared<StructType const>(*struct_ty),
		    std::vector<Instance>{std::move(fract), std::move(exp)}}};
	};

	if (auto const *lit = std::get_if<LiteralInstance>(&e)) {
		switch (lit->index()) {
			case 0:
				return std::unexpected(error_todo("frexp with bool input"));
			case 1:
				return std::unexpected(error_todo("frexp with AbstractInt input"));
			case 2: {
				auto const res = frexp_f64(lit->unwrap_abstract_float());
				return make_frexp_inst(
				    Instance{LiteralInstance::abstract_float(res.first)},
				    Instance{LiteralInstance::abstract_int(res.second)});
			}
			case 3:
				return std::unexpected(error_todo("frexp with i32 input"));
			case 4:
				return std::unexpected(error_todo("frexp with u32 input"));
			case 5: {
				auto const res = frexp_f64(static_cast<double>(lit->unwrap_f32()));
				return make_frexp_inst(
				    Instance{LiteralInstance::f32(static_cast<float>(res.first))},
				    Instance{LiteralInstance::i32(res.second)});
			}
			default: {
				auto const res = frexp_f64(lit->unwrap_f16().to_f64());
				return make_frexp_inst(
				    Instance{LiteralInstance::half(f16::from_f64(res.first))},
				    Instance{LiteralInstance::i32(res.second)});
			}
		}
	}

	auto const *const vec = std::get_if<VecInstance>(&e);
	if (vec == nullptr) {
		return std::unexpected(err);
	}
	auto const ty = vec->inner_ty();
	std::vector<Instance> fracts;
	std::vector<Instance> exps;
	for (std::size_t i = 0; i < vec->n(); ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(err);
		}
		std::optional<double> value;
		if (lit->is_abstract()) {
			value = lit->unwrap_abstract_float();
		} else if (lit->is_f32()) {
			value = static_cast<double>(lit->unwrap_f32());
		} else if (lit->is_f16()) {
			value = lit->unwrap_f16().to_f64();
		} else {
			return std::unexpected(err);
		}
		auto const res = frexp_f64(*value);
		if (ty.is_abstract()) {
			fracts.push_back(Instance{LiteralInstance::abstract_float(res.first)});
			exps.push_back(Instance{LiteralInstance::abstract_int(res.second)});
		} else if (ty.is_f32()) {
			fracts.push_back(
			    Instance{LiteralInstance::f32(static_cast<float>(res.first))});
			exps.push_back(Instance{LiteralInstance::i32(res.second)});
		} else if (ty.is_f16()) {
			fracts.push_back(
			    Instance{LiteralInstance::half(f16::from_f64(res.first))});
			exps.push_back(Instance{LiteralInstance::i32(res.second)});
		} else {
			return std::unexpected(error_unreachable());
		}
	}
	return make_frexp_inst(Instance{VecInstance{std::move(fracts)}},
	                       Instance{VecInstance{std::move(exps)}});
}

/// `insertBits()` builtin function.
[[nodiscard]] inline auto insertBits(Instance const & /*a1*/,
                                     Instance const & /*a2*/,
                                     Instance const & /*a3*/,
                                     Instance const & /*a4*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("insertBits"));
}

/// `inverseSqrt()` builtin function.
[[nodiscard]] inline auto inverseSqrt(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err = error_builtin(
	    "`inverseSqrt` expects a float or vector of float argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l) -> std::expected<LiteralInstance, Error> {
		switch (l.index()) {
			case 0:
				return std::unexpected(err);
			case 1: {
				auto const converted = l.convert_to(Type::abstract_float());
				if (!converted.has_value()) {
					return std::unexpected(
					    error_conversion(Type::abstract_int(), Type::abstract_float()));
				}
				return LiteralInstance::abstract_float(
				    1.0 / std::sqrt(converted->unwrap_abstract_float()));
			}
			case 2:
				return LiteralInstance::abstract_float(
				    1.0 / std::sqrt(l.unwrap_abstract_float()));
			case 3:
			case 4:
				return std::unexpected(err);
			case 5:
				return LiteralInstance::f32(1.0F / std::sqrt(l.unwrap_f32()));
			default:
				return LiteralInstance::half(
				    f16_div(f16::from_f32(1.0F), f16_sqrt(l.unwrap_f16())));
		}
	};
	if (auto const *lit = std::get_if<LiteralInstance>(&e)) {
		auto const res = lit_fn(*lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&e)) {
		auto const res = compwise_unary(*vec, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `ldexp()` builtin function.
// TODO(upstream): shader error if e2 > bias + 1
[[nodiscard]] inline auto ldexp(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	// from: https://docs.rs/libm/latest/src/libm/math/scalbn.rs.html#3-34
	auto const scalbn = [](double x, std::int32_t n) -> double {
		auto const x1p1023 =
		    std::bit_cast<double>(std::uint64_t{0x7FE0000000000000});
		auto const x1p53 = std::bit_cast<double>(std::uint64_t{0x4340000000000000});
		auto const x1p_1022 =
		    std::bit_cast<double>(std::uint64_t{0x0010000000000000});
		auto y = x;
		if (n > 1023) {
			y *= x1p1023;
			n -= 1023;
			if (n > 1023) {
				y *= x1p1023;
				n -= 1023;
				if (n > 1023) {
					n = 1023;
				}
			}
		} else if (n < -1022) {
			// make sure the final n < -53 to avoid double rounding in the
			// subnormal range
			y *= x1p_1022 * x1p53;
			n += 1022 - 53;
			if (n < -1022) {
				y *= x1p_1022 * x1p53;
				n += 1022 - 53;
				if (n < -1022) {
					n = -1022;
				}
			}
		}
		return y * std::bit_cast<double>(static_cast<std::uint64_t>(
		               static_cast<std::uint64_t>(0x3FF + n) << 52U));
	};
	auto const to_i32 = [](std::int64_t v) {
		return saturating_i32(static_cast<double>(v));
	};
	auto const lit_fn =
	    [&](LiteralInstance const &l1,
			    LiteralInstance const &l2) -> std::expected<LiteralInstance, Error> {
		auto const err = error_builtin(
		    "`ldexp` with scalar arguments expects a float and a i32 "
		    "arguments");
		if (l1.is_abstract_int() && l2.is_abstract_int()) {
			return LiteralInstance::abstract_float(
			    scalbn(static_cast<double>(l1.unwrap_abstract_int()),
					       to_i32(l2.unwrap_abstract_int())));
		}
		if (l1.is_abstract() && l2.is_abstract_int()) {
			return LiteralInstance::abstract_float(
			    scalbn(l1.unwrap_abstract_float(), to_i32(l2.unwrap_abstract_int())));
		}
		if (l1.is_abstract_int() && l2.is_i32()) {
			return LiteralInstance::f32(static_cast<float>(scalbn(
			    static_cast<double>(l1.unwrap_abstract_int()), l2.unwrap_i32())));
		}
		if (l1.is_abstract() && l2.is_i32()) {
			return LiteralInstance::f32(static_cast<float>(
			    scalbn(l1.unwrap_abstract_float(), l2.unwrap_i32())));
		}
		if (l1.is_f32() && l2.is_abstract_int()) {
			return LiteralInstance::f32(
			    static_cast<float>(scalbn(static_cast<double>(l1.unwrap_f32()),
					                          to_i32(l2.unwrap_abstract_int()))));
		}
		if (l1.is_f32() && l2.is_i32()) {
			return LiteralInstance::f32(static_cast<float>(
			    scalbn(static_cast<double>(l1.unwrap_f32()), l2.unwrap_i32())));
		}
		if (l1.is_f16() && l2.is_abstract_int()) {
			return LiteralInstance::half(f16::from_f64(
			    scalbn(l1.unwrap_f16().to_f64(), to_i32(l2.unwrap_abstract_int()))));
		}
		if (l1.is_f16() && l2.is_i32()) {
			return LiteralInstance::half(
			    f16::from_f64(scalbn(l1.unwrap_f16().to_f64(), l2.unwrap_i32())));
		}
		return std::unexpected(err);
	};
	auto const err =
	    error_builtin("`ldexp` expects two scalar or two vector arguments");
	if (auto const *lit1 = std::get_if<LiteralInstance>(&e1)) {
		auto const *const lit2 = std::get_if<LiteralInstance>(&e2);
		if (lit2 == nullptr) {
			return std::unexpected(err);
		}
		auto const res = lit_fn(*lit1, *lit2);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec1 = std::get_if<VecInstance>(&e1)) {
		auto const *const vec2 = std::get_if<VecInstance>(&e2);
		if (vec2 == nullptr) {
			return std::unexpected(err);
		}
		auto const res = compwise_binary(*vec1, *vec2, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `length()` builtin function.
[[nodiscard]] inline auto length(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err =
	    error_builtin("`length` expects a float or vector of float argument");
	if (auto const *lit = std::get_if<LiteralInstance>(&e)) {
		if (lit->is_abstract_int()) {
			auto const converted = e.convert_to(Type::abstract_float());
			if (!converted.has_value()) {
				return std::unexpected(error_unreachable());
			}
			return abs(*converted);
		}
		if (lit->ty().is_float()) {
			return abs(e);
		}
		return std::unexpected(err);
	}
	auto const *const vec = std::get_if<VecInstance>(&e);
	if (vec == nullptr) {
		return std::unexpected(err);
	}
	auto const squared = op_mul(*vec, *vec, ShaderStage::Exec);
	if (!squared.has_value()) {
		return std::unexpected(squared.error());
	}
	if (squared->components.empty()) {
		return std::unexpected(error_unreachable());
	}
	auto const *const first =
	    std::get_if<LiteralInstance>(&squared->components.front());
	if (first == nullptr) {
		return std::unexpected(error_unreachable());
	}
	auto sum = std::expected<LiteralInstance, Error>{*first};
	for (std::size_t i = 1; i < squared->components.size(); ++i) {
		if (!sum.has_value()) {
			return std::unexpected(sum.error());
		}
		auto const *const next =
		    std::get_if<LiteralInstance>(&squared->components[i]);
		if (next == nullptr) {
			return std::unexpected(error_unreachable());
		}
		sum = op_add(*sum, *next, ShaderStage::Exec);
	}
	if (!sum.has_value()) {
		return std::unexpected(sum.error());
	}
	return sqrt(Instance{*sum});
}

/// `max()` builtin function.
[[nodiscard]] inline auto max(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error>;

/// `min()` builtin function.
[[nodiscard]] inline auto min(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error>;

/// `max()` builtin function.
[[nodiscard]] inline auto max(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err =
	    error_builtin("`max` expects a scalar or vector of scalar argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l1,
			    LiteralInstance const &l2) -> std::expected<LiteralInstance, Error> {
		switch (l1.index()) {
			case 0:
				return std::unexpected(err);
			case 1:
				return LiteralInstance::abstract_int(
				    std::max(l1.unwrap_abstract_int(), l2.unwrap_abstract_int()));
			case 2:
				return LiteralInstance::abstract_float(
				    std::fmax(l1.unwrap_abstract_float(), l2.unwrap_abstract_float()));
			case 3:
				return LiteralInstance::i32(std::max(l1.unwrap_i32(), l2.unwrap_i32()));
			case 4:
				return LiteralInstance::u32(std::max(l1.unwrap_u32(), l2.unwrap_u32()));
			case 5:
				return LiteralInstance::f32(
				    std::fmax(l1.unwrap_f32(), l2.unwrap_f32()));
			default:
				return LiteralInstance::half(f16_max(l1.unwrap_f16(), l2.unwrap_f16()));
		}
	};
	auto const converted = convert(e1, e2);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("`max` arguments are incompatible"));
	}
	if (auto const *lit = std::get_if<LiteralInstance>(&converted->first)) {
		auto const *const other = std::get_if<LiteralInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = lit_fn(*lit, *other);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&converted->first)) {
		auto const *const other = std::get_if<VecInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = compwise_binary(*vec, *other, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `min()` builtin function.
[[nodiscard]] inline auto min(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err =
	    error_builtin("`min` expects a scalar or vector of scalar argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l1,
			    LiteralInstance const &l2) -> std::expected<LiteralInstance, Error> {
		switch (l1.index()) {
			case 0:
				return std::unexpected(err);
			case 1:
				return LiteralInstance::abstract_int(
				    std::min(l1.unwrap_abstract_int(), l2.unwrap_abstract_int()));
			case 2:
				return LiteralInstance::abstract_float(
				    std::fmin(l1.unwrap_abstract_float(), l2.unwrap_abstract_float()));
			case 3:
				return LiteralInstance::i32(std::min(l1.unwrap_i32(), l2.unwrap_i32()));
			case 4:
				return LiteralInstance::u32(std::min(l1.unwrap_u32(), l2.unwrap_u32()));
			case 5:
				return LiteralInstance::f32(
				    std::fmin(l1.unwrap_f32(), l2.unwrap_f32()));
			default:
				return LiteralInstance::half(f16_min(l1.unwrap_f16(), l2.unwrap_f16()));
		}
	};
	auto const converted = convert(e1, e2);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("`min` arguments are incompatible"));
	}
	if (auto const *lit = std::get_if<LiteralInstance>(&converted->first)) {
		auto const *const other = std::get_if<LiteralInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = lit_fn(*lit, *other);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&converted->first)) {
		auto const *const other = std::get_if<VecInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = compwise_binary(*vec, *other, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `mix()` builtin function.
[[nodiscard]] inline auto mix(Instance const &e1,
                              Instance const &e2,
                              Instance const &e3,
                              ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const err = error_builtin("`mix` arguments are incompatible");
	std::array<Type, 3> const tys = {e1.inner_ty(), e2.inner_ty(), e3.inner_ty()};
	auto const inner_ty = convert_all_ty(tys);
	if (!inner_ty.has_value()) {
		return std::unexpected(err);
	}
	auto const first = e1.convert_inner_to(*inner_ty);
	auto const second = e2.convert_inner_to(*inner_ty);
	auto const third = e3.convert_inner_to(*inner_ty);
	if (!first.has_value() || !second.has_value() || !third.has_value()) {
		return std::unexpected(err);
	}
	auto const converted = convert(*first, *second);
	if (!converted.has_value()) {
		return std::unexpected(err);
	}
	auto const &lhs = converted->first;
	auto const &rhs = converted->second;

	// TODO(upstream): is it ok with abstract int? it is supposed to be of
	// type `inner_ty`.
	auto const one = Instance{LiteralInstance::abstract_int(1)};
	auto const one_minus_third = op_sub(one, *third, stage);
	if (!one_minus_third.has_value()) {
		return std::unexpected(one_minus_third.error());
	}
	auto const lhs_scaled = op_mul(lhs, *one_minus_third, stage);
	if (!lhs_scaled.has_value()) {
		return std::unexpected(lhs_scaled.error());
	}
	auto const rhs_scaled = op_mul(rhs, *third, stage);
	if (!rhs_scaled.has_value()) {
		return std::unexpected(rhs_scaled.error());
	}
	return op_add(*lhs_scaled, *rhs_scaled, stage);
}

/// `modf()` builtin function.
[[nodiscard]] inline auto modf(Instance const & /*a1*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("modf"));
}

/// `normalize()` builtin function.
[[nodiscard]] inline auto normalize(Instance const &e, ShaderStage stage)
    -> std::expected<Instance, Error> {
	auto const len = length(e);
	if (!len.has_value()) {
		return std::unexpected(len.error());
	}
	return op_div(e, *len, stage);
}

/// `pow()` builtin function.
[[nodiscard]] inline auto pow(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err =
	    error_builtin("`pow` expects a scalar or vector of scalar argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l1,
			    LiteralInstance const &l2) -> std::expected<LiteralInstance, Error> {
		switch (l1.index()) {
			case 0:
				return std::unexpected(err);
			case 1: {
				auto const base = l1.convert_to(Type::abstract_float());
				auto const exp = l2.convert_to(Type::abstract_float());
				if (!base.has_value() || !exp.has_value()) {
					return std::unexpected(
					    error_conversion(Type::abstract_int(), Type::abstract_float()));
				}
				return LiteralInstance::abstract_float(std::pow(
				    base->unwrap_abstract_float(), exp->unwrap_abstract_float()));
			}
			case 2:
				return LiteralInstance::abstract_float(
				    std::pow(l1.unwrap_abstract_float(), l2.unwrap_abstract_float()));
			case 3:
			case 4:
				return std::unexpected(err);
			case 5:
				return LiteralInstance::f32(std::pow(l1.unwrap_f32(), l2.unwrap_f32()));
			default:
				return LiteralInstance::half(f16::from_f32(
				    std::pow(l1.unwrap_f16().to_f32(), l2.unwrap_f16().to_f32())));
		}
	};
	auto const converted = convert(e1, e2);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("`pow` arguments are incompatible"));
	}
	if (auto const *lit = std::get_if<LiteralInstance>(&converted->first)) {
		auto const *const other = std::get_if<LiteralInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = lit_fn(*lit, *other);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&converted->first)) {
		auto const *const other = std::get_if<VecInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = compwise_binary(*vec, *other, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `quantizeToF16()` builtin function.
[[nodiscard]] inline auto quantizeToF16(Instance const & /*a1*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("quantizeToF16"));
}

/// `reflect()` builtin function.
[[nodiscard]] inline auto reflect(Instance const & /*a1*/,
                                  Instance const & /*a2*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("reflect"));
}

/// `refract()` builtin function.
[[nodiscard]] inline auto refract(Instance const & /*a1*/,
                                  Instance const & /*a2*/,
                                  Instance const & /*a3*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("refract"));
}

/// `reverseBits()` builtin function.
[[nodiscard]] inline auto reverseBits(Instance const & /*a1*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("reverseBits"));
}

/// `saturate()` builtin function.
[[nodiscard]] inline auto saturate(Instance const &e)
    -> std::expected<Instance, Error> {
	auto const zero = Instance{LiteralInstance::abstract_float(0.0)};
	auto const one = Instance{LiteralInstance::abstract_float(1.0)};
	if (std::holds_alternative<LiteralInstance>(e)) {
		return clamp(e, zero, one);
	}
	if (auto const *vec = std::get_if<VecInstance>(&e)) {
		std::vector<Instance> zeros(vec->n(), zero);
		std::vector<Instance> ones(vec->n(), one);
		return clamp(e, Instance{VecInstance{std::move(zeros)}},
		             Instance{VecInstance{std::move(ones)}});
	}
	return std::unexpected(
	    error_builtin("`saturate` expects a float or vector of float argument"));
}

/// `sign()` builtin function.
[[nodiscard]] inline auto sign(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err =
	    error_builtin("`sign` expects a signed scalar or vector argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l) -> std::expected<LiteralInstance, Error> {
		switch (l.index()) {
			case 0:
				return std::unexpected(err);
			case 1: {
				auto const n = l.unwrap_abstract_int();
				return LiteralInstance::abstract_int(n == 0 ? 0 : (n < 0 ? -1 : 1));
			}
			case 2: {
				auto const n = l.unwrap_abstract_float();
				return LiteralInstance::abstract_float(
				    n == 0.0 ? n : (n > 0.0 ? 1.0 : -1.0));
			}
			case 3: {
				auto const n = l.unwrap_i32();
				return LiteralInstance::i32(n == 0 ? 0 : (n < 0 ? -1 : 1));
			}
			case 4:
				return std::unexpected(err);
			case 5: {
				auto const n = l.unwrap_f32();
				return LiteralInstance::f32(n == 0.0F ? n : (n > 0.0F ? 1.0F : -1.0F));
			}
			default: {
				auto const n = l.unwrap_f16();
				return LiteralInstance::half(n.is_zero() ? n : f16_signum(n));
			}
		}
	};
	if (auto const *lit = std::get_if<LiteralInstance>(&e)) {
		auto const res = lit_fn(*lit);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&e)) {
		auto const res = compwise_unary(*vec, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `smoothstep()` builtin function.
[[nodiscard]] inline auto smoothstep(Instance const & /*low*/,
                                     Instance const & /*high*/,
                                     Instance const & /*x*/)
    -> std::expected<Instance, Error> {
	return std::unexpected(error_todo("smoothstep"));
}

/// `step()` builtin function.
[[nodiscard]] inline auto step(Instance const &edge, Instance const &x)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const err =
	    error_builtin("`step` expects a float or vector of float argument");
	auto const lit_fn =
	    [&](LiteralInstance const &l1,
			    LiteralInstance const &l2) -> std::expected<LiteralInstance, Error> {
		switch (l1.index()) {
			case 0:
				return std::unexpected(err);
			case 1: {
				auto const a = l1.convert_to(Type::abstract_float());
				auto const b = l2.convert_to(Type::abstract_float());
				if (!a.has_value() || !b.has_value()) {
					return std::unexpected(
					    error_conversion(Type::abstract_int(), Type::abstract_float()));
				}
				return LiteralInstance::abstract_float(
				    a->unwrap_abstract_float() <= b->unwrap_abstract_float() ? 1.0
						                                                         : 0.0);
			}
			case 2:
				return LiteralInstance::abstract_float(
				    l1.unwrap_abstract_float() <= l2.unwrap_abstract_float() ? 1.0
						                                                         : 0.0);
			case 3:
			case 4:
				return std::unexpected(err);
			case 5:
				return LiteralInstance::f32(l1.unwrap_f32() <= l2.unwrap_f32() ? 1.0F
				                                                               : 0.0F);
			default:
				return LiteralInstance::half(f16_le(l1.unwrap_f16(), l2.unwrap_f16())
				                                 ? f16::from_f32(1.0F)
																				 : f16::from_f32(0.0F));
		}
	};
	auto const converted = convert(edge, x);
	if (!converted.has_value()) {
		return std::unexpected(error_builtin("`step` arguments are incompatible"));
	}
	if (auto const *lit = std::get_if<LiteralInstance>(&converted->first)) {
		auto const *const other = std::get_if<LiteralInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = lit_fn(*lit, *other);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	if (auto const *vec = std::get_if<VecInstance>(&converted->first)) {
		auto const *const other = std::get_if<VecInstance>(&converted->second);
		if (other == nullptr) {
			return std::unexpected(err);
		}
		auto const res = compwise_binary(*vec, *other, lit_fn);
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return Instance{*res};
	}
	return std::unexpected(err);
}

/// `transpose()` builtin function.
[[nodiscard]] inline auto transpose(Instance const &e)
    -> std::expected<Instance, Error> {
	auto const *const mat = std::get_if<MatInstance>(&e);
	if (mat == nullptr) {
		return std::unexpected(
		    error_builtin("`transpose` expects a matrix argument"));
	}
	return Instance{transpose(*mat)};
}

// ------
// ATOMIC
// ------
// reference: <https://www.w3.org/TR/WGSL/#atomic-builtin-functions>

/// `atomicLoad()` builtin function.
[[nodiscard]] inline auto atomicLoad(Instance const &e)
    -> std::expected<Instance, Error> {
	auto const err =
	    error_builtin("`atomicLoad` expects a pointer to atomic argument");
	auto const *const ptr = std::get_if<PtrInstance>(&e);
	if (ptr == nullptr) {
		return std::unexpected(err);
	}
	auto const target = ptr->ptr.read();
	if (!target.has_value()) {
		return std::unexpected(target.error());
	}
	auto const *const atom = std::get_if<AtomicInstance>(*target);
	if (atom == nullptr) {
		return std::unexpected(err);
	}
	return atom->inner();
}

/// `atomicStore()` builtin function.
[[nodiscard]] inline auto atomicStore(Instance const &e1, Instance const &e2)
    -> std::expected<void, Error> {
	auto const err =
	    error_builtin("`atomicStore` expects a pointer to atomic argument");
	auto const *const ptr = std::get_if<PtrInstance>(&e1);
	if (ptr == nullptr) {
		return std::unexpected(err);
	}
	auto ref = ptr->ptr;
	auto target = ref.read_write();
	if (!target.has_value()) {
		return std::unexpected(target.error());
	}
	auto *const atom = std::get_if<AtomicInstance>(*target);
	if (atom == nullptr) {
		return std::unexpected(err);
	}
	auto const ty = atom->inner().ty();
	auto const converted = e2.convert_to(ty);
	if (!converted.has_value()) {
		return std::unexpected(error_param_type(ty, e2.ty()));
	}
	*atom = AtomicInstance{*converted};
	return {};
}

/// `atomicAdd()` builtin function.
[[nodiscard]] inline auto atomicAdd(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	auto const initial = atomicLoad(e1);
	if (!initial.has_value()) {
		return std::unexpected(initial.error());
	}
	auto const next = op_add(*initial, e2, ShaderStage::Exec);
	if (!next.has_value()) {
		return std::unexpected(next.error());
	}
	auto const stored = atomicStore(e1, *next);
	if (!stored.has_value()) {
		return std::unexpected(stored.error());
	}
	return *initial;
}

/// `atomicSub()` builtin function.
[[nodiscard]] inline auto atomicSub(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	auto const initial = atomicLoad(e1);
	if (!initial.has_value()) {
		return std::unexpected(initial.error());
	}
	auto const next = op_sub(*initial, e2, ShaderStage::Exec);
	if (!next.has_value()) {
		return std::unexpected(next.error());
	}
	auto const stored = atomicStore(e1, *next);
	if (!stored.has_value()) {
		return std::unexpected(stored.error());
	}
	return *initial;
}

/// `atomicMax()` builtin function.
[[nodiscard]] inline auto atomicMax(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	auto const initial = atomicLoad(e1);
	if (!initial.has_value()) {
		return std::unexpected(initial.error());
	}
	auto const next = max(*initial, e2);
	if (!next.has_value()) {
		return std::unexpected(next.error());
	}
	auto const stored = atomicStore(e1, *next);
	if (!stored.has_value()) {
		return std::unexpected(stored.error());
	}
	return *initial;
}

/// `atomicMin()` builtin function.
[[nodiscard]] inline auto atomicMin(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	auto const initial = atomicLoad(e1);
	if (!initial.has_value()) {
		return std::unexpected(initial.error());
	}
	auto const next = min(*initial, e2);
	if (!next.has_value()) {
		return std::unexpected(next.error());
	}
	auto const stored = atomicStore(e1, *next);
	if (!stored.has_value()) {
		return std::unexpected(stored.error());
	}
	return *initial;
}

/// `atomicAnd()` builtin function.
[[nodiscard]] inline auto atomicAnd(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	auto const initial = atomicLoad(e1);
	if (!initial.has_value()) {
		return std::unexpected(initial.error());
	}
	auto const next = op_bitand(*initial, e2);
	if (!next.has_value()) {
		return std::unexpected(next.error());
	}
	auto const stored = atomicStore(e1, *next);
	if (!stored.has_value()) {
		return std::unexpected(stored.error());
	}
	return *initial;
}

/// `atomicOr()` builtin function.
[[nodiscard]] inline auto atomicOr(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	auto const initial = atomicLoad(e1);
	if (!initial.has_value()) {
		return std::unexpected(initial.error());
	}
	auto const next = op_bitor(*initial, e2);
	if (!next.has_value()) {
		return std::unexpected(next.error());
	}
	auto const stored = atomicStore(e1, *next);
	if (!stored.has_value()) {
		return std::unexpected(stored.error());
	}
	return *initial;
}

/// `atomicXor()` builtin function.
[[nodiscard]] inline auto atomicXor(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	auto const initial = atomicLoad(e1);
	if (!initial.has_value()) {
		return std::unexpected(initial.error());
	}
	auto const next = op_bitxor(*initial, e2);
	if (!next.has_value()) {
		return std::unexpected(next.error());
	}
	auto const stored = atomicStore(e1, *next);
	if (!stored.has_value()) {
		return std::unexpected(stored.error());
	}
	return *initial;
}

/// `atomicExchange()` builtin function.
[[nodiscard]] inline auto atomicExchange(Instance const &e1, Instance const &e2)
    -> std::expected<Instance, Error> {
	auto const initial = atomicLoad(e1);
	if (!initial.has_value()) {
		return std::unexpected(initial.error());
	}
	auto const stored = atomicStore(e1, e2);
	if (!stored.has_value()) {
		return std::unexpected(stored.error());
	}
	return *initial;
}

/// `atomicCompareExchangeWeak()` builtin function.
[[nodiscard]] inline auto atomicCompareExchangeWeak(Instance const &atomic_ptr,
                                                    Instance const &cmp,
                                                    Instance const &v)
    -> std::expected<Instance, Error> {
	auto const old_value = atomicLoad(atomic_ptr);
	if (!old_value.has_value()) {
		return std::unexpected(old_value.error());
	}
	auto const ty = old_value->ty();
	auto const converted_cmp = cmp.convert_to(ty);
	if (!converted_cmp.has_value()) {
		return std::unexpected(error_param_type(ty, cmp.ty()));
	}
	auto const converted_v = v.convert_to(ty);
	if (!converted_v.has_value()) {
		return std::unexpected(error_param_type(ty, v.ty()));
	}
	auto const exchanged = *old_value == *converted_cmp;
	if (exchanged) {
		auto const stored = atomicStore(atomic_ptr, *converted_v);
		if (!stored.has_value()) {
			return std::unexpected(stored.error());
		}
	}
	auto const struct_ty =
	    builtin_detail::atomic_compare_exchange_struct_type(old_value->ty());
	std::vector<Instance> members = {
	    *old_value, Instance{LiteralInstance::boolean(exchanged)}};
	return Instance{StructInstance{std::make_shared<StructType const>(struct_ty),
	                               std::move(members)}};
}

// ------------
// DATA PACKING
// ------------
// reference: <https://www.w3.org/TR/WGSL/#pack-builtin-functions>

namespace builtin_detail {

/// Convert to `vecN<f32>`/`vecN<i32>`/`vecN<u32>` and return its components.
[[nodiscard]] inline auto convert_to_vec(Instance const &e,
                                         std::size_t n,
                                         Type const &element)
    -> std::optional<VecInstance> {
	auto const converted = e.convert_to(Type::vec(n, element));
	if (!converted.has_value()) {
		return std::nullopt;
	}
	auto const *const vec = std::get_if<VecInstance>(&*converted);
	if (vec == nullptr) {
		return std::nullopt;
	}
	return *vec;
}

}  // namespace builtin_detail

/// `pack4x8snorm()` builtin function.
[[nodiscard]] inline auto pack4x8snorm(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 4, Type::f32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack4x8snorm` expects a `vec4<f32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 4; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const val = lit->unwrap_f32();
		auto const bits = saturating_i8(static_cast<double>(
		    std::floor(0.5F + 127.0F * std::clamp(val, -1.0F, 1.0F))));
		result |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(bits))
		          << (8U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

/// `pack4x8unorm()` builtin function.
[[nodiscard]] inline auto pack4x8unorm(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 4, Type::f32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack4x8unorm` expects a `vec4<f32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 4; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const val = lit->unwrap_f32();
		auto const bits =
		    static_cast<std::uint8_t>(saturating_u32(static_cast<double>(
		        std::floor(0.5F + 255.0F * std::clamp(val, 0.0F, 1.0F)))));
		result |= static_cast<std::uint32_t>(bits) << (8U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

/// `pack4xI8()` builtin function.
[[nodiscard]] inline auto pack4xI8(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 4, Type::i32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack4xI8` expects a `vec4<i32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 4; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const val = lit->unwrap_i32();
		result |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(
		              static_cast<std::uint32_t>(val) & 0xFFU))
		          << (8U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

/// `pack4xU8()` builtin function.
[[nodiscard]] inline auto pack4xU8(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 4, Type::u32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack4xU8` expects a `vec4<u32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 4; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const val = lit->unwrap_u32();
		result |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(val & 0xFFU))
		          << (8U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

/// `pack4xI8Clamp()` builtin function.
[[nodiscard]] inline auto pack4xI8Clamp(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 4, Type::i32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack4xI8Clamp` expects a `vec4<i32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 4; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const val = lit->unwrap_i32();
		auto const clamped = std::clamp(val, -128, 127);
		result |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(
		              static_cast<std::uint32_t>(clamped) & 0xFFU))
		          << (8U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

/// `pack4xU8Clamp()` builtin function.
[[nodiscard]] inline auto pack4xU8Clamp(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 4, Type::u32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack4xU8Clamp` expects a `vec4<u32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 4; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const val = std::min(lit->unwrap_u32(), 255U);
		result |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(val))
		          << (8U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

/// `pack2x16snorm()` builtin function.
[[nodiscard]] inline auto pack2x16snorm(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 2, Type::f32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack2x16snorm` expects a `vec2<f32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 2; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const val = lit->unwrap_f32();
		auto const bits = saturating_i16(static_cast<double>(
		    std::floor(0.5F + 32767.0F * std::clamp(val, -1.0F, 1.0F))));
		result |= static_cast<std::uint32_t>(static_cast<std::uint16_t>(bits))
		          << (16U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

/// `pack2x16unorm()` builtin function.
[[nodiscard]] inline auto pack2x16unorm(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 2, Type::f32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack2x16unorm` expects a `vec2<f32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 2; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const val = lit->unwrap_f32();
		auto const bits =
		    static_cast<std::uint16_t>(saturating_u32(static_cast<double>(
		        std::floor(0.5F + 65535.0F * std::clamp(val, 0.0F, 1.0F)))));
		result |= static_cast<std::uint32_t>(bits) << (16U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

/// `pack2x16float()` builtin function.
[[nodiscard]] inline auto pack2x16float(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const vec = convert_to_vec(e, 2, Type::f32());
	if (!vec.has_value()) {
		return std::unexpected(
		    error_builtin("`pack2x16float` expects a `vec2<f32>` argument"));
	}
	auto result = std::uint32_t{0};
	for (std::size_t i = 0; i < 2; ++i) {
		auto const *const comp = vec->get(i);
		if (comp == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const *const lit = std::get_if<LiteralInstance>(comp);
		if (lit == nullptr) {
			return std::unexpected(error_unreachable());
		}
		auto const bits = f16::from_f32(lit->unwrap_f32()).to_bits();
		result |= static_cast<std::uint32_t>(bits) << (16U * i);
	}
	return Instance{LiteralInstance::u32(result)};
}

namespace builtin_detail {

/// The `u32` argument of the `unpack*` builtins.
[[nodiscard]] inline auto unpack_input(Instance const &e, std::string_view name)
    -> std::expected<std::uint32_t, Error> {
	auto const converted = e.convert_to(Type::u32());
	if (!converted.has_value()) {
		return std::unexpected(
		    error_builtin("`" + std::string{name} + "` expects a `u32` argument"));
	}
	auto const *const lit = std::get_if<LiteralInstance>(&*converted);
	if (lit == nullptr) {
		return std::unexpected(error_unreachable());
	}
	return lit->unwrap_u32();
}

}  // namespace builtin_detail

/// `unpack4x8snorm()` builtin function.
[[nodiscard]] inline auto unpack4x8snorm(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const value = unpack_input(e, "unpack4x8snorm");
	if (!value.has_value()) {
		return std::unexpected(value.error());
	}
	std::vector<Instance> components;
	for (std::size_t i = 0; i < 4; ++i) {
		auto const byte = static_cast<std::uint8_t>((*value >> (8U * i)) & 0xFFU);
		auto const c = static_cast<std::int8_t>(byte);
		auto const f = std::max(static_cast<float>(c) / 127.0F, -1.0F);
		components.push_back(Instance{LiteralInstance::f32(f)});
	}
	return Instance{VecInstance{std::move(components)}};
}

/// `unpack4x8unorm()` builtin function.
[[nodiscard]] inline auto unpack4x8unorm(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const value = unpack_input(e, "unpack4x8unorm");
	if (!value.has_value()) {
		return std::unexpected(value.error());
	}
	std::vector<Instance> components;
	for (std::size_t i = 0; i < 4; ++i) {
		auto const byte = static_cast<std::uint8_t>((*value >> (8U * i)) & 0xFFU);
		components.push_back(
		    Instance{LiteralInstance::f32(static_cast<float>(byte) / 255.0F)});
	}
	return Instance{VecInstance{std::move(components)}};
}

/// `unpack4xI8()` builtin function.
[[nodiscard]] inline auto unpack4xI8(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const value = unpack_input(e, "unpack4xI8");
	if (!value.has_value()) {
		return std::unexpected(value.error());
	}
	std::vector<Instance> components;
	for (std::size_t i = 0; i < 4; ++i) {
		auto const byte = static_cast<std::uint8_t>((*value >> (8U * i)) & 0xFFU);
		auto const c = static_cast<std::int8_t>(byte);
		components.push_back(
		    Instance{LiteralInstance::i32(static_cast<std::int32_t>(c))});
	}
	return Instance{VecInstance{std::move(components)}};
}

/// `unpack4xU8()` builtin function.
[[nodiscard]] inline auto unpack4xU8(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const value = unpack_input(e, "unpack4xU8");
	if (!value.has_value()) {
		return std::unexpected(value.error());
	}
	std::vector<Instance> components;
	for (std::size_t i = 0; i < 4; ++i) {
		auto const byte = static_cast<std::uint8_t>((*value >> (8U * i)) & 0xFFU);
		components.push_back(
		    Instance{LiteralInstance::u32(static_cast<std::uint32_t>(byte))});
	}
	return Instance{VecInstance{std::move(components)}};
}

/// `unpack2x16snorm()` builtin function.
[[nodiscard]] inline auto unpack2x16snorm(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const value = unpack_input(e, "unpack2x16snorm");
	if (!value.has_value()) {
		return std::unexpected(value.error());
	}
	std::array<std::int16_t, 2> const halves = {
	    static_cast<std::int16_t>(static_cast<std::uint16_t>(*value & 0xFFFFU)),
	    static_cast<std::int16_t>(
	        static_cast<std::uint16_t>((*value >> 16U) & 0xFFFFU))};
	std::vector<Instance> components;
	for (auto const c : halves) {
		auto const f = std::max(static_cast<float>(c) / 32767.0F, -1.0F);
		components.push_back(Instance{LiteralInstance::f32(f)});
	}
	return Instance{VecInstance{std::move(components)}};
}

/// `unpack2x16unorm()` builtin function.
[[nodiscard]] inline auto unpack2x16unorm(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const value = unpack_input(e, "unpack2x16unorm");
	if (!value.has_value()) {
		return std::unexpected(value.error());
	}
	std::array<std::uint16_t, 2> const halves = {
	    static_cast<std::uint16_t>(*value & 0xFFFFU),
	    static_cast<std::uint16_t>((*value >> 16U) & 0xFFFFU)};
	std::vector<Instance> components;
	for (auto const c : halves) {
		components.push_back(
		    Instance{LiteralInstance::f32(static_cast<float>(c) / 65535.0F)});
	}
	return Instance{VecInstance{std::move(components)}};
}

/// `unpack2x16float()` builtin function.
[[nodiscard]] inline auto unpack2x16float(Instance const &e)
    -> std::expected<Instance, Error> {
	using namespace builtin_detail;
	auto const value = unpack_input(e, "unpack2x16float");
	if (!value.has_value()) {
		return std::unexpected(value.error());
	}
	std::array<std::uint16_t, 2> const halves = {
	    static_cast<std::uint16_t>(*value & 0xFFFFU),
	    static_cast<std::uint16_t>((*value >> 16U) & 0xFFFFU)};
	std::vector<Instance> components;
	for (auto const c : halves) {
		components.push_back(
		    Instance{LiteralInstance::f32(f16::from_bits(c).to_f32())});
	}
	return Instance{VecInstance{std::move(components)}};
}

// -----------------------
// 10. builtin dispatch (mod.rs)
// -----------------------

/// Call a built-in function (wgsl-types `call_builtin_fn`).
///
/// The arguments must be loaded.
///
/// Includes built-in constructors and zero-value constructors, *except* the
/// struct zero-value constructor, since it requires knowledge of the struct
/// type. See `call_ctor` or `Instance::zero_value` for that.
///
/// Returns `std::nullopt` for the calls that do not produce a value
/// (`atomicStore` and the barrier primitives), mirroring Rust's
/// `Result<Option<Instance>, E>`.
///
/// Textures, samplers and derivatives are not implemented: such calls fall
/// through to the `Signature` error.
[[nodiscard]] inline auto call_builtin_fn(
    std::string_view name,
    std::optional<std::span<TpltParam const>> tplt,
    std::span<Instance const> args,
    ShaderStage stage) -> std::expected<std::optional<Instance>, Error> {
	using result = std::expected<std::optional<Instance>, Error>;
	using unary_fn = std::expected<Instance, Error> (*)(Instance const &);
	using binary_fn =
	    std::expected<Instance, Error> (*)(Instance const &, Instance const &);
	using ternary_fn = std::expected<Instance, Error> (*)(
	    Instance const &, Instance const &, Instance const &);

	auto const has_tplt = tplt.has_value();
	auto const tplt_args =
	    tplt.has_value() ? *tplt : std::span<TpltParam const>{};
	auto const n = args.size();
	auto const some = [](std::expected<Instance, Error> &&res) -> result {
		if (!res.has_value()) {
			return std::unexpected(res.error());
		}
		return std::optional<Instance>{std::move(*res)};
	};

	// -- constructors --

	if (name == "array") {
		if (has_tplt) {
			auto const t = ArrayTemplate::parse(tplt_args);
			if (!t.has_value()) {
				return std::unexpected(t.error());
			}
			if (args.empty()) {
				return some(Instance::zero_value(t->ty()));
			}
			if (!t->n.has_value()) {
				return std::unexpected(error_template_args("array"));
			}
			return some(ctor_array_t(t->inner_ty(), *t->n, args));
		}
		return some(ctor_array(args));
	}
	if (name == "bool" && !has_tplt) {
		if (args.empty()) {
			return some(Instance::zero_value(Type::boolean()));
		}
		if (n == 1) {
			return some(ctor_bool(args[0]));
		}
	}
	if (name == "i32" && !has_tplt) {
		if (args.empty()) {
			return some(Instance::zero_value(Type::i32()));
		}
		if (n == 1) {
			return some(ctor_i32(args[0]));
		}
	}
	if (name == "u32" && !has_tplt) {
		if (args.empty()) {
			return some(Instance::zero_value(Type::u32()));
		}
		if (n == 1) {
			return some(ctor_u32(args[0]));
		}
	}
	if (name == "f32" && !has_tplt) {
		if (args.empty()) {
			return some(Instance::zero_value(Type::f32()));
		}
		if (n == 1) {
			return some(ctor_f32(args[0], stage));
		}
	}
	if (name == "f16" && !has_tplt) {
		if (args.empty()) {
			return some(Instance::zero_value(Type::half()));
		}
		if (n == 1) {
			return some(ctor_f16(args[0], stage));
		}
	}
	{
		struct MatDim {
			std::size_t c;
			std::size_t r;
		};
		static constexpr std::array<std::pair<std::string_view, MatDim>, 9> MATS = {
		    {{"mat2x2", {2, 2}},
				 {"mat2x3", {2, 3}},
				 {"mat2x4", {2, 4}},
				 {"mat3x2", {3, 2}},
				 {"mat3x3", {3, 3}},
				 {"mat3x4", {3, 4}},
				 {"mat4x2", {4, 2}},
				 {"mat4x3", {4, 3}},
				 {"mat4x4", {4, 4}}}};
		for (auto const &[mat_name_str, dim] : MATS) {
			if (name != mat_name_str) {
				continue;
			}
			if (has_tplt) {
				auto const t = MatTemplate::parse(tplt_args);
				if (!t.has_value()) {
					return std::unexpected(t.error());
				}
				if (args.empty()) {
					return some(Instance::zero_value(t->ty(dim.c, dim.r)));
				}
				return some(ctor_mat_t(dim.c, dim.r, t->inner_ty(), args, stage));
			}
			return some(ctor_mat(dim.c, dim.r, args));
		}
	}
	if (name == "vec2" || name == "vec3" || name == "vec4") {
		auto const count = static_cast<std::size_t>(name.back() - '0');
		if (has_tplt) {
			auto const t = VecTemplate::parse(tplt_args);
			if (!t.has_value()) {
				return std::unexpected(t.error());
			}
			if (args.empty()) {
				return some(Instance::zero_value(t->ty(count)));
			}
			return some(ctor_vec_t(count, t->inner_ty(), args, stage));
		}
		return some(ctor_vec(count, args));
	}

	// -- bitcast --

	if (name == "bitcast" && has_tplt && n == 1) {
		auto const t = BitcastTemplate::parse(tplt_args);
		if (!t.has_value()) {
			return std::unexpected(t.error());
		}
		return some(bitcast_t(t->ty(), args[0]));
	}

	// -- one-argument builtins --

	if (!has_tplt && n == 1) {
		static constexpr std::array<std::pair<std::string_view, unary_fn>, 59>
		    UNARY = {{{"abs", &abs},
				          {"acos", &acos},
				          {"acosh", &acosh},
				          {"all", &all},
				          {"any", &any},
				          {"arrayLength", &arrayLength},
				          {"asin", &asin},
				          {"asinh", &asinh},
				          {"atan", &atan},
				          {"atanh", &atanh},
				          {"atomicLoad", &atomicLoad},
				          {"ceil", &ceil},
				          {"cos", &cos},
				          {"cosh", &cosh},
				          {"countLeadingZeros", &countLeadingZeros},
				          {"countOneBits", &countOneBits},
				          {"countTrailingZeros", &countTrailingZeros},
				          {"degrees", &degrees},
				          {"determinant", &determinant},
				          {"exp", &exp},
				          {"exp2", &exp2},
				          {"firstLeadingBit", &firstLeadingBit},
				          {"firstTrailingBit", &firstTrailingBit},
				          {"floor", &floor},
				          {"frexp", &frexp},
				          {"inverseSqrt", &inverseSqrt},
				          {"length", &length},
				          {"log", &log},
				          {"log2", &log2},
				          {"modf", &modf},
				          {"pack2x16float", &pack2x16float},
				          {"pack2x16snorm", &pack2x16snorm},
				          {"pack2x16unorm", &pack2x16unorm},
				          {"pack4x8snorm", &pack4x8snorm},
				          {"pack4x8unorm", &pack4x8unorm},
				          {"pack4xI8", &pack4xI8},
				          {"pack4xI8Clamp", &pack4xI8Clamp},
				          {"pack4xU8", &pack4xU8},
				          {"pack4xU8Clamp", &pack4xU8Clamp},
				          {"quantizeToF16", &quantizeToF16},
				          {"radians", &radians},
				          {"reverseBits", &reverseBits},
				          {"round", &round},
				          {"saturate", &saturate},
				          {"sign", &sign},
				          {"sin", &sin},
				          {"sinh", &sinh},
				          {"sqrt", &sqrt},
				          {"tan", &tan},
				          {"tanh", &tanh},
				          {"transpose", &transpose},
				          {"trunc", &trunc},
				          {"unpack2x16float", &unpack2x16float},
				          {"unpack2x16snorm", &unpack2x16snorm},
				          {"unpack2x16unorm", &unpack2x16unorm},
				          {"unpack4x8snorm", &unpack4x8snorm},
				          {"unpack4x8unorm", &unpack4x8unorm},
				          {"unpack4xI8", &unpack4xI8},
				          {"unpack4xU8", &unpack4xU8}}};
		for (auto const &[fn_name, fn] : UNARY) {
			if (name == fn_name) {
				return some(fn(args[0]));
			}
		}
	}

	// -- two-argument builtins --

	if (!has_tplt && n == 2) {
		static constexpr std::array<std::pair<std::string_view, binary_fn>, 17>
		    BINARY = {{{"atan2", &atan2},
				           {"atomicAdd", &atomicAdd},
				           {"atomicAnd", &atomicAnd},
				           {"atomicExchange", &atomicExchange},
				           {"atomicMax", &atomicMax},
				           {"atomicMin", &atomicMin},
				           {"atomicOr", &atomicOr},
				           {"atomicSub", &atomicSub},
				           {"atomicXor", &atomicXor},
				           {"dot4I8Packed", &dot4I8Packed},
				           {"dot4U8Packed", &dot4U8Packed},
				           {"ldexp", &ldexp},
				           {"max", &max},
				           {"min", &min},
				           {"pow", &pow},
				           {"reflect", &reflect},
				           {"step", &step}}};
		for (auto const &[fn_name, fn] : BINARY) {
			if (name == fn_name) {
				return some(fn(args[0], args[1]));
			}
		}
		if (name == "cross") {
			return some(cross(args[0], args[1], stage));
		}
		if (name == "distance") {
			return some(distance(args[0], args[1], stage));
		}
		if (name == "dot") {
			return some(dot(args[0], args[1], stage));
		}
		if (name == "atomicStore") {
			auto const stored = atomicStore(args[0], args[1]);
			if (!stored.has_value()) {
				return std::unexpected(stored.error());
			}
			return std::optional<Instance>{};
		}
	}

	// -- three-argument builtins --

	if (!has_tplt && n == 3) {
		static constexpr std::array<std::pair<std::string_view, ternary_fn>, 8>
		    TERNARY = {{{"atomicCompareExchangeWeak", &atomicCompareExchangeWeak},
				            {"clamp", &clamp},
				            {"extractBits", &extractBits},
				            {"faceForward", &faceForward},
				            {"fma", &fma},
				            {"refract", &refract},
				            {"select", &select},
				            {"smoothstep", &smoothstep}}};
		for (auto const &[fn_name, fn] : TERNARY) {
			if (name == fn_name) {
				return some(fn(args[0], args[1], args[2]));
			}
		}
		if (name == "mix") {
			return some(mix(args[0], args[1], args[2], stage));
		}
	}

	// -- four-argument builtins --

	if (!has_tplt && n == 4 && name == "insertBits") {
		return some(insertBits(args[0], args[1], args[2], args[3]));
	}

	// -- builtins with a stage argument --

	if (!has_tplt && n == 1) {
		if (name == "fract") {
			return some(fract(args[0], stage));
		}
		if (name == "normalize") {
			return some(normalize(args[0], stage));
		}
	}

	// -- synchronization: barrier primitives are no-ops on the CPU --

	if (!has_tplt && args.empty() &&
	    (name == "storageBarrier" || name == "textureBarrier" ||
	     name == "workgroupBarrier")) {
		return std::optional<Instance>{};
	}

	// -- fall-through: no signature matched --

	CallSignature signature;
	signature.name = std::string{name};
	if (has_tplt) {
		signature.tplt = std::vector<TpltParam>(tplt_args.begin(), tplt_args.end());
	}
	signature.args.reserve(args.size());
	for (auto const &arg : args) {
		signature.args.push_back(arg.ty());
	}
	return std::unexpected(error_signature(std::move(signature)));
}

/// Call a binary operator (wgsl-types `call_binary_op`).
///
/// In practice `&&` and `||` are short-circuiting; calling them here does not
/// short-circuit, as `lhs` and `rhs` are already computed.
[[nodiscard]] inline auto call_binary_op(BinaryOperator op,
                                         Instance const &lhs,
                                         Instance const &rhs,
                                         ShaderStage stage)
    -> std::expected<Instance, Error> {
	switch (op) {
		case BinaryOperator::ShortCircuitOr:
			return op_or(lhs, rhs);
		case BinaryOperator::ShortCircuitAnd:
			return op_and(lhs, rhs);
		case BinaryOperator::Addition:
			return op_add(lhs, rhs, stage);
		case BinaryOperator::Subtraction:
			return op_sub(lhs, rhs, stage);
		case BinaryOperator::Multiplication:
			return op_mul(lhs, rhs, stage);
		case BinaryOperator::Division:
			return op_div(lhs, rhs, stage);
		case BinaryOperator::Remainder:
			return op_rem(lhs, rhs, stage);
		case BinaryOperator::Equality:
			return op_eq(lhs, rhs);
		case BinaryOperator::Inequality:
			return op_ne(lhs, rhs);
		case BinaryOperator::LessThan:
			return op_lt(lhs, rhs);
		case BinaryOperator::LessThanEqual:
			return op_le(lhs, rhs);
		case BinaryOperator::GreaterThan:
			return op_gt(lhs, rhs);
		case BinaryOperator::GreaterThanEqual:
			return op_ge(lhs, rhs);
		case BinaryOperator::BitwiseOr:
			return op_bitor(lhs, rhs);
		case BinaryOperator::BitwiseAnd:
			return op_bitand(lhs, rhs);
		case BinaryOperator::BitwiseXor:
			return op_bitxor(lhs, rhs);
		case BinaryOperator::ShiftLeft:
			return op_shl(lhs, rhs, stage);
		case BinaryOperator::ShiftRight:
			return op_shr(lhs, rhs, stage);
	}
	return std::unexpected(error_binary(op, lhs.ty(), rhs.ty()));
}

/// Call a unary operator (wgsl-types `call_unary_op`).
[[nodiscard]] inline auto call_unary_op(UnaryOperator op,
                                        Instance const &operand)
    -> std::expected<Instance, Error> {
	switch (op) {
		case UnaryOperator::LogicalNegation:
			return op_not(operand);
		case UnaryOperator::Negation:
			return op_neg(operand);
		case UnaryOperator::BitwiseComplement:
			return op_bitnot(operand);
		case UnaryOperator::AddressOf:
			return op_ref(operand);
		case UnaryOperator::Indirection:
			return op_deref(operand);
	}
	return std::unexpected(error_unary(op, operand.ty()));
}

/// Construct a builtin type (wgsl-types `builtin_type`).
///
/// Includes all builtin types such as `vec3<f32>`, but not their predeclared
/// aliases (`vec3f`).
///
/// Deviation: textures and samplers are not implemented in this port; their
/// names return the "not implemented" error instead of a `Type::Texture` /
/// `Type::Sampler`.
[[nodiscard]] inline auto builtin_type(
    std::string_view name,
    std::optional<std::span<TpltParam const>> tplt)
    -> std::expected<Type, Error> {
	auto const tplt_args =
	    tplt.has_value() ? *tplt : std::span<TpltParam const>{};

	if (tplt.has_value()) {
		if (name == "array") {
			auto const t = ArrayTemplate::parse(tplt_args);
			if (!t.has_value()) {
				return std::unexpected(t.error());
			}
			return t->ty();
		}
		if (name == "vec2" || name == "vec3" || name == "vec4") {
			auto const t = VecTemplate::parse(tplt_args);
			if (!t.has_value()) {
				return std::unexpected(t.error());
			}
			return t->ty(static_cast<std::size_t>(name.back() - '0'));
		}
		static constexpr std::array<std::pair<std::string_view, std::size_t>, 9>
		    MATS = {{{"mat2x2", 22},
				         {"mat2x3", 23},
				         {"mat2x4", 24},
				         {"mat3x2", 32},
				         {"mat3x3", 33},
				         {"mat3x4", 34},
				         {"mat4x2", 42},
				         {"mat4x3", 43},
				         {"mat4x4", 44}}};
		for (auto const &[mat_name_str, dims] : MATS) {
			if (name != mat_name_str) {
				continue;
			}
			auto const t = MatTemplate::parse(tplt_args);
			if (!t.has_value()) {
				return std::unexpected(t.error());
			}
			return t->ty(dims / 10, dims % 10);
		}
		if (name == "ptr") {
			auto const t = PtrTemplate::parse(tplt_args);
			if (!t.has_value()) {
				return std::unexpected(t.error());
			}
			return t->ty();
		}
		if (name == "atomic") {
			auto const t = AtomicTemplate::parse(tplt_args);
			if (!t.has_value()) {
				return std::unexpected(t.error());
			}
			return t->ty();
		}
		static constexpr std::array<std::string_view, 11> TEXTURES = {
		    "texture_1d",
		    "texture_2d",
		    "texture_2d_array",
		    "texture_3d",
		    "texture_cube",
		    "texture_cube_array",
		    "texture_multisampled_2d",
		    "texture_storage_1d",
		    "texture_storage_2d",
		    "texture_storage_2d_array",
		    "texture_storage_3d"};
		for (auto const texture : TEXTURES) {
			if (name == texture) {
				return std::unexpected(
				    error_todo("textures and samplers are not implemented"));
			}
		}
		return std::unexpected(error_unexpected_template(std::string{name}));
	}

	// builtin types without a template
	if (name == "bool") {
		return Type::boolean();
	}
	if (name == "__AbstractInt") {
		return Type::abstract_int();
	}
	if (name == "__AbstractFloat") {
		return Type::abstract_float();
	}
	if (name == "i32") {
		return Type::i32();
	}
	if (name == "u32") {
		return Type::u32();
	}
	if (name == "f32") {
		return Type::f32();
	}
	if (name == "f16") {
		return Type::half();
	}
	static constexpr std::array<std::string_view, 8> NON_TEMPLATED_TEXTURES = {
	    "texture_depth_multisampled_2d",
	    "texture_external",
	    "texture_depth_2d",
	    "texture_depth_2d_array",
	    "texture_depth_cube",
	    "texture_depth_cube_array",
	    "sampler",
	    "sampler_comparison"};
	for (auto const texture : NON_TEMPLATED_TEXTURES) {
		if (name == texture) {
			return std::unexpected(
			    error_todo("textures and samplers are not implemented"));
		}
	}
	// builtin types that require a template ("better error messages")
	static constexpr std::array<std::string_view, 24> MISSING_TPL = {
	    "array",
	    "binding_array",
	    "vec2",
	    "vec3",
	    "vec4",
	    "mat2x2",
	    "mat2x3",
	    "mat2x4",
	    "mat3x2",
	    "mat3x3",
	    "mat3x4",
	    "mat4x2",
	    "mat4x3",
	    "mat4x4",
	    "ptr",
	    "atomic",
	    "texture_1d",
	    "texture_2d",
	    "texture_2d_array",
	    "texture_3d",
	    "texture_cube",
	    "texture_cube_array",
	    "texture_multisampled_2d",
	    "texture_storage_1d"};
	for (auto const missing : MISSING_TPL) {
		if (name == missing) {
			return std::unexpected(error_missing_template(std::string{name}));
		}
	}
	return std::unexpected(error_unknown_type(std::string{name}));
}

#undef WESL_FLOAT_UNARY_FN

}  // namespace wesl
