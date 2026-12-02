// The WESL value layer: WGSL types, runtime instances, memory layout,
// automatic conversions, zero values and their `Display` spellings.
//
// Ported from wgsl-rs
// `crates/wgsl-types/src/{inst.rs, ty.rs, mem.rs, conv.rs, display.rs}` plus
// the zero-value constructors of `crates/wgsl-types/src/builtin/ctor.rs`
// (ZERO VALUES section) and the `half` crate (v2.7.1), which wgsl-types
// re-exports as `f16`.
//
// Layout of this header:
//   1. `f16`       - binary16 (IEEE 754 half precision) value type.
//   2. float formatting helpers matching Rust's `Display`/`Debug` for floats.
//   3. texture/sampler enumerants (not part of `syntax.hpp`).
//   4. `Type`      - a WGSL type, plus `StructType`/`StructMemberType`.
//   5. `MemView`, the instance structs, `Instance`, `RefInstance`'s `Cell`.
//   6. memory layout: `round_up`, `size_of`, `align_of`, `min_size_of`,
//      `to_buffer`, `from_buffer`.
//   7. conversions: `conversion_rank`, `convert*`, `convert_to`.
//   8. zero values: `zero_value`, `storable_zero_value`.
//   9. `operator<<` for every value-layer type (Display parity with Rust).
//
// Notes on the port:
// * Rust enums with payloads are modelled as `std::variant` subclasses when
//   the variants are all "small" (`Instance`, `LiteralInstance`), and as a
//   tag + payload class otherwise (`Type`, `TextureType`).
// * Rust's `Box<T>` becomes `std::shared_ptr<T const>`; equality still
//   compares pointee *values*, like Rust's `Box`/`Rc` `PartialEq`.
// * Rust's `Rc<RefCell<Instance>>` becomes `std::shared_ptr<Cell>` where
//   `Cell` holds an `Instance`. Copies of a `RefInstance` share the cell, so
//   writes are visible through every copy (reference semantics).
// * Fallible functions return `std::optional` (Rust `Option`) or
//   `std::expected<T, Error>` (Rust `Result<T, Error>`). Rust panics
//   (`unwrap_*`, invalid references) become `std::logic_error` throws or,
//   where a throw would be surprising (e.g. inside `operator<<`), a
//   placeholder in the output.
// * Value-layer errors reuse `wesl::Error` with `ErrorKind::Eval` and the
//   exact `Display` message of the corresponding wgsl-types `Error` variant.
//
// Deviations from the Rust original (all forced by C++ or by the surrounding
// port):
// * `StructInstance::struct_ty` holds what Rust calls the `ty` field; it is
//   renamed because `ty()` is the `Ty` trait method.
// * Scalar type factories: `Type::half()` builds `f16` (`f16` names the value
//   type), and `Type::boolean()` builds `bool`.
// * `f16::nan()`, `f16::infinity()`, `f16::neg_infinity()`, `f16::zero()` and
//   `f16::neg_zero()` are static functions rather than associated constants,
//   because `NAN` and `INFINITY` are macros from `<math.h>`.
// * `Type` is a kind tag plus payload fields instead of an enum with payloads;
//   the composite kinds are built with the `Type::array/vec/mat/...` factories.
// * `VecInstance`/`MatInstance` `to_buffer` return `nullopt` instead of
//   panicking when a component is not host-shareable.
// * `round_up` returns `size` for a zero alignment (empty struct types) where
//   Rust would divide by zero, and `zero_value` of an `array<T, 0>` returns an
//   error instead of panicking.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "wesl/display.hpp"  // operator<< for AddressSpace/AccessMode, to_string
#include "wesl/error.hpp"    // Error, ErrorKind
#include "wesl/syntax.hpp"   // AccessMode, AddressSpace

namespace wesl {

// -----------------------
// 1. binary16
// -----------------------

/// A binary16 (IEEE 754 half precision) floating point value.
///
/// Mirrors `half::f16` (v2.7.1) as used by wgsl-types. The conversion
/// routines are the `half` fallback implementations: round-to-nearest with
/// ties-to-even, NaN payloads preserved, overflow to ±infinity and
/// underflow to ±zero (or a subnormal).
class f16 {
 public:
	constexpr f16() = default;

	/// Construct from the raw bit pattern (no conversion).
	static constexpr auto from_bits(std::uint16_t bits) -> f16 {
		f16 value;
		value.bits_ = bits;
		return value;
	}

	/// The raw bit pattern.
	[[nodiscard]] constexpr auto to_bits() const -> std::uint16_t {
		return bits_;
	}

	/// Convert an `f32` to an `f16` (lossy, round-to-nearest-even).
	static auto from_f32(float value) -> f16;

	/// Convert to `f32` (exact).
	[[nodiscard]] auto to_f32() const -> float;

	/// Convert an `f64` to an `f16` via `f32` (like the `half` intrinsics).
	static auto from_f64(double value) -> f16;

	/// Convert to `f64` (exact).
	[[nodiscard]] auto to_f64() const -> double;

	/// `half`'s `FromPrimitive::from_i64`: `i64` -> `f32` -> `f16`.
	static auto from_i64(std::int64_t value) -> std::optional<f16>;

	/// The little-endian byte representation.
	[[nodiscard]] auto to_le_bytes() const -> std::array<std::uint8_t, 2>;

	/// Construct from a little-endian byte representation.
	static auto from_le_bytes(std::array<std::uint8_t, 2> const &raw) -> f16;

	[[nodiscard]] auto is_nan() const -> bool;
	[[nodiscard]] auto is_infinite() const -> bool;
	[[nodiscard]] auto is_finite() const -> bool;
	[[nodiscard]] auto is_normal() const -> bool;
	[[nodiscard]] auto is_subnormal() const -> bool;
	[[nodiscard]] auto is_sign_negative() const -> bool;
	[[nodiscard]] auto is_zero() const -> bool;

	/// IEEE 754 equality: `NaN != NaN`, and `+0.0 == -0.0` (like the
	/// `PartialEq` impl of `half::f16`).
	friend auto operator==(f16 a, f16 b) -> bool {
		if (a.is_nan() || b.is_nan()) {
			return false;
		}
		if (a.is_zero() && b.is_zero()) {
			return true;
		}
		return a.to_f32() == b.to_f32();
	}
	friend auto operator!=(f16 a, f16 b) -> bool { return !(a == b); }

	/// The primitive `f16::EPSILON` (difference between 1.0 and the next
	/// larger representable value).
	static f16 const EPSILON;
	/// The largest representable value (65504).
	static f16 const MAX;
	/// The smallest representable value (-65504).
	static f16 const MIN;
	/// The smallest positive normal value (6.1035156e-5).
	static f16 const MIN_POSITIVE;
	/// The smallest positive subnormal value (5.9604645e-8).
	static f16 const MIN_POSITIVE_SUBNORMAL;
	// `NAN` and `INFINITY` are macros from <math.h>, so the non-finite
	// constants are static functions instead of data members.
	static constexpr auto zero() -> f16 { return from_bits(0x0000U); }
	static constexpr auto neg_zero() -> f16 { return from_bits(0x8000U); }
	static constexpr auto nan() -> f16 { return from_bits(0x7E00U); }
	static constexpr auto infinity() -> f16 { return from_bits(0x7C00U); }
	static constexpr auto neg_infinity() -> f16 { return from_bits(0xFC00U); }

 private:
	std::uint16_t bits_ = 0;
};

inline constexpr f16 f16::EPSILON = f16::from_bits(0x1400U);
inline constexpr f16 f16::MAX = f16::from_bits(0x7BFFU);
inline constexpr f16 f16::MIN = f16::from_bits(0xFBFFU);
inline constexpr f16 f16::MIN_POSITIVE = f16::from_bits(0x0400U);
inline constexpr f16 f16::MIN_POSITIVE_SUBNORMAL = f16::from_bits(0x0001U);

/// `half`'s `f32_to_f16_fallback`.
inline auto f16::from_f32(float value) -> f16 {
	auto const x = std::bit_cast<std::uint32_t>(value);
	std::uint32_t const sign = x & 0x8000'0000U;
	std::uint32_t const exp = x & 0x7F80'0000U;
	std::uint32_t const man = x & 0x007F'FFFFU;

	// infinity or NaN
	if (exp == 0x7F80'0000U) {
		std::uint32_t const nan_bit = (man == 0U) ? 0U : 0x0200U;
		return from_bits(static_cast<std::uint16_t>((sign >> 16U) | 0x7C00U |
		                                            nan_bit | (man >> 13U)));
	}

	std::uint32_t const half_sign = sign >> 16U;
	std::int32_t const unbiased_exp = static_cast<std::int32_t>(exp >> 23U) - 127;
	std::int32_t const half_exp = unbiased_exp + 15;

	// exponent overflow
	if (half_exp >= 0x1F) {
		return from_bits(static_cast<std::uint16_t>(half_sign | 0x7C00U));
	}

	// subnormal or underflow
	if (half_exp <= 0) {
		if (14 - half_exp > 24) {
			// no rounding possible: full underflow to a signed zero
			return from_bits(static_cast<std::uint16_t>(half_sign));
		}
		std::uint32_t const man2 = man | 0x0080'0000U;
		std::uint32_t half_man = man2 >> static_cast<std::uint32_t>(14 - half_exp);
		std::uint32_t const round_bit =
		    1U << static_cast<std::uint32_t>(13 - half_exp);
		if ((man2 & round_bit) != 0U && (man2 & ((3U * round_bit) - 1U)) != 0U) {
			half_man += 1U;
		}
		return from_bits(static_cast<std::uint16_t>(half_sign | half_man));
	}

	std::uint32_t const half_exp_bits = static_cast<std::uint32_t>(half_exp)
	                                    << 10U;
	std::uint32_t const half_man = man >> 13U;
	std::uint32_t const round_bit = 0x0000'1000U;
	if ((man & round_bit) != 0U && (man & ((3U * round_bit) - 1U)) != 0U) {
		return from_bits(static_cast<std::uint16_t>(
		    (half_sign | half_exp_bits | half_man) + 1U));
	}
	return from_bits(
	    static_cast<std::uint16_t>(half_sign | half_exp_bits | half_man));
}

/// `half`'s `f16_to_f32_fallback`.
inline auto f16::to_f32() const -> float {
	std::uint32_t const sign = static_cast<std::uint32_t>(bits_ & 0x8000U) << 16U;
	std::uint32_t const exp = (static_cast<std::uint32_t>(bits_) >> 10U) & 0x1FU;
	std::uint32_t const man = static_cast<std::uint32_t>(bits_) & 0x03FFU;

	// signed zero
	if ((bits_ & 0x7FFFU) == 0U) {
		return std::bit_cast<float>(sign);
	}

	// infinity or NaN
	if (exp == 0x1FU) {
		std::uint32_t const man32 =
		    (man == 0U) ? 0U : (0x7FC0'0000U | (man << 13U));
		return std::bit_cast<float>(sign | 0x7F80'0000U | man32);
	}

	// subnormal: normalize the mantissa
	if (exp == 0U) {
		auto const shift = static_cast<std::uint32_t>(
		    std::countl_zero(static_cast<std::uint16_t>(man)));
		std::uint32_t const e = shift - 6U;
		std::uint32_t const exp32 = (127U - 15U - e) << 23U;
		std::uint32_t const man32 = (man << (14U + e)) & 0x007F'FFFFU;
		return std::bit_cast<float>(sign | exp32 | man32);
	}

	// normal
	std::uint32_t const exp32 = (exp + 127U - 15U) << 23U;
	return std::bit_cast<float>(sign | exp32 | (man << 13U));
}

inline auto f16::from_f64(double value) -> f16 {
	return from_f32(static_cast<float>(value));
}

inline auto f16::to_f64() const -> double {
	return static_cast<double>(to_f32());
}

inline auto f16::from_i64(std::int64_t value) -> std::optional<f16> {
	// `i64 as f32` is a saturating cast in Rust for `ToPrimitive` (it always
	// succeeds), so this never fails; overflow becomes ±infinity and is
	// rejected later by the conversion range checks.
	return from_f32(static_cast<float>(value));
}

inline auto f16::to_le_bytes() const -> std::array<std::uint8_t, 2> {
	return {
	    static_cast<std::uint8_t>(bits_ & 0x00FFU),
	    static_cast<std::uint8_t>(bits_ >> 8U),
	};
}

inline auto f16::from_le_bytes(std::array<std::uint8_t, 2> const &raw) -> f16 {
	return from_bits(static_cast<std::uint16_t>(
	    static_cast<std::uint16_t>(raw[0]) |
	    static_cast<std::uint16_t>(static_cast<std::uint16_t>(raw[1]) << 8U)));
}

inline auto f16::is_nan() const -> bool {
	return (bits_ & 0x7C00U) == 0x7C00U && (bits_ & 0x03FFU) != 0U;
}

inline auto f16::is_infinite() const -> bool {
	return (bits_ & 0x7FFFU) == 0x7C00U;
}

inline auto f16::is_finite() const -> bool {
	return (bits_ & 0x7C00U) != 0x7C00U;
}

inline auto f16::is_normal() const -> bool {
	auto const exp = static_cast<std::uint16_t>(bits_ & 0x7C00U);
	return exp != 0U && exp != 0x7C00U;
}

inline auto f16::is_subnormal() const -> bool {
	return (bits_ & 0x7C00U) == 0U && (bits_ & 0x03FFU) != 0U;
}

inline auto f16::is_sign_negative() const -> bool {
	return (bits_ & 0x8000U) != 0U;
}

inline auto f16::is_zero() const -> bool {
	return (bits_ & 0x7FFFU) == 0U;
}

// -----------------------
// 2. Rust-compatible float formatting
// -----------------------

namespace value_detail {

/// The decomposition of a float into sign, significant decimal digits and a
/// decimal exponent: `value == ±digits[0].digits[1..] * 10^exponent`.
struct DecimalDigits {
	bool negative = false;
	std::string digits;  // no '.', no leading/trailing zeros
	int exponent = 0;
};

/// Parse back a shortest representation (`digits * 10^exponent`) and check
/// that it reproduces `value` exactly.
template <typename Float>
[[nodiscard]] auto digit_string_round_trips(std::string const &digits,
                                            int exponent,
                                            Float value) -> bool {
	std::string text;
	text += digits.front();
	if (digits.size() > 1) {
		text += '.';
		text += digits.substr(1);
	}
	text += 'e';
	text += std::to_string(exponent);
	Float parsed = 0;
	auto const res =
	    std::from_chars(text.data(), text.data() + text.size(), parsed);
	return res.ec == std::errc{} && res.ptr == text.data() + text.size() &&
	       parsed == value;
}

/// The number of fractional bits of `value` in lowest terms, i.e. `S` such
/// that `|value| == odd / 2^S`. Zero for integral values.
template <typename Float>
[[nodiscard]] auto fractional_bits(Float value) -> long {
	using UInt =
	    std::conditional_t<sizeof(Float) == 8, std::uint64_t, std::uint32_t>;
	constexpr long mantissa_bits = std::numeric_limits<Float>::digits - 1;
	constexpr long bias = std::numeric_limits<Float>::max_exponent - 1;
	constexpr std::size_t total_bits = sizeof(Float) * 8;
	constexpr std::uint64_t mantissa_mask =
	    (std::uint64_t{1} << static_cast<unsigned>(mantissa_bits)) - 1U;
	UInt const bits = std::bit_cast<UInt>(value);
	std::uint64_t mantissa = static_cast<std::uint64_t>(bits) & mantissa_mask;
	auto const exp_field = static_cast<long>(
	    (static_cast<std::uint64_t>(bits) >>
			 static_cast<unsigned>(mantissa_bits)) &
	    ((std::uint64_t{1} << static_cast<unsigned>(
	          total_bits - static_cast<std::size_t>(mantissa_bits) - 1U)) -
			 1U));
	if (mantissa == 0) {
		return 0;
	}
	long exponent = 0;
	if (exp_field == 0) {
		// subnormal
		exponent = 1 - bias - mantissa_bits;
	} else {
		mantissa |= std::uint64_t{1} << static_cast<unsigned>(mantissa_bits);
		exponent = exp_field - bias - mantissa_bits;
	}
	exponent += static_cast<long>(std::countr_zero(mantissa));
	return exponent < 0 ? -exponent : 0;
}

/// Rust's grisu formatter rounds exact decimal ties *away from zero*, while
/// `std::to_chars` (Ryu) rounds them to even, so the two disagree on values
/// whose exact decimal expansion has an odd number of significant digits and
/// ends in a `5` followed by zeros (e.g. `2200000000000000.25`, printed as
/// `2200000000000000.3` by Rust and `2200000000000000.2` by Ryu).
///
/// A tie requires the exact decimal expansion of the value to be one digit
/// longer than its shortest representation, i.e. at most 18 significant digits
/// for an `f64` and 10 for an `f32`. Scaling by `10^places` therefore stays
/// exact for `places <= 19` in a 64-bit-mantissa `long double`, which covers
/// every case that can occur in practice; values that would need more places
/// keep the Ryu digits. The nudged digits are verified to round-trip before
/// they are used.
template <typename Float>
void round_ties_away_from_zero(DecimalDigits &d, Float value) {
	auto const ndigits = static_cast<long>(d.digits.size());
	long const places = ndigits - 1 - static_cast<long>(d.exponent);
	if (places < 0 || places > 19) {
		return;
	}
	// an exact tie requires the value to have exactly `places + 1` fractional
	// bits, which also guarantees that the scaling below is exact
	if (places != fractional_bits(value) - 1) {
		return;
	}
	long double scale = 1.0L;
	for (long i = 0; i < places; ++i) {
		scale *= 10.0L;
	}
	long double const magnitude = std::fabs(static_cast<long double>(value));
	long double const scaled = magnitude * scale;
	if (scaled - std::floor(scaled) != 0.5L) {
		return;
	}
	// The printed digits as an integer, scaled by `10^places`.
	long double candidate = 0.0L;
	for (char const digit : d.digits) {
		candidate = (candidate * 10.0L) + static_cast<long double>(digit - '0');
	}
	// When the candidate is above the exact value, it is the upper neighbour
	// of the tie and Rust prints the same digits.
	if (!(scaled > candidate)) {
		return;
	}
	std::string incremented = d.digits;
	int exponent = d.exponent;
	bool carry = true;
	for (auto it = incremented.rbegin(); it != incremented.rend() && carry;
	     ++it) {
		if (*it == '9') {
			*it = '0';
		} else {
			*it = static_cast<char>(*it + 1);
			carry = false;
		}
	}
	if (carry) {
		// all nines: `999..9` becomes `1e(exponent + 1)`
		incremented = "1";
		++exponent;
	}
	// the digit string holds the magnitude, so compare magnitudes
	if (!digit_string_round_trips(incremented, exponent, std::fabs(value))) {
		return;
	}
	d.digits = std::move(incremented);
	d.exponent = exponent;
}

/// Decompose the shortest round-tripping decimal representation of `value`.
/// `value` must be finite and non-zero.
template <typename Float>
[[nodiscard]] auto decompose_shortest(Float value) -> DecimalDigits {
	std::array<char, 64> buf{};
	auto *const end = buf.data() + buf.size();
	auto const res =
	    std::to_chars(buf.data(), end, value, std::chars_format::scientific);
	DecimalDigits out;
	auto const *const last = res.ptr;
	auto const *pos = buf.data();
	if (pos != last && *pos == '-') {
		out.negative = true;
		++pos;
	}
	// digits before the exponent marker
	int exponent = 0;
	bool seen_exp = false;
	for (; pos != last; ++pos) {
		char const c = *pos;
		if (c == 'e' || c == 'E') {
			seen_exp = true;
			++pos;
			break;
		}
		if (c == '.') {
			continue;
		}
		out.digits.push_back(c);
	}
	if (seen_exp && pos != last) {
		bool exp_negative = false;
		if (*pos == '+') {
			++pos;
		} else if (*pos == '-') {
			exp_negative = true;
			++pos;
		}
		for (; pos != last; ++pos) {
			exponent = (exponent * 10) + (*pos - '0');
		}
		if (exp_negative) {
			exponent = -exponent;
		}
	}
	// strip trailing zeros (std::to_chars already does this, be defensive)
	while (out.digits.size() > 1 && out.digits.back() == '0') {
		out.digits.pop_back();
	}
	out.exponent = exponent;
	round_ties_away_from_zero(out, value);
	return out;
}

/// Rust's `Display` for floats: shortest round-trip digits, always in
/// positional (non-exponential) notation, without a forced fractional part.
[[nodiscard]] inline auto format_positional(DecimalDigits const &d)
    -> std::string {
	std::string out;
	if (d.negative) {
		out.push_back('-');
	}
	auto const n = static_cast<std::ptrdiff_t>(d.digits.size());
	std::ptrdiff_t const point = static_cast<std::ptrdiff_t>(d.exponent) + 1;
	if (point <= 0) {
		out += "0.";
		out.append(static_cast<std::size_t>(-point), '0');
		out += d.digits;
	} else if (point >= n) {
		out += d.digits;
		out.append(static_cast<std::size_t>(point - n), '0');
	} else {
		auto const p = static_cast<std::size_t>(point);
		out += d.digits.substr(0, p);
		out.push_back('.');
		out += d.digits.substr(p);
	}
	return out;
}

/// Rust's `Debug` for floats: positional notation when the decimal exponent
/// is in `[-4, 16)`, exponential notation otherwise, and always with a
/// fractional part.
[[nodiscard]] inline auto format_debug(DecimalDigits const &d) -> std::string {
	if (d.exponent >= -4 && d.exponent < 16) {
		std::string out = format_positional(d);
		if (!out.contains('.')) {
			out += ".0";
		}
		return out;
	}
	std::string out;
	if (d.negative) {
		out.push_back('-');
	}
	out += d.digits.substr(0, 1);
	if (d.digits.size() > 1) {
		out.push_back('.');
		out += d.digits.substr(1);
	}
	out.push_back('e');
	out += std::to_string(d.exponent);
	return out;
}

template <typename Float>
[[nodiscard]] auto display_float(Float value) -> std::string {
	if (std::isnan(value)) {
		return "NaN";
	}
	if (std::isinf(value)) {
		return value < static_cast<Float>(0) ? "-inf" : "inf";
	}
	if (value == static_cast<Float>(0)) {
		return std::signbit(value) ? "-0" : "0";
	}
	DecimalDigits d = decompose_shortest(value);
	d.negative = d.negative || std::signbit(value);
	return format_positional(d);
}

template <typename Float>
[[nodiscard]] auto debug_float(Float value) -> std::string {
	if (std::isnan(value)) {
		return "NaN";
	}
	if (std::isinf(value)) {
		return value < static_cast<Float>(0) ? "-inf" : "inf";
	}
	if (value == static_cast<Float>(0)) {
		return std::signbit(value) ? "-0.0" : "0.0";
	}
	DecimalDigits d = decompose_shortest(value);
	d.negative = d.negative || std::signbit(value);
	return format_debug(d);
}

}  // namespace value_detail

/// `Display` of a `float` (Rust's `impl Display for f32`).
[[nodiscard]] inline auto rust_float_display(float value) -> std::string {
	return value_detail::display_float(value);
}

/// `Display` of a `double` (Rust's `impl Display for f64`).
[[nodiscard]] inline auto rust_float_display(double value) -> std::string {
	return value_detail::display_float(value);
}

/// `Debug` of a `float` (Rust's `impl Debug for f32`).
[[nodiscard]] inline auto rust_float_debug(float value) -> std::string {
	return value_detail::debug_float(value);
}

/// `Debug` of a `double` (Rust's `impl Debug for f64`).
[[nodiscard]] inline auto rust_float_debug(double value) -> std::string {
	return value_detail::debug_float(value);
}

/// Shader compilation stage (wgsl-types `ShaderStage`).
///
/// Shared by the constant-evaluation layer (`eval_context.hpp`) and the
/// builtin-function layer (`builtins.hpp`): defining it in either of those
/// would keep the two headers from being included together.
enum class ShaderStage : std::uint8_t {
	Const,     ///< shader module creation
	Override,  ///< pipeline creation
	Exec,      ///< shader execution
};

// -----------------------
// 3. texture and sampler enumerants
// -----------------------

/// Sampled types of textures (`SampledType` in wgsl-types' syntax.rs).
enum class SampledType : std::uint8_t { I32, U32, F32 };

/// Texel formats of storage textures (`TexelFormat` in wgsl-types' syntax.rs).
enum class TexelFormat : std::uint8_t {
	Rgba8Unorm,
	Rgba8Snorm,
	Rgba8Uint,
	Rgba8Sint,
	Rgba16Uint,
	Rgba16Sint,
	Rgba16Float,
	R32Uint,
	R32Sint,
	R32Float,
	Rg32Uint,
	Rg32Sint,
	Rg32Float,
	Rgba32Uint,
	Rgba32Sint,
	Rgba32Float,
	Bgra8Unorm,
};

/// The sampled type of a texel format (`TexelFormat::channel_type`).
[[nodiscard]] constexpr auto channel_type(TexelFormat format) -> SampledType {
	switch (format) {
		case TexelFormat::Rgba8Unorm:
		case TexelFormat::Rgba8Snorm:
		case TexelFormat::Rgba16Float:
		case TexelFormat::R32Float:
		case TexelFormat::Rg32Float:
		case TexelFormat::Rgba32Float:
		case TexelFormat::Bgra8Unorm:
			return SampledType::F32;
		case TexelFormat::Rgba8Uint:
		case TexelFormat::Rgba16Uint:
		case TexelFormat::R32Uint:
		case TexelFormat::Rg32Uint:
		case TexelFormat::Rgba32Uint:
			return SampledType::U32;
		case TexelFormat::Rgba8Sint:
		case TexelFormat::Rgba16Sint:
		case TexelFormat::R32Sint:
		case TexelFormat::Rg32Sint:
		case TexelFormat::Rgba32Sint:
			return SampledType::I32;
	}
	return SampledType::F32;
}

/// Sampler types (`SamplerType` in wgsl-types' ty.rs).
enum class SamplerType : std::uint8_t { Sampler, SamplerComparison };

/// Texture dimensions (`TextureDimensions` in wgsl-types' ty.rs).
enum class TextureDimensions : std::uint8_t { D1, D2, D3 };

/// The texture families of `TextureType` (wgsl-types' ty.rs variants; the
/// `naga-ext` ones are omitted).
enum class TextureKind : std::uint8_t {
	// sampled
	Sampled1D,
	Sampled2D,
	Sampled2DArray,
	Sampled3D,
	SampledCube,
	SampledCubeArray,
	// multisampled
	Multisampled2D,
	DepthMultisampled2D,
	// external
	External,
	// storage
	Storage1D,
	Storage2D,
	Storage2DArray,
	Storage3D,
	// depth
	Depth2D,
	Depth2DArray,
	DepthCube,
	DepthCubeArray,
};

/// A texture type (`TextureType` in wgsl-types' ty.rs).
///
/// The `sampled`, `format` and `access` fields are only meaningful for the
/// texture kinds that carry them (`sampled` for the sampled and multisampled
/// kinds, `format`/`access` for the storage kinds).
struct TextureType {
	TextureKind kind = TextureKind::Sampled2D;
	SampledType sampled = SampledType::F32;
	TexelFormat format = TexelFormat::Rgba8Unorm;
	AccessMode access = AccessMode::Read;

	static auto sampled_1d(SampledType s) -> TextureType;
	static auto sampled_2d(SampledType s) -> TextureType;
	static auto sampled_2d_array(SampledType s) -> TextureType;
	static auto sampled_3d(SampledType s) -> TextureType;
	static auto sampled_cube(SampledType s) -> TextureType;
	static auto sampled_cube_array(SampledType s) -> TextureType;
	static auto multisampled_2d(SampledType s) -> TextureType;
	static auto depth_multisampled_2d() -> TextureType;
	static auto external() -> TextureType;
	static auto storage_1d(TexelFormat f, AccessMode a) -> TextureType;
	static auto storage_2d(TexelFormat f, AccessMode a) -> TextureType;
	static auto storage_2d_array(TexelFormat f, AccessMode a) -> TextureType;
	static auto storage_3d(TexelFormat f, AccessMode a) -> TextureType;
	static auto depth_2d() -> TextureType;
	static auto depth_2d_array() -> TextureType;
	static auto depth_cube() -> TextureType;
	static auto depth_cube_array() -> TextureType;

	[[nodiscard]] auto dimensions() const -> TextureDimensions;
	/// The sampled type of the texture, if it is a sampled texture.
	[[nodiscard]] auto sampled_ty() const -> std::optional<SampledType>;
	[[nodiscard]] auto channel() const -> SampledType;
	/// NOTE: `texture_depth_multisampled_2d` is *not* a depth texture.
	[[nodiscard]] auto is_depth() const -> bool;
	[[nodiscard]] auto is_storage() const -> bool;
	[[nodiscard]] auto is_sampled() const -> bool;
	[[nodiscard]] auto is_arrayed() const -> bool;
	[[nodiscard]] auto is_multisampled() const -> bool;
	[[nodiscard]] auto is_cube() const -> bool;

	friend auto operator==(TextureType const &, TextureType const &)
	    -> bool = default;
};

inline auto TextureType::sampled_1d(SampledType s) -> TextureType {
	return TextureType{.kind = TextureKind::Sampled1D, .sampled = s};
}
inline auto TextureType::sampled_2d(SampledType s) -> TextureType {
	return TextureType{.kind = TextureKind::Sampled2D, .sampled = s};
}
inline auto TextureType::sampled_2d_array(SampledType s) -> TextureType {
	return TextureType{.kind = TextureKind::Sampled2DArray, .sampled = s};
}
inline auto TextureType::sampled_3d(SampledType s) -> TextureType {
	return TextureType{.kind = TextureKind::Sampled3D, .sampled = s};
}
inline auto TextureType::sampled_cube(SampledType s) -> TextureType {
	return TextureType{.kind = TextureKind::SampledCube, .sampled = s};
}
inline auto TextureType::sampled_cube_array(SampledType s) -> TextureType {
	return TextureType{.kind = TextureKind::SampledCubeArray, .sampled = s};
}
inline auto TextureType::multisampled_2d(SampledType s) -> TextureType {
	return TextureType{.kind = TextureKind::Multisampled2D, .sampled = s};
}
inline auto TextureType::depth_multisampled_2d() -> TextureType {
	return TextureType{.kind = TextureKind::DepthMultisampled2D};
}
inline auto TextureType::external() -> TextureType {
	return TextureType{.kind = TextureKind::External};
}
inline auto TextureType::storage_1d(TexelFormat f, AccessMode a)
    -> TextureType {
	return TextureType{.kind = TextureKind::Storage1D, .format = f, .access = a};
}
inline auto TextureType::storage_2d(TexelFormat f, AccessMode a)
    -> TextureType {
	return TextureType{.kind = TextureKind::Storage2D, .format = f, .access = a};
}
inline auto TextureType::storage_2d_array(TexelFormat f, AccessMode a)
    -> TextureType {
	return TextureType{
	    .kind = TextureKind::Storage2DArray,
	    .format = f,
	    .access = a,
	};
}
inline auto TextureType::storage_3d(TexelFormat f, AccessMode a)
    -> TextureType {
	return TextureType{.kind = TextureKind::Storage3D, .format = f, .access = a};
}
inline auto TextureType::depth_2d() -> TextureType {
	return TextureType{.kind = TextureKind::Depth2D};
}
inline auto TextureType::depth_2d_array() -> TextureType {
	return TextureType{.kind = TextureKind::Depth2DArray};
}
inline auto TextureType::depth_cube() -> TextureType {
	return TextureType{.kind = TextureKind::DepthCube};
}
inline auto TextureType::depth_cube_array() -> TextureType {
	return TextureType{.kind = TextureKind::DepthCubeArray};
}

inline auto TextureType::dimensions() const -> TextureDimensions {
	switch (kind) {
		case TextureKind::Sampled1D:
		case TextureKind::Storage1D:
			return TextureDimensions::D1;
		case TextureKind::Sampled3D:
		case TextureKind::Storage3D:
			return TextureDimensions::D3;
		default:
			return TextureDimensions::D2;
	}
}

inline auto TextureType::sampled_ty() const -> std::optional<SampledType> {
	switch (kind) {
		case TextureKind::Sampled1D:
		case TextureKind::Sampled2D:
		case TextureKind::Sampled2DArray:
		case TextureKind::Sampled3D:
		case TextureKind::SampledCube:
		case TextureKind::SampledCubeArray:
		case TextureKind::Multisampled2D:
			return sampled;
		default:
			return std::nullopt;
	}
}

inline auto TextureType::channel() const -> SampledType {
	switch (kind) {
		case TextureKind::Storage1D:
		case TextureKind::Storage2D:
		case TextureKind::Storage2DArray:
		case TextureKind::Storage3D:
			return channel_type(format);
		default:
			return SampledType::F32;
	}
}

inline auto TextureType::is_depth() const -> bool {
	switch (kind) {
		case TextureKind::Depth2D:
		case TextureKind::Depth2DArray:
		case TextureKind::DepthCube:
		case TextureKind::DepthCubeArray:
			return true;
		default:
			return false;
	}
}

inline auto TextureType::is_storage() const -> bool {
	switch (kind) {
		case TextureKind::Storage1D:
		case TextureKind::Storage2D:
		case TextureKind::Storage2DArray:
		case TextureKind::Storage3D:
			return true;
		default:
			return false;
	}
}

inline auto TextureType::is_sampled() const -> bool {
	switch (kind) {
		case TextureKind::Sampled1D:
		case TextureKind::Sampled2D:
		case TextureKind::Sampled2DArray:
		case TextureKind::Sampled3D:
		case TextureKind::SampledCube:
		case TextureKind::SampledCubeArray:
			return true;
		default:
			return false;
	}
}

inline auto TextureType::is_arrayed() const -> bool {
	switch (kind) {
		case TextureKind::Sampled2DArray:
		case TextureKind::SampledCubeArray:
		case TextureKind::Storage2DArray:
		case TextureKind::Depth2DArray:
		case TextureKind::DepthCubeArray:
			return true;
		default:
			return false;
	}
}

inline auto TextureType::is_multisampled() const -> bool {
	switch (kind) {
		case TextureKind::Multisampled2D:
		case TextureKind::DepthMultisampled2D:
			return true;
		default:
			return false;
	}
}

inline auto TextureType::is_cube() const -> bool {
	switch (kind) {
		case TextureKind::SampledCube:
		case TextureKind::SampledCubeArray:
		case TextureKind::DepthCube:
		case TextureKind::DepthCubeArray:
			return true;
		default:
			return false;
	}
}

// -----------------------
// 4. types
// -----------------------

/// Round `size` up to the next multiple of `align` (mem.rs `round_up`).
///
/// Rust panics when `align == 0` (which can only happen for a struct type
/// without members); here a zero alignment means "no padding".
[[nodiscard]] constexpr auto round_up(std::uint32_t align, std::uint32_t size)
    -> std::uint32_t {
	if (align == 0U) {
		return size;
	}
	return (size + align - 1U) / align * align;
}

/// The kind tag of a [`Type`]: the variants of wgsl-types' `Type` enum.
enum class TypeKind : std::uint8_t {
	Bool,
	AbstractInt,
	AbstractFloat,
	I32,
	U32,
	F32,
	F16,
	Struct,
	Array,
	Vec,
	Mat,
	Atomic,
	Ptr,
	Ref,
	Texture,
	Sampler,
	Unknown,
};

class Type;
struct StructType;
struct StructMemberType;

/// A WGSL type (`Type` in wgsl-types' ty.rs).
///
/// Rust models `Type` as an enum with payloads; the C++ port keeps a kind tag
/// plus one payload field per kind. Payload accessors are named after their
/// kind (`vec_n()` for `Vec`, ...) and throw `std::logic_error` when the kind
/// does not match, mirroring the Rust `unwrap_*` panics.
class Type {
 public:
	/// `unknown`. (`Type::Unknown` is used by type-checking tools for types
	/// that are not regular WGSL types.)
	constexpr Type() = default;

	/// A scalar or `unknown` type. `kind` must be one of the scalar kinds
	/// (`Bool` .. `F16`) or `Unknown`; build composite types with the factory
	/// functions below.
	constexpr explicit Type(TypeKind kind) : kind_(kind) { }

	// -- scalar factories --

	static auto boolean() -> Type;
	static auto abstract_int() -> Type;
	static auto abstract_float() -> Type;
	static auto i32() -> Type;
	static auto u32() -> Type;
	static auto f32() -> Type;
	/// `f16` (spelled `half()`, since `f16` names the value type).
	static auto half() -> Type;
	static auto unknown() -> Type;

	// -- composite factories --

	static auto structure(StructType ty) -> Type;
	static auto structure(std::shared_ptr<StructType const> ty) -> Type;
	static auto array(Type element, std::optional<std::size_t> n) -> Type;
	static auto array(Type element, std::size_t n) -> Type;
	static auto runtime_array(Type element) -> Type;
	static auto vec(std::size_t n, Type element) -> Type;
	static auto mat(std::size_t cols, std::size_t rows, Type element) -> Type;
	static auto atomic(Type element) -> Type;
	static auto ptr(AddressSpace space, Type pointee, AccessMode access) -> Type;
	static auto ref(AddressSpace space, Type referent, AccessMode access) -> Type;
	static auto texture(TextureType ty) -> Type;
	static auto sampler(SamplerType ty) -> Type;

	// -- inspection --

	[[nodiscard]] constexpr auto kind() const -> TypeKind { return kind_; }
	[[nodiscard]] constexpr auto is_scalar() const -> bool;
	[[nodiscard]] constexpr auto is_numeric() const -> bool;
	[[nodiscard]] constexpr auto is_integer() const -> bool;
	/// Is a signed numeric type.
	[[nodiscard]] constexpr auto is_signed() const -> bool;
	[[nodiscard]] constexpr auto is_float() const -> bool;
	/// Is an abstract type (recursively, like ty.rs `is_abstract`).
	[[nodiscard]] auto is_abstract() const -> bool;
	[[nodiscard]] auto is_concrete() const -> bool;
	[[nodiscard]] auto is_storable() const -> bool;
	[[nodiscard]] constexpr auto is_bool() const -> bool;
	[[nodiscard]] constexpr auto is_abstract_int() const -> bool;
	[[nodiscard]] constexpr auto is_i32() const -> bool;
	[[nodiscard]] constexpr auto is_u32() const -> bool;
	[[nodiscard]] constexpr auto is_f32() const -> bool;
	[[nodiscard]] constexpr auto is_f16() const -> bool;
	[[nodiscard]] constexpr auto is_array() const -> bool;
	[[nodiscard]] constexpr auto is_vec() const -> bool;
	[[nodiscard]] constexpr auto is_mat() const -> bool;
	[[nodiscard]] constexpr auto is_atomic() const -> bool;
	[[nodiscard]] constexpr auto is_ptr() const -> bool;
	[[nodiscard]] constexpr auto is_ref() const -> bool;
	[[nodiscard]] constexpr auto is_struct() const -> bool;
	[[nodiscard]] constexpr auto is_texture() const -> bool;
	[[nodiscard]] constexpr auto is_sampler() const -> bool;
	[[nodiscard]] constexpr auto is_unknown() const -> bool;
	/// Whether the type carries an inner (element/pointee) type.
	[[nodiscard]] constexpr auto has_element() const -> bool;

	// -- payload accessors --

	/// The `struct` definition (only for `Struct`).
	[[nodiscard]] auto struct_type() const -> StructType const &;
	/// The shared `struct` definition (only for `Struct`).
	[[nodiscard]] auto struct_shared() const -> std::shared_ptr<StructType const>;
	/// The element/pointee type (for `Array`, `Vec`, `Mat`, `Atomic`, `Ptr`
	/// and `Ref`).
	[[nodiscard]] auto element() const -> Type const &;
	/// The array length; `nullopt` for runtime-sized arrays (only `Array`).
	[[nodiscard]] auto array_size() const -> std::optional<std::size_t>;
	/// The component count (only for `Vec`).
	[[nodiscard]] auto vec_n() const -> std::size_t;
	/// The column count (only for `Mat`).
	[[nodiscard]] auto mat_cols() const -> std::size_t;
	/// The row count (only for `Mat`).
	[[nodiscard]] auto mat_rows() const -> std::size_t;
	/// The address space (only for `Ptr` and `Ref`).
	[[nodiscard]] auto space() const -> AddressSpace;
	/// The access mode (only for `Ptr` and `Ref`).
	[[nodiscard]] auto access() const -> AccessMode;
	/// The texture type (only for `Texture`).
	[[nodiscard]] auto texture_type() const -> TextureType const &;
	/// The sampler type (only for `Sampler`).
	[[nodiscard]] auto sampler_type() const -> SamplerType;

	// -- Ty trait --

	/// The type of this type (the identity).
	[[nodiscard]] auto ty() const -> Type;
	/// The inner type of this type (not recursive), e.g. the inner type of
	/// `array<vec3<u32>>` is `vec3<u32>`.
	[[nodiscard]] auto inner_ty() const -> Type;

	// -- conversions --

	[[nodiscard]] auto is_convertible_to(Type const &ty) const -> bool;
	[[nodiscard]] auto convert_to(Type const &ty) const -> std::optional<Type>;
	[[nodiscard]] auto convert_inner_to(Type const &ty) const
	    -> std::optional<Type>;
	/// Convert every abstract type to its concrete counterpart.
	[[nodiscard]] auto concretize() const -> Type;
	/// Apply the load rule: `ref<AS, T, AM>` becomes `T`.
	[[nodiscard]] auto loaded() const -> Type;

	// -- memory layout (mem.rs) --

	/// The size of the type in bytes, or `nullopt` if the type is not
	/// host-shareable or contains a runtime-sized array.
	[[nodiscard]] auto size_of() const -> std::optional<std::uint32_t>;
	/// Like [`size_of`], but runtime-sized arrays report the size of an array
	/// with one element.
	[[nodiscard]] auto min_size_of() const -> std::optional<std::uint32_t>;
	/// The alignment of the type in bytes (`nullopt` if not host-shareable).
	[[nodiscard]] auto align_of() const -> std::optional<std::uint32_t>;

	// -- Rust `unwrap_*` equivalents (throw `std::logic_error`) --

	[[nodiscard]] auto unwrap_atomic() const -> Type;
	[[nodiscard]] auto unwrap_struct() const -> std::shared_ptr<StructType const>;
	[[nodiscard]] auto unwrap_vec() const -> std::pair<std::size_t, Type>;

	friend auto operator==(Type const &a, Type const &b) -> bool;

 private:
	static auto with_element(TypeKind kind, Type element) -> Type;

	TypeKind kind_ = TypeKind::Unknown;
	std::shared_ptr<StructType const> struct_;     // Struct
	std::shared_ptr<Type const> element_;          // Array/Vec/Mat/Atomic/Ptr/Ref
	std::optional<std::size_t> array_size_;        // Array
	std::uint8_t vec_n_ = 0;                       // Vec
	std::uint8_t mat_cols_ = 0;                    // Mat
	std::uint8_t mat_rows_ = 0;                    // Mat
	AddressSpace space_ = AddressSpace::Function;  // Ptr/Ref
	AccessMode access_ = AccessMode::ReadWrite;    // Ptr/Ref
	TextureType texture_{};                        // Texture
	SamplerType sampler_ = SamplerType::Sampler;   // Sampler
};

/// A member of a `struct` type (`StructMemberType` in wgsl-types' ty.rs).
struct StructMemberType {
	std::string name;
	Type ty;
	/// `@size` override, if any.
	std::optional<std::uint32_t> size;
	/// `@align` override, if any.
	std::optional<std::uint32_t> align;

	StructMemberType() = default;
	StructMemberType(std::string name_,
	                 Type ty_,
	                 std::optional<std::uint32_t> size_ = std::nullopt,
	                 std::optional<std::uint32_t> align_ = std::nullopt)
	    : name(std::move(name_)),
	      ty(std::move(ty_)),
	      size(size_),
	      align(align_) { }

	friend auto operator==(StructMemberType const &, StructMemberType const &)
	    -> bool = default;
};

/// A `struct` type (`StructType` in wgsl-types' ty.rs).
struct StructType {
	std::string name;
	std::vector<StructMemberType> members;

	friend auto operator==(StructType const &, StructType const &)
	    -> bool = default;
};

// -- Type: factories --

inline auto Type::boolean() -> Type {
	return Type{TypeKind::Bool};
}
inline auto Type::abstract_int() -> Type {
	return Type{TypeKind::AbstractInt};
}
inline auto Type::abstract_float() -> Type {
	return Type{TypeKind::AbstractFloat};
}
inline auto Type::i32() -> Type {
	return Type{TypeKind::I32};
}
inline auto Type::u32() -> Type {
	return Type{TypeKind::U32};
}
inline auto Type::f32() -> Type {
	return Type{TypeKind::F32};
}
inline auto Type::half() -> Type {
	return Type{TypeKind::F16};
}
inline auto Type::unknown() -> Type {
	return Type{TypeKind::Unknown};
}

inline auto Type::with_element(TypeKind kind, Type element) -> Type {
	Type out{kind};
	out.element_ = std::make_shared<Type const>(std::move(element));
	return out;
}

inline auto Type::structure(std::shared_ptr<StructType const> ty) -> Type {
	Type out{TypeKind::Struct};
	out.struct_ = std::move(ty);
	return out;
}

inline auto Type::structure(StructType ty) -> Type {
	return structure(std::make_shared<StructType const>(std::move(ty)));
}

inline auto Type::array(Type element, std::optional<std::size_t> n) -> Type {
	Type out = with_element(TypeKind::Array, std::move(element));
	out.array_size_ = n;
	return out;
}

inline auto Type::array(Type element, std::size_t n) -> Type {
	return array(std::move(element), std::optional<std::size_t>{n});
}

inline auto Type::runtime_array(Type element) -> Type {
	return array(std::move(element), std::nullopt);
}

inline auto Type::vec(std::size_t n, Type element) -> Type {
	Type out = with_element(TypeKind::Vec, std::move(element));
	out.vec_n_ = static_cast<std::uint8_t>(n);
	return out;
}

inline auto Type::mat(std::size_t cols, std::size_t rows, Type element)
    -> Type {
	Type out = with_element(TypeKind::Mat, std::move(element));
	out.mat_cols_ = static_cast<std::uint8_t>(cols);
	out.mat_rows_ = static_cast<std::uint8_t>(rows);
	return out;
}

inline auto Type::atomic(Type element) -> Type {
	return with_element(TypeKind::Atomic, std::move(element));
}

inline auto Type::ptr(AddressSpace space, Type pointee, AccessMode access)
    -> Type {
	Type out = with_element(TypeKind::Ptr, std::move(pointee));
	out.space_ = space;
	out.access_ = access;
	return out;
}

inline auto Type::ref(AddressSpace space, Type referent, AccessMode access)
    -> Type {
	Type out = with_element(TypeKind::Ref, std::move(referent));
	out.space_ = space;
	out.access_ = access;
	return out;
}

inline auto Type::texture(TextureType ty) -> Type {
	Type out{TypeKind::Texture};
	out.texture_ = ty;
	return out;
}

inline auto Type::sampler(SamplerType ty) -> Type {
	Type out{TypeKind::Sampler};
	out.sampler_ = ty;
	return out;
}

// -- Type: inspection --

constexpr auto Type::is_scalar() const -> bool {
	switch (kind_) {
		case TypeKind::Bool:
		case TypeKind::AbstractInt:
		case TypeKind::AbstractFloat:
		case TypeKind::I32:
		case TypeKind::U32:
		case TypeKind::F32:
		case TypeKind::F16:
			return true;
		default:
			return false;
	}
}

constexpr auto Type::is_numeric() const -> bool {
	return is_scalar() && !is_bool();
}

constexpr auto Type::is_integer() const -> bool {
	switch (kind_) {
		case TypeKind::AbstractInt:
		case TypeKind::I32:
		case TypeKind::U32:
			return true;
		default:
			return false;
	}
}

constexpr auto Type::is_signed() const -> bool {
	switch (kind_) {
		case TypeKind::AbstractInt:
		case TypeKind::AbstractFloat:
		case TypeKind::I32:
		case TypeKind::F32:
		case TypeKind::F16:
			return true;
		default:
			return false;
	}
}

constexpr auto Type::is_float() const -> bool {
	switch (kind_) {
		case TypeKind::AbstractFloat:
		case TypeKind::F32:
		case TypeKind::F16:
			return true;
		default:
			return false;
	}
}

constexpr auto Type::is_bool() const -> bool {
	return kind_ == TypeKind::Bool;
}
constexpr auto Type::is_abstract_int() const -> bool {
	return kind_ == TypeKind::AbstractInt;
}
constexpr auto Type::is_i32() const -> bool {
	return kind_ == TypeKind::I32;
}
constexpr auto Type::is_u32() const -> bool {
	return kind_ == TypeKind::U32;
}
constexpr auto Type::is_f32() const -> bool {
	return kind_ == TypeKind::F32;
}
constexpr auto Type::is_f16() const -> bool {
	return kind_ == TypeKind::F16;
}
constexpr auto Type::is_array() const -> bool {
	return kind_ == TypeKind::Array;
}
constexpr auto Type::is_vec() const -> bool {
	return kind_ == TypeKind::Vec;
}
constexpr auto Type::is_mat() const -> bool {
	return kind_ == TypeKind::Mat;
}
constexpr auto Type::is_atomic() const -> bool {
	return kind_ == TypeKind::Atomic;
}
constexpr auto Type::is_ptr() const -> bool {
	return kind_ == TypeKind::Ptr;
}
constexpr auto Type::is_ref() const -> bool {
	return kind_ == TypeKind::Ref;
}
constexpr auto Type::is_struct() const -> bool {
	return kind_ == TypeKind::Struct;
}
constexpr auto Type::is_texture() const -> bool {
	return kind_ == TypeKind::Texture;
}
constexpr auto Type::is_sampler() const -> bool {
	return kind_ == TypeKind::Sampler;
}
constexpr auto Type::is_unknown() const -> bool {
	return kind_ == TypeKind::Unknown;
}

constexpr auto Type::has_element() const -> bool {
	switch (kind_) {
		case TypeKind::Array:
		case TypeKind::Vec:
		case TypeKind::Mat:
		case TypeKind::Atomic:
		case TypeKind::Ptr:
		case TypeKind::Ref:
			return true;
		default:
			return false;
	}
}

// -- Type: payload accessors --

inline auto Type::struct_type() const -> StructType const & {
	if (kind_ != TypeKind::Struct || !struct_) {
		throw std::logic_error(
		    "called `Type::struct_type()` on a type that is not a struct");
	}
	return *struct_;
}

inline auto Type::struct_shared() const -> std::shared_ptr<StructType const> {
	return struct_;
}

inline auto Type::element() const -> Type const & {
	if (!element_) {
		throw std::logic_error(
		    "called `Type::element()` on a type without an inner type");
	}
	return *element_;
}

inline auto Type::array_size() const -> std::optional<std::size_t> {
	return array_size_;
}

inline auto Type::vec_n() const -> std::size_t {
	return static_cast<std::size_t>(vec_n_);
}

inline auto Type::mat_cols() const -> std::size_t {
	return static_cast<std::size_t>(mat_cols_);
}

inline auto Type::mat_rows() const -> std::size_t {
	return static_cast<std::size_t>(mat_rows_);
}

inline auto Type::space() const -> AddressSpace {
	return space_;
}

inline auto Type::access() const -> AccessMode {
	return access_;
}

inline auto Type::texture_type() const -> TextureType const & {
	return texture_;
}

inline auto Type::sampler_type() const -> SamplerType {
	return sampler_;
}

inline auto Type::ty() const -> Type {
	return *this;
}

inline auto Type::inner_ty() const -> Type {
	if (element_ && has_element()) {
		return *element_;
	}
	return *this;
}

inline auto Type::unwrap_atomic() const -> Type {
	if (kind_ != TypeKind::Atomic) {
		throw std::logic_error(
		    "called `Type::unwrap_atomic()` on a type that is not atomic");
	}
	return *element_;
}

inline auto Type::unwrap_struct() const -> std::shared_ptr<StructType const> {
	if (kind_ != TypeKind::Struct) {
		throw std::logic_error(
		    "called `Type::unwrap_struct()` on a type that is not a struct");
	}
	return struct_;
}

inline auto Type::unwrap_vec() const -> std::pair<std::size_t, Type> {
	if (kind_ != TypeKind::Vec) {
		throw std::logic_error(
		    "called `Type::unwrap_vec()` on a type that is not a vec");
	}
	return {vec_n(), *element_};
}

// -- Type: equality --

/// Structural equality. Shared payloads are compared by value, like Rust's
/// `Box`/`Rc` `PartialEq`.
inline auto operator==(Type const &a, Type const &b) -> bool {
	if (a.kind_ != b.kind_) {
		return false;
	}
	switch (a.kind_) {
		case TypeKind::Struct:
			if (!a.struct_ || !b.struct_) {
				return a.struct_ == b.struct_;
			}
			return *a.struct_ == *b.struct_;
		case TypeKind::Array:
			return a.array_size_ == b.array_size_ && a.element_ && b.element_ &&
			       *a.element_ == *b.element_;
		case TypeKind::Vec:
			return a.vec_n_ == b.vec_n_ && a.element_ && b.element_ &&
			       *a.element_ == *b.element_;
		case TypeKind::Mat:
			return a.mat_cols_ == b.mat_cols_ && a.mat_rows_ == b.mat_rows_ &&
			       a.element_ && b.element_ && *a.element_ == *b.element_;
		case TypeKind::Atomic:
			return a.element_ && b.element_ && *a.element_ == *b.element_;
		case TypeKind::Ptr:
		case TypeKind::Ref:
			return a.space_ == b.space_ && a.access_ == b.access_ && a.element_ &&
			       b.element_ && *a.element_ == *b.element_;
		case TypeKind::Texture:
			return a.texture_ == b.texture_;
		case TypeKind::Sampler:
			return a.sampler_ == b.sampler_;
		default:
			return true;
	}
}

// -- Type: abstractness predicates --

inline auto Type::is_abstract() const -> bool {
	switch (kind_) {
		case TypeKind::AbstractInt:
		case TypeKind::AbstractFloat:
			return true;
		case TypeKind::Array:
		case TypeKind::Vec:
		case TypeKind::Mat:
			return element_->is_abstract();
		case TypeKind::Struct:
			// there are a couple internal structs with abstract members:
			// __frexp_result_xxx and __ldexp_result_xxx
			if (struct_ && struct_->name.starts_with("__")) {
				return std::any_of(struct_->members.begin(), struct_->members.end(),
				                   [](StructMemberType const &m) -> bool {
					                   return m.ty.is_abstract();
				                   });
			}
			return false;
		default:
			return false;
	}
}

inline auto Type::is_concrete() const -> bool {
	return kind_ != TypeKind::Unknown && !is_abstract();
}

inline auto Type::is_storable() const -> bool {
	if (!is_concrete()) {
		return false;
	}
	switch (kind_) {
		case TypeKind::Bool:
		case TypeKind::I32:
		case TypeKind::U32:
		case TypeKind::F32:
		case TypeKind::F16:
		case TypeKind::Struct:
		case TypeKind::Array:
		case TypeKind::Vec:
		case TypeKind::Mat:
		case TypeKind::Atomic:
			return true;
		default:
			return false;
	}
}

// -- Type: memory layout (mem.rs) --

inline auto Type::size_of() const -> std::optional<std::uint32_t> {
	switch (kind_) {
		case TypeKind::Bool:
		case TypeKind::I32:
		case TypeKind::U32:
		case TypeKind::F32:
		case TypeKind::Atomic:
			return 4;
		case TypeKind::F16:
			return 2;
		case TypeKind::AbstractInt:
		case TypeKind::AbstractFloat:
			return std::nullopt;
		case TypeKind::Struct: {
			std::uint32_t offset = 0;
			for (auto const &m : struct_->members) {
				auto const size = m.size ? m.size : m.ty.size_of();
				if (!size.has_value()) {
					return std::nullopt;
				}
				auto const align = m.align ? m.align : m.ty.align_of();
				if (!align.has_value()) {
					return std::nullopt;
				}
				offset = round_up(*align, offset) + *size;
			}
			auto const align = align_of();
			if (!align.has_value()) {
				return std::nullopt;
			}
			return round_up(*align, offset);
		}
		case TypeKind::Array: {
			if (!array_size_.has_value()) {
				return std::nullopt;
			}
			auto const size = element_->size_of();
			auto const align = element_->align_of();
			if (!size.has_value() || !align.has_value()) {
				return std::nullopt;
			}
			return static_cast<std::uint32_t>(*array_size_) * round_up(*align, *size);
		}
		case TypeKind::Vec: {
			auto const size = element_->size_of();
			if (!size.has_value()) {
				return std::nullopt;
			}
			return static_cast<std::uint32_t>(vec_n_) * *size;
		}
		case TypeKind::Mat: {
			auto const align = vec(mat_rows_, *element_).align_of();
			if (!align.has_value()) {
				return std::nullopt;
			}
			return static_cast<std::uint32_t>(mat_cols_) * *align;
		}
		default:
			return std::nullopt;
	}
}

inline auto Type::min_size_of() const -> std::optional<std::uint32_t> {
	if (kind_ == TypeKind::Array && !array_size_.has_value()) {
		auto const align = element_->align_of();
		auto const size = element_->size_of();
		if (!align.has_value() || !size.has_value()) {
			return std::nullopt;
		}
		return round_up(*align, *size);
	}
	return size_of();
}

inline auto Type::align_of() const -> std::optional<std::uint32_t> {
	switch (kind_) {
		case TypeKind::Bool:
		case TypeKind::I32:
		case TypeKind::U32:
		case TypeKind::F32:
		case TypeKind::Atomic:
			return 4;
		case TypeKind::F16:
			return 2;
		case TypeKind::AbstractInt:
		case TypeKind::AbstractFloat:
			return std::nullopt;
		case TypeKind::Struct: {
			std::uint32_t max_align = 0;
			for (auto const &m : struct_->members) {
				auto const align = m.align ? m.align : m.ty.align_of();
				if (!align.has_value()) {
					return std::nullopt;
				}
				max_align = std::max(max_align, *align);
			}
			return max_align;
		}
		case TypeKind::Array:
			return element_->align_of();
		case TypeKind::Vec: {
			if (vec_n_ == 3) {
				switch (element_->kind()) {
					case TypeKind::I32:
					case TypeKind::U32:
					case TypeKind::F32:
						return 16;
					case TypeKind::F16:
						return 8;
					default:
						return std::nullopt;
				}
			}
			return size_of();
		}
		case TypeKind::Mat:
			return vec(mat_rows_, *element_).align_of();
		default:
			return std::nullopt;
	}
}

// -----------------------
// Display forward declarations
// -----------------------

// Declared early so that the error constructors below can render types with
// `to_string`; the definitions live in the Display section at the end.

inline auto operator<<(std::ostream &os, StructMemberType const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, StructType const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, Type const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, f16 v) -> std::ostream &;
inline auto operator<<(std::ostream &os, SampledType v) -> std::ostream &;
inline auto operator<<(std::ostream &os, TexelFormat v) -> std::ostream &;
inline auto operator<<(std::ostream &os, SamplerType v) -> std::ostream &;
inline auto operator<<(std::ostream &os, TextureType const &v)
    -> std::ostream &;

// -----------------------
// Value-layer errors
// -----------------------

/// Value-layer errors. wgsl-types has its own `Error` enum; the ported layer
/// reuses `wesl::Error` with `ErrorKind::Eval` and the exact `Display`
/// message of the corresponding wgsl-types variant.
namespace value_detail {

[[nodiscard]] inline auto eval_error(std::string message) -> Error {
	return Error{.kind = ErrorKind::Eval, .message = std::move(message)};
}

}  // namespace value_detail

/// `Error::Unary`: "cannot use unary operator `{op}` on type `{ty}`".
[[nodiscard]] inline auto error_unary(UnaryOperator op, Type const &ty)
    -> Error {
	return value_detail::eval_error("cannot use unary operator `" +
	                                to_string(op) + "` on type `" +
	                                to_string(ty) + "`");
}

/// `Error::Todo`: "not implemented: `{what}`".
[[nodiscard]] inline auto error_todo(std::string const &what) -> Error {
	return value_detail::eval_error("not implemented: `" + what + "`");
}

/// `Error::UnknownType`: "unknown type `{name}`".
[[nodiscard]] inline auto error_unknown_type(std::string const &name) -> Error {
	return value_detail::eval_error("unknown type `" + name + "`");
}

/// `Error::Component`: "`{ty}` has no component `{name}`".
[[nodiscard]] inline auto error_component(Type const &ty,
                                          std::string const &name) -> Error {
	return value_detail::eval_error("`" + to_string(ty) + "` has no component `" +
	                                name + "`");
}

/// `Error::NotIndexable`: "`{ty}` cannot be indexed".
[[nodiscard]] inline auto error_not_indexable(Type const &ty) -> Error {
	return value_detail::eval_error("`" + to_string(ty) + "` cannot be indexed");
}

/// `Error::OutOfBounds`: "index `{i}` is out-of-bounds for `{ty}` of `{n}`
/// components".
[[nodiscard]] inline auto error_out_of_bounds(std::size_t index,
                                              Type const &ty,
                                              std::size_t n) -> Error {
	return value_detail::eval_error(
	    "index `" + std::to_string(index) + "` is out-of-bounds for `" +
	    to_string(ty) + "` of `" + std::to_string(n) + "` components");
}

/// An invalid reference (the Rust `expect("invalid reference")` panic): a
/// `RefInstance` without a cell, which only the C++ default constructor can
/// produce.
[[nodiscard]] inline auto error_invalid_reference() -> Error {
	return value_detail::eval_error("invalid reference");
}

/// `Error::NotRead`: "attempt to read a write-only reference".
[[nodiscard]] inline auto error_not_read() -> Error {
	return value_detail::eval_error("attempt to read a write-only reference");
}

/// `Error::NotWrite`: "attempt to write to a read-only reference".
[[nodiscard]] inline auto error_not_write() -> Error {
	return value_detail::eval_error("attempt to write to a read-only reference");
}

/// `Error::NotReadWrite`: "reference is not read-write".
[[nodiscard]] inline auto error_not_read_write() -> Error {
	return value_detail::eval_error("reference is not read-write");
}

/// `Error::WriteRefType`: "cannot write a `{new_ty}` to a reference to
/// `{ty}`".
[[nodiscard]] inline auto error_write_ref_type(Type const &new_ty,
                                               Type const &ty) -> Error {
	return value_detail::eval_error("cannot write a `" + to_string(new_ty) +
	                                "` to a reference to `" + to_string(ty) +
	                                "`");
}

/// `Error::NotConstructible`: "`{ty}` is not constructible".
[[nodiscard]] inline auto error_not_constructible(Type const &ty) -> Error {
	return value_detail::eval_error("`" + to_string(ty) +
	                                "` is not constructible");
}

/// `Error::NotScalar`: "expected a scalar type, got `{ty}`".
[[nodiscard]] inline auto error_not_scalar(Type const &ty) -> Error {
	return value_detail::eval_error("expected a scalar type, got `" +
	                                to_string(ty) + "`");
}

/// `Error::Conversion`: "cannot convert from `{from}` to `{to}`".
[[nodiscard]] inline auto error_conversion(Type const &from_ty,
                                           Type const &to_ty) -> Error {
	return value_detail::eval_error("cannot convert from `" + to_string(from_ty) +
	                                "` to `" + to_string(to_ty) + "`");
}

/// Access-mode predicates (`AccessMode::is_read`/`is_write` in syntax.rs).
[[nodiscard]] constexpr auto is_read(AccessMode access) -> bool {
	return access == AccessMode::Read || access == AccessMode::ReadWrite;
}
[[nodiscard]] constexpr auto is_write(AccessMode access) -> bool {
	return access == AccessMode::Write || access == AccessMode::ReadWrite;
}

// -----------------------
// 5. literals and instances
// -----------------------

/// Instance of a scalar (literal) type (Rust `LiteralInstance`).
///
/// The alternatives are, in order: `bool` (`Bool`), `std::int64_t`
/// (`AbstractInt`), `double` (`AbstractFloat`), `std::int32_t` (`I32`),
/// `std::uint32_t` (`U32`), `float` (`F32`) and `f16` (`F16`), matching the
/// Rust enum, so e.g. `std::holds_alternative<double>(lit)` tests for an
/// abstract float. Prefer the named factories (`LiteralInstance::f32(1.0f)`)
/// to the inherited `std::variant` constructors, which pick the alternative
/// with the best conversion (e.g. `LiteralInstance{1}` is an `I32`).
struct LiteralInstance : std::variant<bool,
                                      std::int64_t,
                                      double,
                                      std::int32_t,
                                      std::uint32_t,
                                      float,
                                      f16> {
	using variant::variant;

	static auto boolean(bool value) -> LiteralInstance;
	static auto abstract_int(std::int64_t value) -> LiteralInstance;
	static auto abstract_float(double value) -> LiteralInstance;
	static auto i32(std::int32_t value) -> LiteralInstance;
	static auto u32(std::uint32_t value) -> LiteralInstance;
	static auto f32(float value) -> LiteralInstance;
	static auto half(f16 value) -> LiteralInstance;

	[[nodiscard]] auto ty() const -> Type;
	[[nodiscard]] auto inner_ty() const -> Type { return ty(); }

	[[nodiscard]] auto is_bool() const -> bool;
	[[nodiscard]] auto is_abstract_int() const -> bool;
	[[nodiscard]] auto is_abstract_float() const -> bool;
	[[nodiscard]] auto is_i32() const -> bool;
	[[nodiscard]] auto is_u32() const -> bool;
	[[nodiscard]] auto is_f32() const -> bool;
	[[nodiscard]] auto is_f16() const -> bool;
	[[nodiscard]] auto is_abstract() const -> bool;

	// -- Rust `unwrap_*` equivalents (throw `std::bad_variant_access`) --

	[[nodiscard]] auto unwrap_bool() const -> bool;
	[[nodiscard]] auto unwrap_abstract_int() const -> std::int64_t;
	[[nodiscard]] auto unwrap_abstract_float() const -> double;
	[[nodiscard]] auto unwrap_i32() const -> std::int32_t;
	[[nodiscard]] auto unwrap_u32() const -> std::uint32_t;
	[[nodiscard]] auto unwrap_f32() const -> float;
	[[nodiscard]] auto unwrap_f16() const -> f16;

	[[nodiscard]] auto is_infinite() const -> bool;
	[[nodiscard]] auto is_finite() const -> bool;

	/// Convert to another type, applying the [conversion rank] rules.
	///
	/// [conversion rank]: https://www.w3.org/TR/WGSL/#conversion-rank
	[[nodiscard]] auto convert_to(Type const &ty) const
	    -> std::optional<LiteralInstance>;
	[[nodiscard]] auto convert_inner_to(Type const &ty) const
	    -> std::optional<LiteralInstance> {
		return convert_to(ty);
	}
	[[nodiscard]] auto is_convertible_to(Type const &ty) const -> bool;

	/// The little-endian memory representation, or `nullopt` for `bool` and
	/// the abstract types (which are not host-shareable).
	[[nodiscard]] auto to_buffer() const
	    -> std::optional<std::vector<std::uint8_t>>;

	/// The zero value of a scalar type.
	static auto zero_value(Type const &ty)
	    -> std::expected<LiteralInstance, Error>;
};

inline auto LiteralInstance::boolean(bool value) -> LiteralInstance {
	return LiteralInstance{value};
}
inline auto LiteralInstance::abstract_int(std::int64_t value)
    -> LiteralInstance {
	return LiteralInstance{value};
}
inline auto LiteralInstance::abstract_float(double value) -> LiteralInstance {
	return LiteralInstance{value};
}
inline auto LiteralInstance::i32(std::int32_t value) -> LiteralInstance {
	return LiteralInstance{value};
}
inline auto LiteralInstance::u32(std::uint32_t value) -> LiteralInstance {
	return LiteralInstance{value};
}
inline auto LiteralInstance::f32(float value) -> LiteralInstance {
	return LiteralInstance{value};
}
inline auto LiteralInstance::half(f16 value) -> LiteralInstance {
	return LiteralInstance{value};
}

inline auto LiteralInstance::ty() const -> Type {
	switch (index()) {
		case 0:
			return Type::boolean();
		case 1:
			return Type::abstract_int();
		case 2:
			return Type::abstract_float();
		case 3:
			return Type::i32();
		case 4:
			return Type::u32();
		case 5:
			return Type::f32();
		default:
			return Type::half();
	}
}

inline auto LiteralInstance::is_bool() const -> bool {
	return index() == 0;
}
inline auto LiteralInstance::is_abstract_int() const -> bool {
	return index() == 1;
}
inline auto LiteralInstance::is_abstract_float() const -> bool {
	return index() == 2;
}
inline auto LiteralInstance::is_i32() const -> bool {
	return index() == 3;
}
inline auto LiteralInstance::is_u32() const -> bool {
	return index() == 4;
}
inline auto LiteralInstance::is_f32() const -> bool {
	return index() == 5;
}
inline auto LiteralInstance::is_f16() const -> bool {
	return index() == 6;
}

inline auto LiteralInstance::is_abstract() const -> bool {
	return index() == 1 || index() == 2;
}

inline auto LiteralInstance::unwrap_bool() const -> bool {
	return std::get<bool>(*this);
}
inline auto LiteralInstance::unwrap_abstract_int() const -> std::int64_t {
	return std::get<std::int64_t>(*this);
}
inline auto LiteralInstance::unwrap_abstract_float() const -> double {
	return std::get<double>(*this);
}
inline auto LiteralInstance::unwrap_i32() const -> std::int32_t {
	return std::get<std::int32_t>(*this);
}
inline auto LiteralInstance::unwrap_u32() const -> std::uint32_t {
	return std::get<std::uint32_t>(*this);
}
inline auto LiteralInstance::unwrap_f32() const -> float {
	return std::get<float>(*this);
}
inline auto LiteralInstance::unwrap_f16() const -> f16 {
	return std::get<f16>(*this);
}

inline auto LiteralInstance::is_infinite() const -> bool {
	switch (index()) {
		case 2:
			return std::isinf(std::get<double>(*this));
		case 5:
			return std::isinf(std::get<float>(*this));
		case 6:
			return std::get<f16>(*this).is_infinite();
		default:
			return false;
	}
}

inline auto LiteralInstance::is_finite() const -> bool {
	return !is_infinite();
}

/// Rust's `Debug`/`Display` equality for literals: IEEE `==` semantics for
/// floats (`NaN != NaN`, `0.0 == -0.0`).
inline auto operator==(LiteralInstance const &a, LiteralInstance const &b)
    -> bool {
	return static_cast<LiteralInstance::variant const &>(a) ==
	       static_cast<LiteralInstance::variant const &>(b);
}

inline auto operator!=(LiteralInstance const &a, LiteralInstance const &b)
    -> bool {
	return !(a == b);
}

/// Path to a memory view of an instance (Rust `MemView`).
///
/// There are two ways to create a memory view: accessing a `struct` member
/// (`struct.member`) or indexing an `array`, `vec` or `mat` (`arr[n]`).
/// Reference: <https://www.w3.org/TR/WGSL/#memory-views>
struct MemView {
	enum class Kind : std::uint8_t { Whole, Member, Index };

	MemView() = default;
	/// Views are value types (Rust's `MemView` is cloned deeply), so copies
	/// never share their tail.
	MemView(MemView const &other) { *this = other; }
	MemView(MemView &&) noexcept = default;
	auto operator=(MemView const &other) -> MemView &;
	auto operator=(MemView &&) noexcept -> MemView & = default;
	~MemView() = default;

	/// The whole instance.
	static auto whole() -> MemView { return MemView{}; }
	/// A view with a single member access.
	static auto member(std::string name) -> MemView;
	/// A view with a member access followed by `rest`.
	static auto member(std::string name, MemView const &rest) -> MemView;
	/// A view with a single index access.
	static auto index(std::size_t i) -> MemView;
	/// A view with an index access followed by `rest`.
	static auto index(std::size_t i, MemView const &rest) -> MemView;

	/// Append a member access to the end of the view.
	void append_member(std::string name);
	/// Append an index access to the end of the view.
	void append_index(std::size_t i);

	[[nodiscard]] auto kind() const -> Kind { return kind_; }
	[[nodiscard]] auto is_whole() const -> bool { return kind_ == Kind::Whole; }
	[[nodiscard]] auto member_name() const -> std::string const & {
		return member_;
	}
	[[nodiscard]] auto index_value() const -> std::size_t { return index_; }
	/// The tail of the view, or `nullptr` for `Whole`.
	[[nodiscard]] auto rest() const -> MemView const * { return rest_.get(); }

	friend auto operator==(MemView const &a, MemView const &b) -> bool;

 private:
	Kind kind_ = Kind::Whole;
	std::string member_;
	std::size_t index_ = 0;
	std::shared_ptr<MemView> rest_;
};

inline auto MemView::member(std::string name) -> MemView {
	return member(std::move(name), MemView{});
}

inline auto MemView::member(std::string name, MemView const &rest) -> MemView {
	MemView out;
	out.kind_ = Kind::Member;
	out.member_ = std::move(name);
	if (!rest.is_whole()) {
		out.rest_ = std::make_shared<MemView>(rest);
	}
	return out;
}

inline auto MemView::index(std::size_t i) -> MemView {
	return index(i, MemView{});
}

inline auto MemView::index(std::size_t i, MemView const &rest) -> MemView {
	MemView out;
	out.kind_ = Kind::Index;
	out.index_ = i;
	if (!rest.is_whole()) {
		out.rest_ = std::make_shared<MemView>(rest);
	}
	return out;
}

inline auto MemView::operator=(MemView const &other) -> MemView & {
	if (this == &other) {
		return *this;
	}
	kind_ = other.kind_;
	member_ = other.member_;
	index_ = other.index_;
	rest_ = other.rest_ ? std::make_shared<MemView>(*other.rest_) : nullptr;
	return *this;
}

inline void MemView::append_member(std::string name) {
	switch (kind_) {
		case Kind::Whole:
			kind_ = Kind::Member;
			member_ = std::move(name);
			index_ = 0;
			return;
		case Kind::Member:
		case Kind::Index:
			if (!rest_) {
				rest_ = std::make_shared<MemView>();
			}
			rest_->append_member(std::move(name));
			return;
	}
}

inline void MemView::append_index(std::size_t i) {
	switch (kind_) {
		case Kind::Whole:
			kind_ = Kind::Index;
			index_ = i;
			member_.clear();
			return;
		case Kind::Member:
		case Kind::Index:
			if (!rest_) {
				rest_ = std::make_shared<MemView>();
			}
			rest_->append_index(i);
			return;
	}
}

inline auto operator==(MemView const &a, MemView const &b) -> bool {
	if (a.kind() != b.kind()) {
		return false;
	}
	switch (a.kind()) {
		case MemView::Kind::Whole:
			return true;
		case MemView::Kind::Member:
			if (a.member_name() != b.member_name()) {
				return false;
			}
			break;
		case MemView::Kind::Index:
			if (a.index_value() != b.index_value()) {
				return false;
			}
			break;
	}
	MemView const *ra = a.rest();
	MemView const *rb = b.rest();
	if (ra == nullptr || rb == nullptr) {
		return ra == rb;
	}
	return *ra == *rb;
}

struct Instance;
struct Cell;

/// Instance of a `struct` type (Rust `StructInstance`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#struct-types>
struct StructInstance {
	/// The struct definition (Rust stores a `StructType` by value and clones
	/// it; sharing the immutable definition is equivalent and cheaper). It is
	/// named `struct_ty` because `ty()` is the `Ty` trait method.
	std::shared_ptr<StructType const> struct_ty;
	std::vector<Instance> members;

	StructInstance() = default;
	/// Create a `struct` instance.
	///
	/// Throws `std::invalid_argument` if there is not the right number of
	/// members, or if a member is not of the declared type (Rust panics).
	StructInstance(std::shared_ptr<StructType const> ty,
	               std::vector<Instance> members);
	StructInstance(StructType ty, std::vector<Instance> members);

	/// The struct definition.
	[[nodiscard]] auto struct_type() const -> StructType const & {
		return *struct_ty;
	}
	/// The member count.
	[[nodiscard]] auto n() const -> std::size_t;
	/// Get a member value by name.
	[[nodiscard]] auto member(std::string_view name) const -> Instance const *;
	/// Get a member value by name.
	[[nodiscard]] auto member_mut(std::string_view name) -> Instance *;

	[[nodiscard]] auto ty() const -> Type;
	[[nodiscard]] auto inner_ty() const -> Type { return ty(); }

	friend auto operator==(StructInstance const &a, StructInstance const &b)
	    -> bool;
};

/// Instance of an `array<T, N>` type (Rust `ArrayInstance`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#array-types>
struct ArrayInstance {
	std::vector<Instance> components;
	/// Whether the array is runtime-sized (`array<T>`).
	bool runtime_sized = false;

	ArrayInstance() = default;
	/// Construct an array.
	///
	/// Throws `std::invalid_argument` if `components` is empty or if the
	/// components are not all of the same type (Rust panics).
	ArrayInstance(std::vector<Instance> components, bool runtime_sized);

	/// The element count.
	[[nodiscard]] auto n() const -> std::size_t;
	[[nodiscard]] auto get(std::size_t i) const -> Instance const *;
	[[nodiscard]] auto get(std::size_t i) -> Instance *;

	[[nodiscard]] auto ty() const -> Type;
	[[nodiscard]] auto inner_ty() const -> Type;

	friend auto operator==(ArrayInstance const &a, ArrayInstance const &b)
	    -> bool;
};

/// Instance of a `vecN<T>` type (Rust `VecInstance`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#vector-types>
struct VecInstance {
	std::vector<Instance> components;

	VecInstance() = default;
	/// Construct a `vec`.
	///
	/// Throws `std::invalid_argument` if the component count is not in
	/// `[2, 4]`, if the components are not all of the same type, or if that
	/// type is not a scalar (Rust panics).
	explicit VecInstance(std::vector<Instance> components);

	/// The component count.
	[[nodiscard]] auto n() const -> std::size_t;
	[[nodiscard]] auto get(std::size_t i) const -> Instance const *;
	[[nodiscard]] auto get(std::size_t i) -> Instance *;

	[[nodiscard]] auto ty() const -> Type;
	[[nodiscard]] auto inner_ty() const -> Type;

	friend auto operator==(VecInstance const &a, VecInstance const &b) -> bool;
};

/// Instance of a `matCxR<T>` type (Rust `MatInstance`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#matrix-types>
struct MatInstance {
	/// Column vectors of the matrix.
	std::vector<Instance> columns;

	MatInstance() = default;
	/// Construct a `mat` from column vectors.
	///
	/// Throws `std::invalid_argument` if the number of columns is not in
	/// `[2, 4]`, if the columns don't have the same number of rows, or if the
	/// elements don't have the same type (Rust panics).
	explicit MatInstance(std::vector<Instance> columns);

	/// The row count.
	[[nodiscard]] auto r() const -> std::size_t;
	/// The column count.
	[[nodiscard]] auto c() const -> std::size_t;
	[[nodiscard]] auto col(std::size_t i) const -> Instance const *;
	[[nodiscard]] auto col(std::size_t i) -> Instance *;
	/// Get a component: column `col`, then row `row`.
	[[nodiscard]] auto get(std::size_t col, std::size_t row) const
	    -> Instance const *;
	[[nodiscard]] auto get(std::size_t col, std::size_t row) -> Instance *;

	[[nodiscard]] auto ty() const -> Type;
	[[nodiscard]] auto inner_ty() const -> Type;

	friend auto operator==(MatInstance const &a, MatInstance const &b) -> bool;
};

/// Instance of a `ref<AS, T, AM>` type (Rust `RefInstance`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#ref-ptr-types>
struct RefInstance {
	/// The referenced (inner) type.
	Type ty;
	AddressSpace space = AddressSpace::Function;
	AccessMode access = AccessMode::ReadWrite;
	/// The path to the referenced value inside the cell.
	MemView view;
	/// The shared cell; every copy of a `RefInstance` shares it.
	std::shared_ptr<Cell> ptr;

	RefInstance() = default;
	/// Wrap an instance into a fresh cell with a whole view.
	RefInstance(Instance inst, AddressSpace space, AccessMode access);

	/// Get a reference to a `struct` or `vec` member.
	[[nodiscard]] auto view_member(std::string const &comp) const
	    -> std::expected<RefInstance, Error>;
	/// Get a reference to an `array`, `vec` or `mat` component.
	[[nodiscard]] auto view_index(std::size_t index) const
	    -> std::expected<RefInstance, Error>;

	/// Read the referenced value (applies the read access check).
	[[nodiscard]] auto read() const -> std::expected<Instance const *, Error>;
	/// Write the referenced value (applies the write access checks).
	[[nodiscard]] auto write(Instance value) const -> std::expected<void, Error>;
	/// Get mutable access to the referenced value.
	[[nodiscard]] auto read_write() -> std::expected<Instance *, Error>;

	friend auto operator==(RefInstance const &a, RefInstance const &b) -> bool;
};

/// Instance of a `ptr<AS, T, AM>` type (Rust `PtrInstance`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#ref-ptr-types>
struct PtrInstance {
	RefInstance ptr;

	PtrInstance() = default;
	explicit PtrInstance(RefInstance r) : ptr(std::move(r)) { }

	[[nodiscard]] auto ty() const -> Type;
	[[nodiscard]] auto inner_ty() const -> Type { return ty(); }

	friend auto operator==(PtrInstance const &a, PtrInstance const &b) -> bool;
};

/// `atomic<T>` instance (Rust `AtomicInstance`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#atomic-types>
class AtomicInstance {
 public:
	/// `atomic<i32>(0)` (Rust has no default constructor; a zero-initialized
	/// atomic is the only sensible default and keeps `inner()` non-null).
	AtomicInstance();
	/// Throws `std::invalid_argument` if the instance is not an `i32` or `u32`
	/// (Rust panics).
	explicit AtomicInstance(Instance inst);
	/// Copies are deep (Rust's `Box<Instance>` is cloned on copy).
	AtomicInstance(AtomicInstance const &other);
	auto operator=(AtomicInstance const &other) -> AtomicInstance &;
	AtomicInstance(AtomicInstance &&) noexcept = default;
	auto operator=(AtomicInstance &&) noexcept -> AtomicInstance & = default;
	~AtomicInstance() = default;

	[[nodiscard]] auto inner() const -> Instance const &;
	auto inner_mut() -> Instance &;

	[[nodiscard]] auto ty() const -> Type;
	[[nodiscard]] auto inner_ty() const -> Type;

	friend auto operator==(AtomicInstance const &a, AtomicInstance const &b)
	    -> bool;

 private:
	std::shared_ptr<Instance> content_;
};

/// The opaque-instance payload: Rust's `Instance::Opaque(Type)` variant, used
/// for instances that cannot be computed yet (textures, samplers, ...).
struct OpaqueInstance {
	Type type;

	/// The type of the opaque instance.
	[[nodiscard]] auto ty() const -> Type { return type; }
	[[nodiscard]] auto inner_ty() const -> Type { return type; }
	[[nodiscard]] auto type_of() const -> Type { return type; }

	friend auto operator==(OpaqueInstance const &a, OpaqueInstance const &b)
	    -> bool {
		return a.type == b.type;
	}
};

/// Instance of a plain type (Rust `Instance`).
///
/// Reference: <https://www.w3.org/TR/WGSL/#plain-types-section>
///
/// The alternatives are, in order: `LiteralInstance`, `StructInstance`,
/// `ArrayInstance`, `VecInstance`, `MatInstance`, `PtrInstance`,
/// `RefInstance`, `AtomicInstance` and `OpaqueInstance`, matching the Rust
/// enum. Use the inherited `std::variant` API (`std::get_if`,
/// `std::holds_alternative`, ...) to inspect an instance.
struct Instance : std::variant<LiteralInstance,
                               StructInstance,
                               ArrayInstance,
                               VecInstance,
                               MatInstance,
                               PtrInstance,
                               RefInstance,
                               AtomicInstance,
                               OpaqueInstance> {
	using variant::variant;

	// -- Ty trait --

	[[nodiscard]] auto ty() const -> Type;
	[[nodiscard]] auto inner_ty() const -> Type;

	// -- memory views --

	/// Get an instance representing a memory view.
	///
	/// Reference: <https://www.w3.org/TR/WGSL/#memory-views>
	[[nodiscard]] auto view(MemView const &view) const
	    -> std::expected<Instance const *, Error>;
	/// Get a mutable instance representing a memory view.
	[[nodiscard]] auto view_mut(MemView const &view)
	    -> std::expected<Instance *, Error>;
	/// Mutate the instance (this is the operation performed by the assignment
	/// operator) and return the previous value.
	[[nodiscard]] auto write(Instance value) -> std::expected<Instance, Error>;

	// -- conversions --

	/// Apply the load rule: repeatedly read `Ref` instances.
	[[nodiscard]] auto loaded() const -> std::expected<Instance, Error>;
	[[nodiscard]] auto is_convertible_to(Type const &ty) const -> bool;
	[[nodiscard]] auto convert_to(Type const &ty) const
	    -> std::optional<Instance>;
	[[nodiscard]] auto convert_inner_to(Type const &ty) const
	    -> std::optional<Instance>;

	// -- memory layout (mem.rs) --

	/// The little-endian memory representation of a host-shareable instance,
	/// or `nullopt` if the type is not host-shareable.
	[[nodiscard]] auto to_buffer() const
	    -> std::optional<std::vector<std::uint8_t>>;
	/// Load an instance from a byte buffer.
	///
	/// Returns `nullopt` if the type is not host-shareable or if the buffer is
	/// too small. The buffer can be larger than the type; extra bytes are
	/// ignored.
	static auto from_buffer(std::span<std::uint8_t const> buf, Type const &ty)
	    -> std::optional<Instance>;

	// -- zero values --

	/// The zero value of a type (wgsl-types' `Instance::zero_value`).
	static auto zero_value(Type const &ty) -> std::expected<Instance, Error>;
	/// The zero value of a *storable* type: unlike [`zero_value`], this also
	/// handles atomics and composites of atomics.
	static auto storable_zero_value(Type const &ty)
	    -> std::expected<Instance, Error>;

	// -- Rust `unwrap_*` equivalents (throw `std::logic_error`) --

	[[nodiscard]] auto unwrap_literal() const -> LiteralInstance;
	[[nodiscard]] auto unwrap_struct() const -> StructInstance const &;
	[[nodiscard]] auto unwrap_array() const -> ArrayInstance const &;
	[[nodiscard]] auto unwrap_vec() const -> VecInstance const &;
	[[nodiscard]] auto unwrap_vec_mut() -> VecInstance &;
	[[nodiscard]] auto unwrap_mat() const -> MatInstance const &;
	[[nodiscard]] auto unwrap_ref() const -> RefInstance const &;
	[[nodiscard]] auto unwrap_atomic() const -> AtomicInstance const &;
};

inline auto operator==(Instance const &a, Instance const &b) -> bool;

/// The shared mutable cell behind a [`RefInstance`] (Rust's
/// `Rc<RefCell<Instance>>`).
struct Cell {
	Instance inst;

	explicit Cell(Instance i) : inst(std::move(i)) { }
	[[nodiscard]] auto get() const -> Instance const & { return inst; }
	auto get_mut() -> Instance & { return inst; }
};

// -----------------------
// Display forward declarations (instances)
// -----------------------

// Declared here so that the instance member definitions below can format
// instances with `to_string`; the definitions live in the Display section.

inline auto operator<<(std::ostream &os, MemView const &v) -> std::ostream &;
inline auto operator<<(std::ostream &os, LiteralInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, StructInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, ArrayInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, VecInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, MatInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, PtrInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, RefInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, AtomicInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, OpaqueInstance const &v)
    -> std::ostream &;
inline auto operator<<(std::ostream &os, Instance const &v) -> std::ostream &;

// -- StructInstance --

inline StructInstance::StructInstance(std::shared_ptr<StructType const> ty,
                                      std::vector<Instance> members_)
    : struct_ty(std::move(ty)), members(std::move(members_)) {
	if (!struct_ty || struct_ty->members.size() != members.size()) {
		throw std::invalid_argument(
		    "StructInstance: struct type and member count do not match");
	}
	for (std::size_t i = 0; i < members.size(); ++i) {
		if (!(struct_ty->members[i].ty == members[i].ty())) {
			throw std::invalid_argument("StructInstance: member `" +
			                            struct_ty->members[i].name + "` has type `" +
			                            to_string(members[i].ty()) + "`, expected `" +
			                            to_string(struct_ty->members[i].ty) + "`");
		}
	}
}

inline StructInstance::StructInstance(StructType ty,
                                      std::vector<Instance> members_)
    : StructInstance(std::make_shared<StructType const>(std::move(ty)),
		                 std::move(members_)) { }

inline auto StructInstance::n() const -> std::size_t {
	return members.size();
}

inline auto StructInstance::member(std::string_view name) const
    -> Instance const * {
	if (!struct_ty) {
		return nullptr;
	}
	std::size_t const n_members =
	    std::min(struct_ty->members.size(), members.size());
	for (std::size_t i = 0; i < n_members; ++i) {
		if (struct_ty->members[i].name == name) {
			return &members[i];
		}
	}
	return nullptr;
}

inline auto StructInstance::member_mut(std::string_view name) -> Instance * {
	if (!struct_ty) {
		return nullptr;
	}
	std::size_t const n_members =
	    std::min(struct_ty->members.size(), members.size());
	for (std::size_t i = 0; i < n_members; ++i) {
		if (struct_ty->members[i].name == name) {
			return &members[i];
		}
	}
	return nullptr;
}

inline auto StructInstance::ty() const -> Type {
	return Type::structure(struct_ty);
}

inline auto operator==(StructInstance const &a, StructInstance const &b)
    -> bool {
	bool const same_ty = (!a.struct_ty || !b.struct_ty)
	                         ? a.struct_ty == b.struct_ty
	                         : *a.struct_ty == *b.struct_ty;
	return same_ty && a.members == b.members;
}

// -- ArrayInstance --

inline ArrayInstance::ArrayInstance(std::vector<Instance> components_,
                                    bool runtime_sized_)
    : components(std::move(components_)), runtime_sized(runtime_sized_) {
	if (components.empty()) {
		throw std::invalid_argument("ArrayInstance: arrays must not be empty");
	}
	Type const ty = components.front().ty();
	for (auto const &c : components) {
		if (!(c.ty() == ty)) {
			throw std::invalid_argument(
			    "ArrayInstance: components must all have the same type");
		}
	}
}

inline auto ArrayInstance::n() const -> std::size_t {
	return components.size();
}

inline auto ArrayInstance::get(std::size_t i) const -> Instance const * {
	return i < components.size() ? &components[i] : nullptr;
}

inline auto ArrayInstance::get(std::size_t i) -> Instance * {
	return i < components.size() ? &components[i] : nullptr;
}

inline auto ArrayInstance::inner_ty() const -> Type {
	if (components.empty()) {
		throw std::logic_error(
		    "called `ArrayInstance::inner_ty()` on an empty array");
	}
	return components.front().ty();
}

inline auto ArrayInstance::ty() const -> Type {
	return Type::array(inner_ty(), runtime_sized
	                                   ? std::optional<std::size_t>{}
																		 : std::optional<std::size_t>{n()});
}

inline auto operator==(ArrayInstance const &a, ArrayInstance const &b) -> bool {
	return a.runtime_sized == b.runtime_sized && a.components == b.components;
}

// -- VecInstance --

inline VecInstance::VecInstance(std::vector<Instance> components_)
    : components(std::move(components_)) {
	if (components.size() < 2 || components.size() > 4) {
		throw std::invalid_argument(
		    "VecInstance: the component count must be in [2, 4]");
	}
	Type const ty = components.front().ty();
	for (auto const &c : components) {
		if (!(c.ty() == ty)) {
			throw std::invalid_argument(
			    "VecInstance: components must all have the same type");
		}
	}
	if (!ty.is_scalar()) {
		throw std::invalid_argument(
		    "VecInstance: the component type must be a scalar");
	}
}

inline auto VecInstance::n() const -> std::size_t {
	return components.size();
}

inline auto VecInstance::get(std::size_t i) const -> Instance const * {
	return i < components.size() ? &components[i] : nullptr;
}

inline auto VecInstance::get(std::size_t i) -> Instance * {
	return i < components.size() ? &components[i] : nullptr;
}

inline auto VecInstance::inner_ty() const -> Type {
	if (components.empty()) {
		throw std::logic_error("called `VecInstance::inner_ty()` on an empty vec");
	}
	return components.front().ty();
}

inline auto VecInstance::ty() const -> Type {
	return Type::vec(n(), inner_ty());
}

inline auto operator==(VecInstance const &a, VecInstance const &b) -> bool {
	return a.components == b.components;
}

// -- MatInstance --

inline MatInstance::MatInstance(std::vector<Instance> columns_)
    : columns(std::move(columns_)) {
	if (columns.size() < 2 || columns.size() > 4) {
		throw std::invalid_argument(
		    "MatInstance: the column count must be in [2, 4]");
	}
	for (auto const &col : columns) {
		if (std::get_if<VecInstance>(&col) == nullptr) {
			throw std::invalid_argument(
			    "MatInstance: columns must be vector instances");
		}
	}
	std::size_t const rows = columns.front().unwrap_vec().n();
	Type const ty = columns.front().unwrap_vec().inner_ty();
	for (auto const &col : columns) {
		if (col.unwrap_vec().n() != rows) {
			throw std::invalid_argument(
			    "MatInstance: columns must have the same number of rows");
		}
		if (!(col.unwrap_vec().inner_ty() == ty)) {
			throw std::invalid_argument(
			    "MatInstance: columns must have the same type");
		}
	}
}

inline auto MatInstance::r() const -> std::size_t {
	if (columns.empty()) {
		throw std::logic_error("called `MatInstance::r()` on an empty matrix");
	}
	return columns.front().unwrap_vec().n();
}

inline auto MatInstance::c() const -> std::size_t {
	return columns.size();
}

inline auto MatInstance::col(std::size_t i) const -> Instance const * {
	return i < columns.size() ? &columns[i] : nullptr;
}

inline auto MatInstance::col(std::size_t i) -> Instance * {
	return i < columns.size() ? &columns[i] : nullptr;
}

inline auto MatInstance::get(std::size_t col, std::size_t row) const
    -> Instance const * {
	Instance const *c = this->col(col);
	if (c == nullptr) {
		return nullptr;
	}
	auto const *v = std::get_if<VecInstance>(c);
	return v != nullptr ? v->get(row) : nullptr;
}

inline auto MatInstance::get(std::size_t col, std::size_t row) -> Instance * {
	Instance *c = this->col(col);
	if (c == nullptr) {
		return nullptr;
	}
	auto *v = std::get_if<VecInstance>(c);
	return v != nullptr ? v->get(row) : nullptr;
}

inline auto MatInstance::inner_ty() const -> Type {
	Instance const *c = col(0);
	if (c == nullptr) {
		throw std::logic_error(
		    "called `MatInstance::inner_ty()` on an empty matrix");
	}
	return c->unwrap_vec().inner_ty();
}

inline auto MatInstance::ty() const -> Type {
	return Type::mat(c(), r(), inner_ty());
}

inline auto operator==(MatInstance const &a, MatInstance const &b) -> bool {
	return a.columns == b.columns;
}

// -- PtrInstance --

inline auto PtrInstance::ty() const -> Type {
	return Type::ptr(ptr.space, ptr.ty, ptr.access);
}

inline auto operator==(PtrInstance const &a, PtrInstance const &b) -> bool {
	return a.ptr == b.ptr;
}

// -- RefInstance --

inline RefInstance::RefInstance(Instance inst,
                                AddressSpace space_,
                                AccessMode access_)
    : ty(inst.ty()),
      space(space_),
      access(access_),
      view(MemView::whole()),
      ptr(std::make_shared<Cell>(std::move(inst))) { }

inline auto RefInstance::view_member(std::string const &comp) const
    -> std::expected<RefInstance, Error> {
	if (!is_read(access)) {
		return std::unexpected(error_not_read());
	}
	if (!ptr) {
		return std::unexpected(error_invalid_reference());
	}
	MemView new_view = view;
	new_view.append_member(comp);
	auto const target = ptr->get().view(new_view);
	if (!target) {
		return std::unexpected(target.error());
	}
	RefInstance out = *this;
	out.view = std::move(new_view);
	out.ty = (*target)->ty();
	return out;
}

inline auto RefInstance::view_index(std::size_t index) const
    -> std::expected<RefInstance, Error> {
	if (!is_read(access)) {
		return std::unexpected(error_not_read());
	}
	if (!ptr) {
		return std::unexpected(error_invalid_reference());
	}
	MemView new_view = view;
	new_view.append_index(index);
	auto const target = ptr->get().view(new_view);
	if (!target) {
		return std::unexpected(target.error());
	}
	RefInstance out = *this;
	out.view = std::move(new_view);
	out.ty = (*target)->ty();
	return out;
}

inline auto RefInstance::read() const
    -> std::expected<Instance const *, Error> {
	if (!is_read(access)) {
		return std::unexpected(error_not_read());
	}
	if (!ptr) {
		return std::unexpected(error_invalid_reference());
	}
	auto const target = ptr->get().view(view);
	if (!target) {
		return std::unexpected(target.error());
	}
	return *target;
}

inline auto RefInstance::write(Instance value) const
    -> std::expected<void, Error> {
	if (!is_write(access)) {
		return std::unexpected(error_not_write());
	}
	if (value.ty() != ty) {
		return std::unexpected(error_write_ref_type(value.ty(), ty));
	}
	if (!ptr) {
		return std::unexpected(error_invalid_reference());
	}
	auto const slot = ptr->get_mut().view_mut(view);
	if (!slot) {
		return std::unexpected(slot.error());
	}
	*(*slot) = std::move(value);
	return {};
}

inline auto RefInstance::read_write() -> std::expected<Instance *, Error> {
	if (!is_write(access)) {
		return std::unexpected(error_not_read_write());
	}
	if (!ptr) {
		return std::unexpected(error_invalid_reference());
	}
	return ptr->get_mut().view_mut(view);
}

/// `RefInstance` equality compares the referenced value, like Rust's
/// `Rc<RefCell<Instance>>` `PartialEq` (which borrows and compares contents).
inline auto operator==(RefInstance const &a, RefInstance const &b) -> bool {
	if (!(a.ty == b.ty) || a.space != b.space || a.access != b.access ||
	    !(a.view == b.view)) {
		return false;
	}
	if (!a.ptr || !b.ptr) {
		return a.ptr == b.ptr;
	}
	return a.ptr->get() == b.ptr->get();
}

// -- AtomicInstance --

inline AtomicInstance::AtomicInstance()
    : content_(std::make_shared<Instance>(LiteralInstance::i32(0))) { }

inline AtomicInstance::AtomicInstance(Instance inst) {
	Type const ty = inst.ty();
	if (!ty.is_i32() && !ty.is_u32()) {
		throw std::invalid_argument(
		    "AtomicInstance: atomics must hold an `i32` or `u32`, got `" +
		    to_string(ty) + "`");
	}
	content_ = std::make_shared<Instance>(std::move(inst));
}

inline AtomicInstance::AtomicInstance(AtomicInstance const &other)
    : content_(other.content_ ? std::make_shared<Instance>(*other.content_)
		                          : nullptr) { }

inline auto AtomicInstance::operator=(AtomicInstance const &other)
    -> AtomicInstance & {
	if (this == &other) {
		return *this;
	}
	content_ =
	    other.content_ ? std::make_shared<Instance>(*other.content_) : nullptr;
	return *this;
}

inline auto AtomicInstance::inner() const -> Instance const & {
	if (!content_) {
		throw std::logic_error(
		    "called `AtomicInstance::inner()` on an empty atomic");
	}
	return *content_;
}

inline auto AtomicInstance::inner_mut() -> Instance & {
	if (!content_) {
		throw std::logic_error(
		    "called `AtomicInstance::inner_mut()` on an empty atomic");
	}
	return *content_;
}

inline auto AtomicInstance::ty() const -> Type {
	return Type::atomic(inner_ty());
}

inline auto AtomicInstance::inner_ty() const -> Type {
	return inner().ty();
}

inline auto operator==(AtomicInstance const &a, AtomicInstance const &b)
    -> bool {
	return a.inner() == b.inner();
}

// -- Instance --

inline auto Instance::ty() const -> Type {
	switch (index()) {
		case 0:
			return std::get<LiteralInstance>(*this).ty();
		case 1:
			return std::get<StructInstance>(*this).ty();
		case 2:
			return std::get<ArrayInstance>(*this).ty();
		case 3:
			return std::get<VecInstance>(*this).ty();
		case 4:
			return std::get<MatInstance>(*this).ty();
		case 5:
			return std::get<PtrInstance>(*this).ty();
		case 6: {
			auto const &r = std::get<RefInstance>(*this);
			return Type::ref(r.space, r.ty, r.access);
		}
		case 7:
			return std::get<AtomicInstance>(*this).ty();
		default:
			return std::get<OpaqueInstance>(*this).ty();
	}
}

inline auto Instance::inner_ty() const -> Type {
	switch (index()) {
		case 0:
			return std::get<LiteralInstance>(*this).inner_ty();
		case 1:
			return std::get<StructInstance>(*this).inner_ty();
		case 2:
			return std::get<ArrayInstance>(*this).inner_ty();
		case 3:
			return std::get<VecInstance>(*this).inner_ty();
		case 4:
			return std::get<MatInstance>(*this).inner_ty();
		case 5:
			return std::get<PtrInstance>(*this).inner_ty();
		case 6: {
			auto const &r = std::get<RefInstance>(*this);
			return Type::ref(r.space, r.ty, r.access);
		}
		case 7:
			return std::get<AtomicInstance>(*this).inner_ty();
		default:
			return std::get<OpaqueInstance>(*this).inner_ty();
	}
}

inline auto Instance::view(MemView const &view) const
    -> std::expected<Instance const *, Error> {
	if (view.is_whole()) {
		return this;
	}
	static MemView const whole_view{};
	MemView const &tail = view.rest() != nullptr ? *view.rest() : whole_view;
	if (view.kind() == MemView::Kind::Member) {
		if (auto const *s = std::get_if<StructInstance>(this); s != nullptr) {
			Instance const *inst = s->member(view.member_name());
			if (inst == nullptr) {
				return std::unexpected(error_component(s->ty(), view.member_name()));
			}
			return inst->view(tail);
		}
		return std::unexpected(error_component(ty(), view.member_name()));
	}
	std::size_t const i = view.index_value();
	if (auto const *a = std::get_if<ArrayInstance>(this); a != nullptr) {
		Instance const *inst = a->get(i);
		if (inst == nullptr) {
			return std::unexpected(error_out_of_bounds(i, a->ty(), a->n()));
		}
		return inst->view(tail);
	}
	if (auto const *v = std::get_if<VecInstance>(this); v != nullptr) {
		Instance const *inst = v->get(i);
		if (inst == nullptr) {
			return std::unexpected(error_out_of_bounds(i, v->ty(), v->n()));
		}
		return inst->view(tail);
	}
	if (auto const *m = std::get_if<MatInstance>(this); m != nullptr) {
		Instance const *inst = m->col(i);
		if (inst == nullptr) {
			return std::unexpected(error_out_of_bounds(i, m->ty(), m->c()));
		}
		return inst->view(tail);
	}
	return std::unexpected(error_not_indexable(ty()));
}

inline auto Instance::view_mut(MemView const &view)
    -> std::expected<Instance *, Error> {
	if (view.is_whole()) {
		return this;
	}
	static MemView const whole_view{};
	MemView const &tail = view.rest() != nullptr ? *view.rest() : whole_view;
	if (view.kind() == MemView::Kind::Member) {
		if (auto *s = std::get_if<StructInstance>(this); s != nullptr) {
			Instance *inst = s->member_mut(view.member_name());
			if (inst == nullptr) {
				return std::unexpected(error_component(s->ty(), view.member_name()));
			}
			return inst->view_mut(tail);
		}
		return std::unexpected(error_component(ty(), view.member_name()));
	}
	std::size_t const i = view.index_value();
	if (auto *a = std::get_if<ArrayInstance>(this); a != nullptr) {
		Instance *inst = a->get(i);
		if (inst == nullptr) {
			return std::unexpected(error_out_of_bounds(i, a->ty(), a->n()));
		}
		return inst->view_mut(tail);
	}
	if (auto *v = std::get_if<VecInstance>(this); v != nullptr) {
		Instance *inst = v->get(i);
		if (inst == nullptr) {
			return std::unexpected(error_out_of_bounds(i, v->ty(), v->n()));
		}
		return inst->view_mut(tail);
	}
	if (auto *m = std::get_if<MatInstance>(this); m != nullptr) {
		Instance *inst = m->col(i);
		if (inst == nullptr) {
			return std::unexpected(error_out_of_bounds(i, m->ty(), m->c()));
		}
		return inst->view_mut(tail);
	}
	return std::unexpected(error_not_indexable(ty()));
}

inline auto Instance::write(Instance value) -> std::expected<Instance, Error> {
	if (!(value.ty() == ty())) {
		return std::unexpected(error_write_ref_type(value.ty(), ty()));
	}
	Instance old = std::move(*this);
	*this = std::move(value);
	return old;
}

inline auto operator==(Instance const &a, Instance const &b) -> bool {
	return static_cast<Instance::variant const &>(a) ==
	       static_cast<Instance::variant const &>(b);
}

inline auto operator!=(Instance const &a, Instance const &b) -> bool {
	return !(a == b);
}

// -- Instance: unwrap helpers --

inline auto Instance::unwrap_literal() const -> LiteralInstance {
	auto const *v = std::get_if<LiteralInstance>(this);
	if (v == nullptr) {
		throw std::logic_error(
		    "called `Instance::unwrap_literal()` on an instance that is not a "
		    "literal");
	}
	return *v;
}

inline auto Instance::unwrap_struct() const -> StructInstance const & {
	return std::get<StructInstance>(*this);
}

inline auto Instance::unwrap_array() const -> ArrayInstance const & {
	return std::get<ArrayInstance>(*this);
}

inline auto Instance::unwrap_vec() const -> VecInstance const & {
	return std::get<VecInstance>(*this);
}

inline auto Instance::unwrap_vec_mut() -> VecInstance & {
	return std::get<VecInstance>(*this);
}

inline auto Instance::unwrap_mat() const -> MatInstance const & {
	return std::get<MatInstance>(*this);
}

inline auto Instance::unwrap_ref() const -> RefInstance const & {
	return std::get<RefInstance>(*this);
}

inline auto Instance::unwrap_atomic() const -> AtomicInstance const & {
	return std::get<AtomicInstance>(*this);
}

// -----------------------
// 6. memory layout (mem.rs)
// -----------------------

namespace value_detail {

/// The little-endian byte representation of an unsigned integer.
template <typename UInt>
[[nodiscard]] constexpr auto le_bytes(UInt value)
    -> std::array<std::uint8_t, sizeof(UInt)> {
	std::array<std::uint8_t, sizeof(UInt)> out{};
	for (std::size_t i = 0; i < sizeof(UInt); ++i) {
		auto const shift = static_cast<std::uint32_t>(8U * i);
		out.at(i) = static_cast<std::uint8_t>(
		    (static_cast<std::uint64_t>(value) >> shift) & 0xFFU);
	}
	return out;
}

/// Read an unsigned integer from a little-endian byte slice.
template <typename UInt>
[[nodiscard]] constexpr auto uint_from_le(std::span<std::uint8_t const> bytes)
    -> UInt {
	UInt out = 0;
	for (std::size_t i = 0; i < sizeof(UInt) && i < bytes.size(); ++i) {
		auto const shift = static_cast<std::uint32_t>(8U * i);
		out = static_cast<UInt>(
		    out | static_cast<UInt>(static_cast<UInt>(bytes[i]) << shift));
	}
	return out;
}

[[nodiscard]] inline auto literal_to_buffer(LiteralInstance const &lit)
    -> std::optional<std::vector<std::uint8_t>> {
	switch (lit.index()) {
		case 3: {
			auto const bytes =
			    le_bytes(static_cast<std::uint32_t>(std::get<std::int32_t>(lit)));
			return std::vector<std::uint8_t>(bytes.begin(), bytes.end());
		}
		case 4: {
			auto const bytes = le_bytes(std::get<std::uint32_t>(lit));
			return std::vector<std::uint8_t>(bytes.begin(), bytes.end());
		}
		case 5: {
			auto const bytes =
			    le_bytes(std::bit_cast<std::uint32_t>(std::get<float>(lit)));
			return std::vector<std::uint8_t>(bytes.begin(), bytes.end());
		}
		case 6: {
			auto const bytes = std::get<f16>(lit).to_le_bytes();
			return std::vector<std::uint8_t>(bytes.begin(), bytes.end());
		}
		default:
			// `bool` and the abstract types are not host-shareable
			return std::nullopt;
	}
}

[[nodiscard]] inline auto struct_to_buffer(StructInstance const &s)
    -> std::optional<std::vector<std::uint8_t>> {
	if (!s.struct_ty) {
		return std::nullopt;
	}
	std::vector<std::uint8_t> buf;
	std::size_t const n_members =
	    std::min(s.members.size(), s.struct_ty->members.size());
	for (std::size_t i = 0; i < n_members; ++i) {
		Instance const &inst = s.members[i];
		StructMemberType const &m = s.struct_ty->members[i];
		auto const len = static_cast<std::uint32_t>(buf.size());
		auto const size = m.size ? m.size : m.ty.min_size_of();
		if (!size.has_value()) {
			return std::nullopt;
		}
		std::uint32_t sz = *size;

		// handle runtime-sized arrays: they can only be the last member
		if (auto const *arr = std::get_if<ArrayInstance>(&inst);
		    arr != nullptr && arr->runtime_sized) {
			if (i + 1 != s.members.size()) {
				return std::nullopt;
			}
			sz = static_cast<std::uint32_t>(arr->n()) * sz;
		}

		auto const align = m.align ? m.align : m.ty.align_of();
		if (!align.has_value()) {
			return std::nullopt;
		}
		std::uint32_t const off = round_up(*align, len);
		for (std::uint32_t j = len; j < off; ++j) {
			buf.push_back(0);
		}

		auto bytes = inst.to_buffer();
		if (!bytes.has_value()) {
			return std::nullopt;
		}
		if (static_cast<std::size_t>(sz) > bytes->size()) {
			bytes->resize(static_cast<std::size_t>(sz), 0);
		}
		buf.insert(buf.end(), bytes->begin(), bytes->end());
	}
	return buf;
}

[[nodiscard]] inline auto array_to_buffer(ArrayInstance const &a)
    -> std::optional<std::vector<std::uint8_t>> {
	if (a.components.empty()) {
		return std::nullopt;
	}
	Type const ty = a.inner_ty();
	auto const size = ty.size_of();
	auto const align = ty.align_of();
	if (!size.has_value() || !align.has_value()) {
		return std::nullopt;
	}
	std::uint32_t const stride = round_up(*align, *size);
	std::vector<std::uint8_t> buf;
	for (auto const &c : a.components) {
		auto bytes = c.to_buffer();
		if (!bytes.has_value()) {
			return std::nullopt;
		}
		buf.insert(buf.end(), bytes->begin(), bytes->end());
		// the array stride may be larger than the element size
		for (std::uint32_t k = *size; k < stride; ++k) {
			buf.push_back(0);
		}
	}
	return buf;
}

[[nodiscard]] inline auto vec_to_buffer(VecInstance const &v)
    -> std::optional<std::vector<std::uint8_t>> {
	std::vector<std::uint8_t> buf;
	for (auto const &c : v.components) {
		auto bytes = c.to_buffer();
		if (!bytes.has_value()) {
			return std::nullopt;
		}
		buf.insert(buf.end(), bytes->begin(), bytes->end());
	}
	return buf;
}

[[nodiscard]] inline auto mat_to_buffer(MatInstance const &m)
    -> std::optional<std::vector<std::uint8_t>> {
	std::vector<std::uint8_t> buf;
	for (auto const &col : m.columns) {
		auto bytes = col.to_buffer();
		if (!bytes.has_value()) {
			return std::nullopt;
		}
		auto const align = col.ty().align_of();
		if (!align.has_value()) {
			return std::nullopt;
		}
		// each column is padded to the alignment of the column type
		auto const len = bytes->size();
		for (std::size_t k = len; k < static_cast<std::size_t>(*align); ++k) {
			bytes->push_back(0);
		}
		buf.insert(buf.end(), bytes->begin(), bytes->end());
	}
	return buf;
}

}  // namespace value_detail

inline auto LiteralInstance::to_buffer() const
    -> std::optional<std::vector<std::uint8_t>> {
	return value_detail::literal_to_buffer(*this);
}

inline auto Instance::to_buffer() const
    -> std::optional<std::vector<std::uint8_t>> {
	switch (index()) {
		case 0:
			return std::get<LiteralInstance>(*this).to_buffer();
		case 1:
			return value_detail::struct_to_buffer(std::get<StructInstance>(*this));
		case 2:
			return value_detail::array_to_buffer(std::get<ArrayInstance>(*this));
		case 3:
			return value_detail::vec_to_buffer(std::get<VecInstance>(*this));
		case 4:
			return value_detail::mat_to_buffer(std::get<MatInstance>(*this));
		case 7:
			return std::get<AtomicInstance>(*this).inner().to_buffer();
		default:
			// pointers, references and opaque instances are not host-shareable
			return std::nullopt;
	}
}

inline auto Instance::from_buffer(std::span<std::uint8_t const> buf,
                                  Type const &type) -> std::optional<Instance> {
	auto const take = [&buf](std::uint32_t offset, std::uint32_t size)
	    -> std::optional<std::span<std::uint8_t const>> {
		auto const end =
		    static_cast<std::size_t>(offset) + static_cast<std::size_t>(size);
		if (end > buf.size()) {
			return std::nullopt;
		}
		return buf.subspan(static_cast<std::size_t>(offset),
		                   static_cast<std::size_t>(size));
	};

	switch (type.kind()) {
		case TypeKind::Bool:
		case TypeKind::AbstractInt:
		case TypeKind::AbstractFloat:
			return std::nullopt;
		case TypeKind::I32: {
			auto const bytes = take(0, 4);
			if (!bytes.has_value()) {
				return std::nullopt;
			}
			return Instance{LiteralInstance::i32(static_cast<std::int32_t>(
			    value_detail::uint_from_le<std::uint32_t>(*bytes)))};
		}
		case TypeKind::U32: {
			auto const bytes = take(0, 4);
			if (!bytes.has_value()) {
				return std::nullopt;
			}
			return Instance{LiteralInstance::u32(
			    value_detail::uint_from_le<std::uint32_t>(*bytes))};
		}
		case TypeKind::F32: {
			auto const bytes = take(0, 4);
			if (!bytes.has_value()) {
				return std::nullopt;
			}
			return Instance{LiteralInstance::f32(std::bit_cast<float>(
			    value_detail::uint_from_le<std::uint32_t>(*bytes)))};
		}
		case TypeKind::F16: {
			auto const bytes = take(0, 2);
			if (!bytes.has_value()) {
				return std::nullopt;
			}
			return Instance{LiteralInstance::half(
			    f16::from_le_bytes({(*bytes)[0], (*bytes)[1]}))};
		}
		case TypeKind::Struct: {
			auto const &s = type.struct_type();
			std::uint32_t offset = 0;
			std::vector<Instance> members;
			members.reserve(s.members.size());
			for (auto const &m : s.members) {
				// runtime-sized arrays can only be the last member of a
				// struct; they consume the rest of the buffer
				if (m.ty.kind() == TypeKind::Array && !m.ty.array_size().has_value()) {
					auto const rest = buf.subspan(
					    std::min(static_cast<std::size_t>(offset), buf.size()));
					auto inst = Instance::from_buffer(rest, m.ty);
					if (!inst.has_value()) {
						return std::nullopt;
					}
					members.push_back(std::move(*inst));
					continue;
				}
				auto const size = m.size ? m.size : m.ty.size_of();
				auto const align = m.align ? m.align : m.ty.align_of();
				if (!size.has_value() || !align.has_value()) {
					return std::nullopt;
				}
				offset = round_up(*align, offset);
				auto const bytes = take(offset, *size);
				if (!bytes.has_value()) {
					return std::nullopt;
				}
				offset += *size;
				auto inst = Instance::from_buffer(*bytes, m.ty);
				if (!inst.has_value()) {
					return std::nullopt;
				}
				members.push_back(std::move(*inst));
			}
			return Instance{StructInstance{type.struct_shared(), std::move(members)}};
		}
		case TypeKind::Array: {
			Type const &elem = type.element();
			auto const size = elem.size_of();
			auto const align = elem.align_of();
			if (!size.has_value() || !align.has_value()) {
				return std::nullopt;
			}
			std::uint32_t const stride = round_up(*align, *size);
			std::uint32_t offset = 0;
			std::vector<Instance> comps;
			if (auto const n = type.array_size(); n.has_value()) {
				comps.reserve(*n);
				while (comps.size() != *n) {
					auto const bytes = take(offset, *size);
					if (!bytes.has_value()) {
						return std::nullopt;
					}
					offset += stride;
					auto inst = Instance::from_buffer(*bytes, elem);
					if (!inst.has_value()) {
						return std::nullopt;
					}
					comps.push_back(std::move(*inst));
				}
				return Instance{ArrayInstance{std::move(comps), false}};
			}
			// runtime-sized array: as many elements as fit. A zero stride
			// (an empty element type) would divide by zero.
			if (stride == 0) {
				return std::nullopt;
			}
			auto const n = static_cast<std::size_t>(buf.size()) /
			               static_cast<std::size_t>(stride);
			if (n == 0) {
				return std::nullopt;
			}
			comps.reserve(n);
			for (std::size_t i = 0; i < n; ++i) {
				auto const bytes = take(offset, *size);
				if (!bytes.has_value()) {
					return std::nullopt;
				}
				offset += stride;
				auto inst = Instance::from_buffer(*bytes, elem);
				if (!inst.has_value()) {
					return std::nullopt;
				}
				comps.push_back(std::move(*inst));
			}
			return Instance{ArrayInstance{std::move(comps), true}};
		}
		case TypeKind::Vec: {
			Type const &elem = type.element();
			auto const size = elem.size_of();
			if (!size.has_value()) {
				return std::nullopt;
			}
			std::uint32_t offset = 0;
			std::vector<Instance> comps;
			comps.reserve(type.vec_n());
			for (std::size_t i = 0; i < type.vec_n(); ++i) {
				auto const bytes = take(offset, *size);
				if (!bytes.has_value()) {
					return std::nullopt;
				}
				offset += *size;
				auto inst = Instance::from_buffer(*bytes, elem);
				if (!inst.has_value()) {
					return std::nullopt;
				}
				comps.push_back(std::move(*inst));
			}
			return Instance{VecInstance{std::move(comps)}};
		}
		case TypeKind::Mat: {
			Type const col_ty = Type::vec(type.mat_rows(), type.element());
			auto const col_size = col_ty.size_of();
			auto const col_align = col_ty.align_of();
			if (!col_size.has_value() || !col_align.has_value()) {
				return std::nullopt;
			}
			std::uint32_t const col_off = round_up(*col_align, *col_size);
			std::uint32_t offset = 0;
			std::vector<Instance> cols;
			cols.reserve(type.mat_cols());
			for (std::size_t i = 0; i < type.mat_cols(); ++i) {
				auto const bytes = take(offset, *col_size);
				if (!bytes.has_value()) {
					return std::nullopt;
				}
				offset += col_off;
				auto inst = Instance::from_buffer(*bytes, col_ty);
				if (!inst.has_value()) {
					return std::nullopt;
				}
				cols.push_back(std::move(*inst));
			}
			return Instance{MatInstance{std::move(cols)}};
		}
		case TypeKind::Atomic: {
			auto const bytes = take(0, 4);
			if (!bytes.has_value()) {
				return std::nullopt;
			}
			Type const &inner = type.element();
			if (inner.kind() == TypeKind::I32) {
				return Instance{AtomicInstance{
				    Instance{LiteralInstance::i32(static_cast<std::int32_t>(
				        value_detail::uint_from_le<std::uint32_t>(*bytes)))}}};
			}
			if (inner.kind() == TypeKind::U32) {
				return Instance{AtomicInstance{Instance{LiteralInstance::u32(
				    value_detail::uint_from_le<std::uint32_t>(*bytes))}}};
			}
			return std::nullopt;
		}
		default:
			// pointers, references, textures, samplers and unknown types are
			// not host-shareable
			return std::nullopt;
	}
}

// -----------------------
// 7. conversions (conv.rs)
// -----------------------

/// The [conversion rank] algorithm: the rank of the automatic conversion from
/// `ty1` to `ty2`, or `nullopt` if no such conversion exists.
///
/// [conversion rank]: <https://www.w3.org/TR/WGSL/#conversion-rank>
[[nodiscard]] inline auto conversion_rank(Type const &ty1, Type const &ty2)
    -> std::optional<std::uint32_t> {
	if (ty1 == ty2) {
		return 0;
	}
	// ref<AS, T, read|read_write> converts to T
	if (ty1.kind() == TypeKind::Ref && is_read(ty1.access()) &&
	    ty1.element() == ty2) {
		return 0;
	}
	if (ty1.kind() == TypeKind::AbstractInt) {
		switch (ty2.kind()) {
			case TypeKind::AbstractFloat:
				return 5;
			case TypeKind::I32:
				return 3;
			case TypeKind::U32:
				return 4;
			case TypeKind::F32:
				return 6;
			case TypeKind::F16:
				return 7;
			default:
				break;
		}
	}
	if (ty1.kind() == TypeKind::AbstractFloat) {
		switch (ty2.kind()) {
			case TypeKind::F32:
				return 1;
			case TypeKind::F16:
				return 2;
			default:
				break;
		}
	}
	if (ty1.kind() == TypeKind::Struct && ty2.kind() == TypeKind::Struct) {
		// frexp and modf
		auto const &name1 = ty1.struct_type().name;
		auto const &name2 = ty2.struct_type().name;
		if (name1.starts_with("__") && name1.ends_with("abstract")) {
			if (name2.ends_with("f32")) {
				return 1;
			}
			if (name2.ends_with("f16")) {
				return 2;
			}
		}
		return std::nullopt;
	}
	if (ty1.kind() == TypeKind::Array && ty2.kind() == TypeKind::Array &&
	    ty1.array_size() == ty2.array_size()) {
		return conversion_rank(ty1.element(), ty2.element());
	}
	if (ty1.kind() == TypeKind::Vec && ty2.kind() == TypeKind::Vec &&
	    ty1.vec_n() == ty2.vec_n()) {
		return conversion_rank(ty1.element(), ty2.element());
	}
	if (ty1.kind() == TypeKind::Mat && ty2.kind() == TypeKind::Mat &&
	    ty1.mat_cols() == ty2.mat_cols() && ty1.mat_rows() == ty2.mat_rows()) {
		return conversion_rank(ty1.element(), ty2.element());
	}
	return std::nullopt;
}

/// The common type of `ty1` and `ty2`: `ty2` when `ty1` converts to it,
/// otherwise `ty1` when `ty2` converts to it (Rust's `convert_ty`, which
/// returns one of its arguments; the port copies it).
[[nodiscard]] inline auto convert_ty(Type const &ty1, Type const &ty2)
    -> std::optional<Type> {
	if (conversion_rank(ty1, ty2).has_value()) {
		return ty2;
	}
	// the arguments are intentionally swapped here: `ty2` converts to `ty1`
	// NOLINTNEXTLINE(readability-suspicious-call-argument)
	if (conversion_rank(ty2, ty1).has_value()) {
		return ty1;
	}
	return std::nullopt;
}

/// The type that all `tys` can be automatically converted to (Rust's
/// `convert_all_ty`).
[[nodiscard]] inline auto convert_all_ty(std::span<Type const> tys)
    -> std::optional<Type> {
	if (tys.empty()) {
		return std::nullopt;
	}
	std::optional<Type> acc = tys.front();
	for (std::size_t i = 1; i < tys.size() && acc.has_value(); ++i) {
		acc = convert_ty(*acc, tys[i]);
	}
	return acc;
}

// -- Type conversions --

inline auto Type::is_convertible_to(Type const &ty) const -> bool {
	return conversion_rank(*this, ty).has_value();
}

inline auto Type::convert_to(Type const &ty) const -> std::optional<Type> {
	if (!is_convertible_to(ty)) {
		return std::nullopt;
	}
	return ty;
}

inline auto Type::convert_inner_to(Type const &ty) const
    -> std::optional<Type> {
	switch (kind_) {
		case TypeKind::Array: {
			auto const inner = element_->convert_to(ty);
			if (!inner.has_value()) {
				return std::nullopt;
			}
			return Type::array(*inner, array_size_);
		}
		case TypeKind::Vec: {
			auto const inner = element_->convert_to(ty);
			if (!inner.has_value()) {
				return std::nullopt;
			}
			return Type::vec(vec_n(), *inner);
		}
		case TypeKind::Mat: {
			auto const inner = element_->convert_to(ty);
			if (!inner.has_value()) {
				return std::nullopt;
			}
			return Type::mat(mat_cols(), mat_rows(), *inner);
		}
		case TypeKind::Atomic:
		case TypeKind::Ptr:
			return (*this == ty) ? std::optional<Type>{ty} : std::nullopt;
		default:
			// for types that don't have an inner ty
			return convert_to(ty);
	}
}

inline auto Type::concretize() const -> Type {
	switch (kind_) {
		case TypeKind::AbstractInt:
			return Type::i32();
		case TypeKind::AbstractFloat:
			return Type::f32();
		case TypeKind::Array:
			return Type::array(element_->concretize(), array_size_);
		case TypeKind::Vec:
			return Type::vec(vec_n(), element_->concretize());
		case TypeKind::Mat:
			if (is_abstract()) {
				return Type::mat(mat_cols(), mat_rows(), Type::f32());
			}
			return *this;
		default:
			return *this;
	}
}

inline auto Type::loaded() const -> Type {
	if (kind_ == TypeKind::Ref) {
		return element_->loaded();
	}
	return *this;
}

// -- LiteralInstance conversions --

/// Convert a literal to `ty`, applying the automatic conversion rules and the
/// representability checks; `nullopt` when the value is not representable in
/// `ty` (Rust's `LiteralInstance::convert_to`).
inline auto LiteralInstance::convert_to(Type const &ty) const
    -> std::optional<LiteralInstance> {
	if (ty == this->ty()) {
		return *this;
	}

	std::optional<LiteralInstance> out;
	switch (index()) {
		case 1: {  // AbstractInt
			auto const n = std::get<std::int64_t>(*this);
			switch (ty.kind()) {
				case TypeKind::AbstractFloat:
					out = abstract_float(static_cast<double>(n));
					break;
				case TypeKind::I32:
					if (n >= static_cast<std::int64_t>(
					             std::numeric_limits<std::int32_t>::min()) &&
					    n <= static_cast<std::int64_t>(
					             std::numeric_limits<std::int32_t>::max())) {
						out = i32(static_cast<std::int32_t>(n));
					}
					break;
				case TypeKind::U32:
					if (n >= 0 &&
					    static_cast<std::uint64_t>(n) <=
					        std::uint64_t{std::numeric_limits<std::uint32_t>::max()}) {
						out = u32(static_cast<std::uint32_t>(n));
					}
					break;
				case TypeKind::F32:
					out = f32(static_cast<float>(n));
					break;
				case TypeKind::F16: {
					auto const h = f16::from_i64(n);
					if (h.has_value()) {
						out = half(*h);
					}
					break;
				}
				default:
					break;
			}
			break;
		}
		case 2: {  // AbstractFloat
			auto const n = std::get<double>(*this);
			switch (ty.kind()) {
				case TypeKind::F32:
					out = f32(static_cast<float>(n));
					break;
				case TypeKind::F16:
					out = half(f16::from_f64(n));
					break;
				default:
					break;
			}
			break;
		}
		default:
			break;
	}
	if (!out.has_value() || !out->is_finite()) {
		return std::nullopt;
	}
	return out;
}

inline auto LiteralInstance::is_convertible_to(Type const &ty) const -> bool {
	return conversion_rank(this->ty(), ty).has_value();
}

namespace value_detail {

[[nodiscard]] inline auto struct_convert_to(StructInstance const &inst,
                                            Type const &ty)
    -> std::optional<StructInstance>;
[[nodiscard]] inline auto array_convert_to(ArrayInstance const &inst,
                                           Type const &ty)
    -> std::optional<ArrayInstance>;
[[nodiscard]] inline auto array_convert_inner_to(ArrayInstance const &inst,
                                                 Type const &ty)
    -> std::optional<ArrayInstance>;
[[nodiscard]] inline auto vec_convert_to(VecInstance const &inst,
                                         Type const &ty)
    -> std::optional<VecInstance>;
[[nodiscard]] inline auto vec_convert_inner_to(VecInstance const &inst,
                                               Type const &ty)
    -> std::optional<VecInstance>;
[[nodiscard]] inline auto mat_convert_to(MatInstance const &inst,
                                         Type const &ty)
    -> std::optional<MatInstance>;
[[nodiscard]] inline auto mat_convert_inner_to(MatInstance const &inst,
                                               Type const &ty)
    -> std::optional<MatInstance>;

}  // namespace value_detail

// -- Instance conversions --

inline auto Instance::is_convertible_to(Type const &ty) const -> bool {
	return this->ty().is_convertible_to(ty);
}

inline auto Instance::loaded() const -> std::expected<Instance, Error> {
	Instance current = *this;
	while (auto const *ref = std::get_if<RefInstance>(&current)) {
		auto const value = ref->read();
		if (!value.has_value()) {
			return std::unexpected(value.error());
		}
		current = **value;
	}
	return current;
}

inline auto Instance::convert_to(Type const &ty) const
    -> std::optional<Instance> {
	if (this->ty() == ty) {
		return *this;
	}
	switch (index()) {
		case 0: {
			auto const converted = std::get<LiteralInstance>(*this).convert_to(ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 1: {
			auto const converted =
			    value_detail::struct_convert_to(std::get<StructInstance>(*this), ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 2: {
			auto const converted =
			    value_detail::array_convert_to(std::get<ArrayInstance>(*this), ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 3: {
			auto const converted =
			    value_detail::vec_convert_to(std::get<VecInstance>(*this), ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 4: {
			auto const converted =
			    value_detail::mat_convert_to(std::get<MatInstance>(*this), ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 6: {
			// this is the "load rule" (it is also performed by `eval_value`)
			auto const value = std::get<RefInstance>(*this).read();
			if (!value.has_value()) {
				return std::nullopt;
			}
			return (*value)->convert_to(ty);
		}
		default:
			// pointers, atomics and opaque instances do not convert
			return std::nullopt;
	}
}

inline auto Instance::convert_inner_to(Type const &ty) const
    -> std::optional<Instance> {
	switch (index()) {
		case 0: {
			auto const converted =
			    std::get<LiteralInstance>(*this).convert_inner_to(ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 1:
			// structs have no inner type
			return std::nullopt;
		case 2: {
			auto const converted = value_detail::array_convert_inner_to(
			    std::get<ArrayInstance>(*this), ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 3: {
			auto const converted =
			    value_detail::vec_convert_inner_to(std::get<VecInstance>(*this), ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 4: {
			auto const converted =
			    value_detail::mat_convert_inner_to(std::get<MatInstance>(*this), ty);
			if (!converted.has_value()) {
				return std::nullopt;
			}
			return Instance{*converted};
		}
		case 6: {
			auto const value = std::get<RefInstance>(*this).read();
			if (!value.has_value()) {
				return std::nullopt;
			}
			return (*value)->convert_inner_to(ty);
		}
		default:
			return std::nullopt;
	}
}

namespace value_detail {

inline auto struct_convert_to(StructInstance const &inst, Type const &ty)
    -> std::optional<StructInstance> {
	if (inst.ty() == ty) {
		return inst;
	}
	if (ty.kind() != TypeKind::Struct || !inst.struct_ty) {
		return std::nullopt;
	}
	StructType const &s1 = inst.struct_type();
	StructType const &s2 = ty.struct_type();
	if (!s1.name.starts_with("__") || !s2.name.starts_with("__")) {
		return std::nullopt;
	}
	// this is a struct type conversion of built-in types:
	// __frexp_result_* or __modf_result_*
	// (we assume that s2 is a variant of s1)
	Type target = Type::unknown();
	if (s2.name.ends_with("f32")) {
		target = Type::f32();
	} else if (s2.name.ends_with("f16")) {
		target = Type::half();
	}
	if (target.is_unknown()) {
		return std::nullopt;
	}
	std::vector<Instance> members;
	members.reserve(inst.members.size());
	for (auto const &member : inst.members) {
		auto const converted = member.convert_inner_to(target);
		if (!converted.has_value()) {
			return std::nullopt;
		}
		members.push_back(*converted);
	}
	return StructInstance{ty.struct_shared(), std::move(members)};
}

inline auto array_convert_to(ArrayInstance const &inst, Type const &ty)
    -> std::optional<ArrayInstance> {
	if (ty.kind() != TypeKind::Array) {
		return std::nullopt;
	}
	if (auto const n = ty.array_size(); n.has_value() && *n != inst.n()) {
		return std::nullopt;
	}
	return array_convert_inner_to(inst, ty.element());
}

inline auto array_convert_inner_to(ArrayInstance const &inst, Type const &ty)
    -> std::optional<ArrayInstance> {
	std::vector<Instance> components;
	components.reserve(inst.components.size());
	for (auto const &c : inst.components) {
		auto const converted = c.convert_to(ty);
		if (!converted.has_value()) {
			return std::nullopt;
		}
		components.push_back(*converted);
	}
	return ArrayInstance{std::move(components), inst.runtime_sized};
}

inline auto vec_convert_to(VecInstance const &inst, Type const &ty)
    -> std::optional<VecInstance> {
	if (ty.kind() != TypeKind::Vec || ty.vec_n() != inst.n()) {
		return std::nullopt;
	}
	return vec_convert_inner_to(inst, ty.element());
}

inline auto vec_convert_inner_to(VecInstance const &inst, Type const &ty)
    -> std::optional<VecInstance> {
	std::vector<Instance> components;
	components.reserve(inst.components.size());
	for (auto const &c : inst.components) {
		auto const converted = c.convert_to(ty);
		if (!converted.has_value()) {
			return std::nullopt;
		}
		components.push_back(*converted);
	}
	return VecInstance{std::move(components)};
}

inline auto mat_convert_to(MatInstance const &inst, Type const &ty)
    -> std::optional<MatInstance> {
	if (ty.kind() != TypeKind::Mat || ty.mat_cols() != inst.c() ||
	    ty.mat_rows() != inst.r()) {
		return std::nullopt;
	}
	return mat_convert_inner_to(inst, ty.element());
}

inline auto mat_convert_inner_to(MatInstance const &inst, Type const &ty)
    -> std::optional<MatInstance> {
	std::vector<Instance> columns;
	columns.reserve(inst.columns.size());
	for (auto const &col : inst.columns) {
		auto const *v = std::get_if<VecInstance>(&col);
		if (v == nullptr) {
			return std::nullopt;
		}
		auto const converted = vec_convert_inner_to(*v, ty);
		if (!converted.has_value()) {
			return std::nullopt;
		}
		columns.emplace_back(*converted);
	}
	return MatInstance{std::move(columns)};
}

}  // namespace value_detail

// -- generic conversion helpers (the Rust `Convert` trait) --

/// The Rust `Ty` trait: types with a WGSL type and an inner type.
template <typename T>
concept Ty = requires(T const &v) {
	{ v.ty() } -> std::same_as<Type>;
	{ v.inner_ty() } -> std::same_as<Type>;
};

/// The Rust `Convert` trait: values that convert to another type.
template <typename T>
concept Convert = Ty<T> && requires(T const &v, Type const &ty) {
	{ v.convert_to(ty) } -> std::same_as<std::optional<T>>;
	{ v.convert_inner_to(ty) } -> std::same_as<std::optional<T>>;
};

/// Performs overload resolution when two instances of `T` are involved: both
/// are converted to their common type.
template <Convert T>
[[nodiscard]] inline auto convert(T const &i1, T const &i2)
    -> std::optional<std::pair<T, T>> {
	auto const ty = convert_ty(i1.ty(), i2.ty());
	if (!ty.has_value()) {
		return std::nullopt;
	}
	auto const c1 = i1.convert_to(*ty);
	auto const c2 = i2.convert_to(*ty);
	if (!c1.has_value() || !c2.has_value()) {
		return std::nullopt;
	}
	return std::make_pair(*c1, *c2);
}

/// Like [`convert`], but converts the *inner* types (e.g. `array<u32>` and
/// `array<f32>` become `array<f32>`).
template <Convert T1, Convert T2>
[[nodiscard]] inline auto convert_inner(T1 const &i1, T2 const &i2)
    -> std::optional<std::pair<T1, T2>> {
	auto const ty = convert_ty(i1.inner_ty(), i2.inner_ty());
	if (!ty.has_value()) {
		return std::nullopt;
	}
	auto const c1 = i1.convert_inner_to(*ty);
	auto const c2 = i2.convert_inner_to(*ty);
	if (!c1.has_value() || !c2.has_value()) {
		return std::nullopt;
	}
	return std::make_pair(*c1, *c2);
}

/// Convert all instances to their common type.
template <Convert T>
[[nodiscard]] inline auto convert_all(std::span<T const> insts)
    -> std::optional<std::vector<T>> {
	std::vector<Type> tys;
	tys.reserve(insts.size());
	for (auto const &inst : insts) {
		tys.push_back(inst.ty());
	}
	auto const ty = convert_all_ty(tys);
	if (!ty.has_value()) {
		return std::nullopt;
	}
	return convert_all_to(insts, *ty);
}

/// Convert all instances to `ty`.
template <Convert T>
[[nodiscard]] inline auto convert_all_to(std::span<T const> insts,
                                         Type const &ty)
    -> std::optional<std::vector<T>> {
	std::vector<T> out;
	out.reserve(insts.size());
	for (auto const &inst : insts) {
		auto const converted = inst.convert_to(ty);
		if (!converted.has_value()) {
			return std::nullopt;
		}
		out.push_back(*converted);
	}
	return out;
}

/// Convert all instances by changing their inner type to `ty`.
template <Convert T>
[[nodiscard]] inline auto convert_all_inner_to(std::span<T const> insts,
                                               Type const &ty)
    -> std::optional<std::vector<T>> {
	std::vector<T> out;
	out.reserve(insts.size());
	for (auto const &inst : insts) {
		auto const converted = inst.convert_inner_to(ty);
		if (!converted.has_value()) {
			return std::nullopt;
		}
		out.push_back(*converted);
	}
	return out;
}

// -----------------------
// 8. zero values (builtin/ctor.rs, ZERO VALUES)
// -----------------------
// reference: <https://www.w3.org/TR/WGSL/#zero-value>

inline auto LiteralInstance::zero_value(Type const &ty)
    -> std::expected<LiteralInstance, Error> {
	switch (ty.kind()) {
		case TypeKind::Bool:
			return boolean(false);
		case TypeKind::AbstractInt:
			return abstract_int(0);
		case TypeKind::AbstractFloat:
			return abstract_float(0.0);
		case TypeKind::I32:
			return i32(0);
		case TypeKind::U32:
			return u32(0);
		case TypeKind::F32:
			return f32(0.0F);
		case TypeKind::F16:
			return half(f16::zero());
		default:
			return std::unexpected(error_not_scalar(ty));
	}
}

namespace value_detail {

[[nodiscard]] inline auto struct_zero_value(
    std::shared_ptr<StructType const> const &ty,
    bool storable) -> std::expected<StructInstance, Error>;
[[nodiscard]] inline auto array_zero_value(Type const &ty,
                                           std::size_t n,
                                           bool storable)
    -> std::expected<ArrayInstance, Error>;

}  // namespace value_detail

inline auto Instance::zero_value(Type const &ty)
    -> std::expected<Instance, Error> {
	switch (ty.kind()) {
		case TypeKind::Bool:
		case TypeKind::AbstractInt:
		case TypeKind::AbstractFloat:
		case TypeKind::I32:
		case TypeKind::U32:
		case TypeKind::F32:
		case TypeKind::F16: {
			auto const value = LiteralInstance::zero_value(ty);
			if (!value.has_value()) {
				return std::unexpected(value.error());
			}
			return Instance{*value};
		}
		case TypeKind::Struct: {
			auto const value =
			    value_detail::struct_zero_value(ty.struct_shared(), false);
			if (!value.has_value()) {
				return std::unexpected(value.error());
			}
			return Instance{*value};
		}
		case TypeKind::Array: {
			auto const n = ty.array_size();
			if (!n.has_value()) {
				return std::unexpected(error_not_constructible(ty));
			}
			auto const value =
			    value_detail::array_zero_value(ty.element(), *n, false);
			if (!value.has_value()) {
				return std::unexpected(value.error());
			}
			return Instance{*value};
		}
		case TypeKind::Vec: {
			auto const zero = LiteralInstance::zero_value(ty.element());
			if (!zero.has_value()) {
				return std::unexpected(zero.error());
			}
			std::vector<Instance> comps(ty.vec_n(), Instance{*zero});
			return Instance{VecInstance{std::move(comps)}};
		}
		case TypeKind::Mat: {
			auto const zero = LiteralInstance::zero_value(ty.element());
			if (!zero.has_value()) {
				return std::unexpected(zero.error());
			}
			std::vector<Instance> const row(ty.mat_rows(), Instance{*zero});
			Instance const col = Instance{VecInstance{row}};
			std::vector<Instance> cols(ty.mat_cols(), col);
			return Instance{MatInstance{std::move(cols)}};
		}
		default:
			return std::unexpected(error_not_constructible(ty));
	}
}

inline auto Instance::storable_zero_value(Type const &ty)
    -> std::expected<Instance, Error> {
	switch (ty.kind()) {
		case TypeKind::Struct: {
			auto const value =
			    value_detail::struct_zero_value(ty.struct_shared(), true);
			if (!value.has_value()) {
				return std::unexpected(value.error());
			}
			return Instance{*value};
		}
		case TypeKind::Array: {
			auto const n = ty.array_size();
			if (!n.has_value()) {
				return std::unexpected(error_not_constructible(ty));
			}
			auto const value = value_detail::array_zero_value(ty.element(), *n, true);
			if (!value.has_value()) {
				return std::unexpected(value.error());
			}
			return Instance{*value};
		}
		case TypeKind::Atomic: {
			auto const zero = Instance::zero_value(ty.element());
			if (!zero.has_value()) {
				return std::unexpected(zero.error());
			}
			return Instance{AtomicInstance{*zero}};
		}
		default:
			return zero_value(ty);
	}
}

namespace value_detail {

inline auto struct_zero_value(std::shared_ptr<StructType const> const &ty,
                              bool storable)
    -> std::expected<StructInstance, Error> {
	if (!ty) {
		return std::unexpected(Error{
		    .kind = ErrorKind::Eval,
		    .message = "zero value of an empty struct "
		               "type",
		});
	}
	std::vector<Instance> members;
	members.reserve(ty->members.size());
	for (auto const &m : ty->members) {
		auto const value = storable ? Instance::storable_zero_value(m.ty)
		                            : Instance::zero_value(m.ty);
		if (!value.has_value()) {
			return std::unexpected(value.error());
		}
		members.push_back(*value);
	}
	return StructInstance{ty, std::move(members)};
}

inline auto array_zero_value(Type const &ty, std::size_t n, bool storable)
    -> std::expected<ArrayInstance, Error> {
	if (n == 0) {
		// arrays must not be empty (Rust panics in `ArrayInstance::new`)
		return std::unexpected(error_not_constructible(Type::array(ty, n)));
	}
	auto const zero =
	    storable ? Instance::storable_zero_value(ty) : Instance::zero_value(ty);
	if (!zero.has_value()) {
		return std::unexpected(zero.error());
	}
	std::vector<Instance> comps(n, *zero);
	return ArrayInstance{std::move(comps), false};
}

}  // namespace value_detail

// -----------------------
// 9. Display (display.rs)
// -----------------------

inline auto operator<<(std::ostream &os, SampledType v) -> std::ostream & {
	switch (v) {
		case SampledType::I32:
			return os << "i32";
		case SampledType::U32:
			return os << "u32";
		case SampledType::F32:
			return os << "f32";
	}
	return os;
}

inline auto operator<<(std::ostream &os, TexelFormat v) -> std::ostream & {
	switch (v) {
		case TexelFormat::Rgba8Unorm:
			return os << "rgba8unorm";
		case TexelFormat::Rgba8Snorm:
			return os << "rgba8snorm";
		case TexelFormat::Rgba8Uint:
			return os << "rgba8uint";
		case TexelFormat::Rgba8Sint:
			return os << "rgba8sint";
		case TexelFormat::Rgba16Uint:
			return os << "rgba16uint";
		case TexelFormat::Rgba16Sint:
			return os << "rgba16sint";
		case TexelFormat::Rgba16Float:
			return os << "rgba16float";
		case TexelFormat::R32Uint:
			return os << "r32uint";
		case TexelFormat::R32Sint:
			return os << "r32sint";
		case TexelFormat::R32Float:
			return os << "r32float";
		case TexelFormat::Rg32Uint:
			return os << "rg32uint";
		case TexelFormat::Rg32Sint:
			return os << "rg32sint";
		case TexelFormat::Rg32Float:
			return os << "rg32float";
		case TexelFormat::Rgba32Uint:
			return os << "rgba32uint";
		case TexelFormat::Rgba32Sint:
			return os << "rgba32sint";
		case TexelFormat::Rgba32Float:
			return os << "rgba32float";
		case TexelFormat::Bgra8Unorm:
			return os << "bgra8unorm";
	}
	return os;
}

inline auto operator<<(std::ostream &os, SamplerType v) -> std::ostream & {
	switch (v) {
		case SamplerType::Sampler:
			return os << "sampler";
		case SamplerType::SamplerComparison:
			return os << "sampler_comparison";
	}
	return os;
}

inline auto operator<<(std::ostream &os, TextureType const &v)
    -> std::ostream & {
	switch (v.kind) {
		case TextureKind::Sampled1D:
			return os << "texture_1d<" << v.sampled << ">";
		case TextureKind::Sampled2D:
			return os << "texture_2d<" << v.sampled << ">";
		case TextureKind::Sampled2DArray:
			return os << "texture_2d_array<" << v.sampled << ">";
		case TextureKind::Sampled3D:
			return os << "texture_3d<" << v.sampled << ">";
		case TextureKind::SampledCube:
			return os << "texture_cube<" << v.sampled << ">";
		case TextureKind::SampledCubeArray:
			return os << "texture_cube_array<" << v.sampled << ">";
		case TextureKind::Multisampled2D:
			return os << "texture_multisampled_2d<" << v.sampled << ">";
		case TextureKind::DepthMultisampled2D:
			return os << "texture_depth_multisampled_2d";
		case TextureKind::External:
			return os << "texture_external<>";
		case TextureKind::Storage1D:
			return os << "texture_storage_1d<" << v.format << ", " << v.access << ">";
		case TextureKind::Storage2D:
			return os << "texture_storage_2d<" << v.format << ", " << v.access << ">";
		case TextureKind::Storage2DArray:
			return os << "texture_storage_2d_array<" << v.format << ", " << v.access
			          << ">";
		case TextureKind::Storage3D:
			return os << "texture_storage_3d<" << v.format << ", " << v.access << ">";
		case TextureKind::Depth2D:
			return os << "texture_depth_2d";
		case TextureKind::Depth2DArray:
			return os << "texture_depth_2d_array";
		case TextureKind::DepthCube:
			return os << "texture_depth_cube";
		case TextureKind::DepthCubeArray:
			return os << "texture_depth_cube_array";
	}
	return os;
}

/// `Display` of an `f16` (the `half` crate formats it as its `f32` value).
inline auto operator<<(std::ostream &os, f16 v) -> std::ostream & {
	return os << rust_float_display(v.to_f32());
}

/// `Display` of a type: the WGSL spelling (`AbstractInt`/`AbstractFloat` keep
/// their Rust spelling, like wgsl-types' `Display`).
inline auto operator<<(std::ostream &os, Type const &v) -> std::ostream & {
	switch (v.kind()) {
		case TypeKind::Bool:
			return os << "bool";
		case TypeKind::AbstractInt:
			return os << "AbstractInt";
		case TypeKind::AbstractFloat:
			return os << "AbstractFloat";
		case TypeKind::I32:
			return os << "i32";
		case TypeKind::U32:
			return os << "u32";
		case TypeKind::F32:
			return os << "f32";
		case TypeKind::F16:
			return os << "f16";
		case TypeKind::Struct:
			return os << v.struct_type().name;
		case TypeKind::Array:
			if (auto const n = v.array_size(); n.has_value()) {
				return os << "array<" << v.element() << ", " << *n << ">";
			}
			return os << "array<" << v.element() << ">";
		case TypeKind::Vec:
			return os << "vec" << v.vec_n() << "<" << v.element() << ">";
		case TypeKind::Mat:
			return os << "mat" << v.mat_cols() << "x" << v.mat_rows() << "<"
			          << v.element() << ">";
		case TypeKind::Atomic:
			return os << "atomic<" << v.element() << ">";
		case TypeKind::Ptr:
			return os << "ptr<" << v.space() << ", " << v.element() << ", "
			          << v.access() << ">";
		case TypeKind::Ref:
			return os << "ref<" << v.space() << ", " << v.element() << ", "
			          << v.access() << ">";
		case TypeKind::Texture:
			return os << v.texture_type();
		case TypeKind::Sampler:
			return os << v.sampler_type();
		case TypeKind::Unknown:
			return os << "unknown";
	}
	return os;
}

/// The WGSL struct-member spelling (`name: ty`, with `@size`/`@align`
/// attributes). Not part of wgsl-types' `Display` impls; provided for
/// debugging and test output.
inline auto operator<<(std::ostream &os, StructMemberType const &v)
    -> std::ostream & {
	if (v.size.has_value()) {
		os << "@size(" << *v.size << ") ";
	}
	if (v.align.has_value()) {
		os << "@align(" << *v.align << ") ";
	}
	return os << v.name << ": " << v.ty;
}

/// The WGSL struct spelling (`struct Name { a: f32, b: vec3<f32> }`). Not part
/// of wgsl-types' `Display` impls; provided for debugging and test output.
inline auto operator<<(std::ostream &os, StructType const &v)
    -> std::ostream & {
	os << "struct " << v.name << " {";
	for (std::size_t i = 0; i < v.members.size(); ++i) {
		if (i > 0) {
			os << ", ";
		}
		os << v.members[i];
	}
	return os << "}";
}

inline auto operator<<(std::ostream &os, MemView const &v) -> std::ostream & {
	if (v.is_whole()) {
		return os;
	}
	if (v.kind() == MemView::Kind::Member) {
		os << ":" << v.member_name();
	} else {
		os << ":" << v.index_value();
	}
	if (v.rest() != nullptr) {
		return os << *v.rest();
	}
	return os;
}

inline auto operator<<(std::ostream &os, LiteralInstance const &v)
    -> std::ostream & {
	switch (v.index()) {
		case 0:
			return os << (std::get<bool>(v) ? "true" : "false");
		case 1:
			return os << std::get<std::int64_t>(v);
		case 2:
			// using the Debug formatter to print the trailing `.0` of floats
			// that represent integers, like Rust's `{lit:?}`
			return os << rust_float_debug(std::get<double>(v));
		case 3:
			return os << std::get<std::int32_t>(v) << "i";
		case 4:
			return os << std::get<std::uint32_t>(v) << "u";
		case 5:
			return os << rust_float_display(std::get<float>(v)) << "f";
		default:
			return os << std::get<f16>(v) << "h";
	}
}

namespace value_detail {

/// Stream an instance that a reference points at; a reference that cannot be
/// read prints a placeholder instead of throwing (Rust panics).
[[nodiscard]] inline auto referenced_instance(RefInstance const &ref)
    -> std::string {
	auto const value = ref.read();
	if (!value.has_value()) {
		return "<invalid reference>";
	}
	return to_string(**value);
}

template <typename Inst>
[[nodiscard]] inline auto join_instances(Inst const &inst, std::string_view sep)
    -> std::string {
	std::string out;
	bool first = true;
	for (auto const &c : inst) {
		if (!first) {
			out += sep;
		}
		first = false;
		out += to_string(c);
	}
	return out;
}

}  // namespace value_detail

inline auto operator<<(std::ostream &os, StructInstance const &v)
    -> std::ostream & {
	return os << v.struct_type().name << "("
	          << value_detail::join_instances(v.members, ", ") << ")";
}

inline auto operator<<(std::ostream &os, ArrayInstance const &v)
    -> std::ostream & {
	return os << "array(" << value_detail::join_instances(v.components, ", ")
	          << ")";
}

inline auto operator<<(std::ostream &os, VecInstance const &v)
    -> std::ostream & {
	return os << "vec" << v.n() << "("
	          << value_detail::join_instances(v.components, ", ") << ")";
}

inline auto operator<<(std::ostream &os, MatInstance const &v)
    -> std::ostream & {
	return os << "mat" << v.c() << "x" << v.r() << "("
	          << value_detail::join_instances(v.columns, ", ") << ")";
}

inline auto operator<<(std::ostream &os, PtrInstance const &v)
    -> std::ostream & {
	return os << "ptr<" << v.ptr.space << ", " << v.ptr.ty << ", " << v.ptr.access
	          << ">(" << value_detail::referenced_instance(v.ptr) << ")";
}

inline auto operator<<(std::ostream &os, RefInstance const &v)
    -> std::ostream & {
	return os << "ref<" << v.space << ", " << v.ty << ", " << v.access << ">("
	          << value_detail::referenced_instance(v) << ")";
}

inline auto operator<<(std::ostream &os, AtomicInstance const &v)
    -> std::ostream & {
	return os << "atomic<" << v.inner_ty() << ">(" << v.inner() << ")";
}

inline auto operator<<(std::ostream &os, OpaqueInstance const &v)
    -> std::ostream & {
	return os << "__opaque<" << v.type << ">";
}

inline auto operator<<(std::ostream &os, Instance const &v) -> std::ostream & {
	switch (v.index()) {
		case 0:
			return os << std::get<LiteralInstance>(v);
		case 1:
			return os << std::get<StructInstance>(v);
		case 2:
			return os << std::get<ArrayInstance>(v);
		case 3:
			return os << std::get<VecInstance>(v);
		case 4:
			return os << std::get<MatInstance>(v);
		case 5:
			return os << std::get<PtrInstance>(v);
		case 6:
			return os << std::get<RefInstance>(v);
		case 7:
			return os << std::get<AtomicInstance>(v);
		default:
			return os << std::get<OpaqueInstance>(v);
	}
}

}  // namespace wesl
