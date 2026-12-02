// WESL compilation options.
// Ported from wesl-rs crates/wesl/src/frontend.rs (CompileOptions,
// StrippingOptions, ManglerKind) and crates/wesl/src/pass/condcomp.rs
// (Feature, Features).
#pragma once

#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace wesl {

/// Declaration name mangling scheme (`ManglerKind` in frontend.rs).
enum class ManglerKind {
	/// Escaped path mangler: `foo_bar::item -> _1foo_bar_item`.
	Escape,
	/// Hash mangler: `foo::bar::item -> item_1985638328947`.
	Hash,
	/// Valid identifiers with unicode "confusables":
	/// `foo::bar<baz, moo> -> foo::barᐸbazˏmooᐳ`.
	Unicode,
	/// Disable mangling (warning: breaks shaders on name conflicts!).
	None,
};

/// Tag for `StrippingOptions`: keep everything reachable from the main
/// module entrypoints, const_asserts and pipeline-overridable constants.
struct KeepPipelineVisible { };

/// Tag for `StrippingOptions`: keep everything reachable from any of the
/// main module declarations.
struct KeepMainModule { };

/// Dead-code-elimination ("stripping") configuration.
/// `Keep(vector<string>)` keeps only the listed main-module declarations
/// and their dependencies.
using StrippingOptions =
    std::variant<KeepPipelineVisible, KeepMainModule, std::vector<std::string>>;

/// Behavior for a conditional-translation feature flag (`Feature` in
/// pass/condcomp.rs).
enum class Feature {
	Enable,
	/// Default: unspecified flags are disabled.
	Disable,
	/// Leave the feature flag as-is (useful for incremental compilation).
	Keep,
	/// Unspecified feature flags trigger an `UnexpectedFeatureFlag` error.
	Error,
};

/// Conditional-translation feature flags (`Features` in pass/condcomp.rs).
///
/// Flags present in `flags` use their own [`Feature`] value; flags not
/// present are treated according to `default` (which itself defaults to
/// `Feature::Disable`).
struct Features {
	/// Rust calls this field `default`; renamed because `default` is a C++
	/// keyword. Unspecified flags are treated according to this value.
	Feature default_feature = Feature::Disable;
	std::map<std::string, Feature> flags;

	/// Insert or set a feature flag (mirrors the Rust `Features::set`).
	void set(std::string const &name, Feature value) { flags[name] = value; }
};

/// Compilation options used by the WESL compiler (`CompileOptions` in
/// frontend.rs:33-155).
///
/// Default-constructed options match the Rust `Default` impl.
struct CompileOptions {
	/// Toggle WESL imports. If disabled, import statements and inline paths
	/// are silently removed.
	bool imports = true;
	/// Toggle WESL conditional translation (see `features`).
	bool condcomp = true;
	/// Toggle WESL visibility. If disabled, `public`/`private` are ignored and
	/// all declarations are treated as public.
	bool visibility = true;
	/// Toggle (experimental) generics.
	bool generics = false;
	/// Enable lowering/polyfills.
	bool lower = false;
	/// Enable validation of individual WESL modules and of the final output.
	bool validate = true;
	/// Enable sourcemapping (better error diagnostics).
	bool sourcemap = true;
	/// Mangle declarations in the main module (off by default).
	bool mangle_main = false;
	/// Stripping (dead code elimination); `KeepPipelineVisible` by default,
	/// `std::nullopt` disables stripping entirely.
	std::optional<StrippingOptions> strip = KeepPipelineVisible{};
	/// Declaration name mangling scheme.
	ManglerKind mangler = ManglerKind::Escape;
	/// Conditional-translation feature flags (no effect if `condcomp` is off).
	Features features;
	/// Literal constants in the `constants` virtual module.
	std::map<std::string, std::string> constants;
};

}  // namespace wesl
