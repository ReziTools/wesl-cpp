// Link pass, visibility stripping and validation.
// Ported from wesl-rs crates/wesl/src/pass/{link.rs, visibility.rs,
// validate.rs} and crates/wesl/src/util.rs (entry_points).
#pragma once

#include <algorithm>
#include <expected>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "wesl/display.hpp"     // for to_string (directive dedup)
#include "wesl/error.hpp"       // for Diagnostic, ValidateError
#include "wesl/pass_usage.hpp"  // canonical Module, UsedItems and the detail::
                                // syntax helpers (global_decl_ident,
                                // is_const_assert, entry_points, ...)
#include "wesl/resolver.hpp"    // for ModulePathLess
#include "wesl/syntax.hpp"      // for the syntax tree

namespace wesl {

// -----------------------
// Small syntax helpers (syntax_impl.rs: attributes(), ...)
// -----------------------
//
// `Module`, `UsedItems`, `decl_ident`, `is_const_assert` and `entry_points`
// are defined canonically in wesl/pass_usage.hpp (included above); the
// equivalents there are `detail::global_decl_ident`, `detail::is_const_assert`
// and `detail::entry_points`.

/// The attributes of a global declaration (empty for `Void`).
[[nodiscard]] inline auto decl_attributes(GlobalDeclaration const &decl)
    -> Attributes const & {
	static Attributes const empty{};
	return std::visit(
	    [](auto const &d) -> Attributes const & {
		    if constexpr (requires { d.attributes; }) {
			    return d.attributes;
		    } else {
			    return empty;
		    }
	    },
	    decl);
}

/// Whether any of the attributes is a conditional-compilation attribute
/// (`@if` / `@elif` / `@else`).
[[nodiscard]] inline auto has_condcomp_attribute(Attributes const &attrs)
    -> bool {
	return std::any_of(attrs.begin(), attrs.end(), [](AttributeNode const &attr) {
		return is_condcomp(*attr.node);
	});
}

// -----------------------
// Visibility stripping (visibility.rs)
// -----------------------

/// Remove visibility markers (`public` / `private`) in a module, i.e. make
/// all declarations package-visible. Mirrors `pass::strip_visibility`.
inline void strip_visibility(TranslationUnit &module) {
	for (auto &import : module.imports) {
		import.visibility = Visibility::Package;
	}
	for (auto &decl : module.global_declarations) {
		std::visit(
		    [](auto &d) {
			    using T = std::decay_t<decltype(d)>;
			    if constexpr (std::is_same_v<T, Declaration> ||
					              std::is_same_v<T, TypeAlias> ||
					              std::is_same_v<T, Struct> ||
					              std::is_same_v<T, Function>) {
				    d.visibility = Visibility::Package;
			    }
		    },
		    *decl.node);
	}
}

// -----------------------
// Link pass (link.rs)
// -----------------------

namespace detail {

/// Copy a global declaration node so that mutating the copy (e.g. by
/// `strip_visibility`) does not affect the source module. Compound bodies are
/// cloned recursively; other nested nodes are `shared_ptr`s and therefore
/// still alias the source. `Ident`s stay shared on purpose (they model the
/// shared references of Rust's `Arc<...>` idents).
[[nodiscard]] inline auto deep_clone(GlobalDeclarationNode const &node)
    -> GlobalDeclarationNode {
	GlobalDeclarationNode copy;
	copy.span = node.span;
	copy.node = std::make_shared<GlobalDeclaration>(*node.node);
	if (auto *compound =
	        std::get_if<CompoundGlobalDeclaration>(copy.node.get())) {
		for (auto &sub : compound->body) {
			sub = deep_clone(sub);
		}
	}
	return copy;
}

/// Structural equality of global directives, used by `link` to dedup.
/// Compared through their rendered text (spans are ignored), which is
/// equivalent for directives that print unambiguously.
[[nodiscard]] inline auto global_directive_equal(GlobalDirective const &a,
                                                 GlobalDirective const &b)
    -> bool {
	return to_string(a) == to_string(b);
}

}  // namespace detail

/// Merge all declarations into a single module.
///
/// If `used_items` is set, the final module includes only used items (and
/// all `const_assert`s). Otherwise, it includes all declarations.
/// Imports are dropped, visibility markers are stripped and consecutive
/// duplicate global directives are removed.
/// Mirrors `pass::link`.
[[nodiscard]] inline auto link(std::vector<Module> const &modules,
                               std::optional<UsedItems> const &used_items =
                                   std::nullopt) -> TranslationUnit {
	TranslationUnit result;
	for (auto const &module : modules) {
		if (used_items.has_value()) {
			for (auto const &decl : module.syntax.global_declarations) {
				bool const keep = detail::is_const_assert(*decl.node) || [&] {
					auto const id = detail::global_decl_ident(*decl.node);
					return id.has_value() &&
					       used_items->get_ident(module.path, *id).has_value();
				}();
				if (keep) {
					result.global_declarations.push_back(detail::deep_clone(decl));
				}
			}
		} else {
			for (auto const &decl : module.syntax.global_declarations) {
				result.global_declarations.push_back(detail::deep_clone(decl));
			}
		}
		result.global_directives.insert(result.global_directives.end(),
		                                module.syntax.global_directives.begin(),
		                                module.syntax.global_directives.end());
	}

	strip_visibility(result);

	// dedup consecutive duplicate directives
	auto &directives = result.global_directives;
	directives.erase(std::unique(directives.begin(), directives.end(),
	                             detail::global_directive_equal),
	                 directives.end());

	return result;
}

// -----------------------
// Built-in names (wgsl-types/src/idents.rs, without the naga-ext feature)
// -----------------------
//
// (Entry points: see `detail::entry_points` in wesl/pass_usage.hpp.)

namespace detail {

[[nodiscard]] inline auto builtin_type_names()
    -> std::unordered_set<std::string_view> {
	return {"__AbstractInt",
	        "__AbstractFloat",
	        "__ref",
	        "__unknown",
	        "bool",
	        "f16",
	        "f32",
	        "i32",
	        "sampler",
	        "sampler_comparison",
	        "texture_depth_2d",
	        "texture_depth_2d_array",
	        "texture_depth_cube",
	        "texture_depth_cube_array",
	        "texture_depth_multisampled_2d",
	        "texture_external",
	        "u32"};
}

[[nodiscard]] inline auto builtin_type_generator_names()
    -> std::unordered_set<std::string_view> {
	return {"array",
	        "atomic",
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
	        "texture_storage_3d",
	        "vec2",
	        "vec3",
	        "vec4"};
}

[[nodiscard]] inline auto builtin_struct_names()
    -> std::unordered_set<std::string_view> {
	return {"__frexp_result_f32",
	        "__frexp_result_f16",
	        "__frexp_result_abstract",
	        "__frexp_result_vec2_f32",
	        "__frexp_result_vec3_f32",
	        "__frexp_result_vec4_f32",
	        "__frexp_result_vec2_f16",
	        "__frexp_result_vec3_f16",
	        "__frexp_result_vec4_f16",
	        "__frexp_result_vec2_abstract",
	        "__frexp_result_vec3_abstract",
	        "__frexp_result_vec4_abstract",
	        "__modf_result_f32",
	        "__modf_result_f16",
	        "__modf_result_abstract",
	        "__modf_result_vec2_f32",
	        "__modf_result_vec3_f32",
	        "__modf_result_vec4_f32",
	        "__modf_result_vec2_f16",
	        "__modf_result_vec3_f16",
	        "__modf_result_vec4_f16",
	        "__modf_result_vec2_abstract",
	        "__modf_result_vec3_abstract",
	        "__modf_result_vec4_abstract",
	        "__atomic_compare_exchange_result"};
}

[[nodiscard]] inline auto builtin_alias_names()
    -> std::unordered_set<std::string_view> {
	return {"vec2i",   "vec3i",   "vec4i",   "vec2u",   "vec3u",   "vec4u",
	        "vec2f",   "vec3f",   "vec4f",   "vec2h",   "vec3h",   "vec4h",
	        "mat2x2f", "mat2x3f", "mat2x4f", "mat3x2f", "mat3x3f", "mat3x4f",
	        "mat4x2f", "mat4x3f", "mat4x4f", "mat2x2h", "mat2x3h", "mat2x4h",
	        "mat3x2h", "mat3x3h", "mat3x4h", "mat4x2h", "mat4x3h", "mat4x4h"};
}

/// Every built-in enumerant name: access modes, address spaces and texel
/// formats (`BUILTIN_ENUMERANT_NAMES` in wgsl-types/src/idents.rs).
[[nodiscard]] inline auto builtin_enumerant_names()
    -> std::unordered_set<std::string_view> {
	return {// access modes
	        "read", "write", "read_write",
	        // address spaces
	        "function", "private", "workgroup", "uniform", "storage", "immediate",
	        "task_payload", "ray_payload", "incoming_ray_payload",
	        // texel formats
	        "rgba8unorm", "rgba8snorm", "rgba8uint", "rgba8sint", "rgba16uint",
	        "rgba16sint", "rgba16float", "r32uint", "r32sint", "r32float",
	        "rg32uint", "rg32sint", "rg32float", "rgba32uint", "rgba32sint",
	        "rgba32float", "bgra8unorm", "r8unorm", "r8snorm", "r8uint", "r8sint",
	        "r16unorm", "r16snorm", "r16uint", "r16sint", "r16float", "rg8unorm",
	        "rg8snorm", "rg8uint", "rg8sint", "rg16unorm", "rg16snorm",
	        "rg16uint", "rg16sint", "rg16float", "rgb10a2uint", "rgb10a2unorm",
	        "rg11b10ufloat", "r64uint", "rgba16unorm", "rgba16snorm",
	        "vertex_return"};
}

[[nodiscard]] inline auto builtin_function_names()
    -> std::unordered_set<std::string_view> {
	return {
	    // bitcast
	    "bitcast",
	    // logical
	    "all",
	    "any",
	    "select",
	    "arrayLength",
	    // math
	    "abs",
	    "acos",
	    "acosh",
	    "asin",
	    "asinh",
	    "atan",
	    "atanh",
	    "atan2",
	    "ceil",
	    "clamp",
	    "cos",
	    "cosh",
	    "countLeadingZeros",
	    "countOneBits",
	    "countTrailingZeros",
	    "cross",
	    "degrees",
	    "determinant",
	    "distance",
	    "dot",
	    "dot4I8Packed",
	    "dot4U8Packed",
	    "exp",
	    "exp2",
	    "extractBits",
	    "faceForward",
	    "firstLeadingBit",
	    "firstTrailingBit",
	    "floor",
	    "fma",
	    "fract",
	    "frexp",
	    "insertBits",
	    "inverseSqrt",
	    "ldexp",
	    "length",
	    "log",
	    "log2",
	    "max",
	    "min",
	    "mix",
	    "modf",
	    "normalize",
	    "pow",
	    "quantizeToF16",
	    "radians",
	    "reflect",
	    "refract",
	    "reverseBits",
	    "round",
	    "saturate",
	    "sign",
	    "sin",
	    "sinh",
	    "smoothstep",
	    "sqrt",
	    "step",
	    "tan",
	    "tanh",
	    "transpose",
	    "trunc",
	    // derivative
	    "dpdx",
	    "dpdxCoarse",
	    "dpdxFine",
	    "dpdy",
	    "dpdyCoarse",
	    "dpdyFine",
	    "fwidth",
	    "fwidthCoarse",
	    "fwidthFine",
	    // texture
	    "textureDimensions",
	    "textureGather",
	    "textureGatherCompare",
	    "textureLoad",
	    "textureNumLayers",
	    "textureNumLevels",
	    "textureNumSamples",
	    "textureSample",
	    "textureSampleBias",
	    "textureSampleCompare",
	    "textureSampleCompareLevel",
	    "textureSampleGrad",
	    "textureSampleLevel",
	    "textureSampleBaseClampToEdge",
	    "textureStore",
	    // atomic
	    "atomicLoad",
	    "atomicStore",
	    "atomicAdd",
	    "atomicSub",
	    "atomicMax",
	    "atomicMin",
	    "atomicAnd",
	    "atomicOr",
	    "atomicXor",
	    "atomicExchange",
	    "atomicCompareExchangeWeak",
	    // packing
	    "pack4x8snorm",
	    "pack4x8unorm",
	    "pack4xI8",
	    "pack4xU8",
	    "pack4xI8Clamp",
	    "pack4xU8Clamp",
	    "pack2x16snorm",
	    "pack2x16unorm",
	    "pack2x16float",
	    "unpack4x8snorm",
	    "unpack4x8unorm",
	    "unpack4xI8",
	    "unpack4xU8",
	    "unpack2x16snorm",
	    "unpack2x16unorm",
	    "unpack2x16float",
	    // synchronization
	    "storageBarrier",
	    "textureBarrier",
	    "workgroupBarrier",
	    "workgroupUniformLoad",
	    // subgroup
	    "subgroupAdd",
	    "subgroupExclusiveAdd",
	    "subgroupInclusiveAdd",
	    "subgroupAll",
	    "subgroupAnd",
	    "subgroupAny",
	    "subgroupBallot",
	    "subgroupBroadcast",
	    "subgroupBroadcastFirst",
	    "subgroupElect",
	    "subgroupMax",
	    "subgroupMin",
	    "subgroupMul",
	    "subgroupExclusiveMul",
	    "subgroupInclusiveMul",
	    "subgroupOr",
	    "subgroupShuffle",
	    "subgroupShuffleDown",
	    "subgroupShuffleUp",
	    "subgroupShuffleXor",
	    "subgroupXor",
	    // quad
	    "quadBroadcast",
	    "quadSwapDiagonal",
	    "quadSwapX",
	    "quadSwapY",
	};
}

[[nodiscard]] inline auto builtin_constructor_names()
    -> std::unordered_set<std::string_view> {
	return {"bool",    "f16",     "f32",     "i32",     "u32",     "array",
	        "mat2x2",  "mat2x3",  "mat2x4",  "mat3x2",  "mat3x3",  "mat3x4",
	        "mat4x2",  "mat4x3",  "mat4x4",  "vec2",    "vec3",    "vec4",
	        "vec2i",   "vec3i",   "vec4i",   "vec2u",   "vec3u",   "vec4u",
	        "vec2f",   "vec3f",   "vec4f",   "vec2h",   "vec3h",   "vec4h",
	        "mat2x2f", "mat2x3f", "mat2x4f", "mat3x2f", "mat3x3f", "mat3x4f",
	        "mat4x2f", "mat4x3f", "mat4x4f", "mat2x2h", "mat2x3h", "mat2x4h",
	        "mat3x2h", "mat3x3h", "mat3x4h", "mat4x2h", "mat4x3h", "mat4x4h"};
}

/// Whether `name` is any built-in WGSL identifier (`builtin_ident`).
[[nodiscard]] inline auto is_builtin_name(std::string const &name) -> bool {
	static std::unordered_set<std::string_view> const all = [] {
		std::unordered_set<std::string_view> s = builtin_type_names();
		for (auto const &group :
		     {builtin_type_generator_names(), builtin_struct_names(),
		      builtin_alias_names(), builtin_enumerant_names(),
		      builtin_function_names(), builtin_constructor_names()}) {
			s.insert(group.begin(), group.end());
		}
		return s;
	}();
	return all.contains(std::string_view(name));
}

[[nodiscard]] inline auto is_builtin_function_name(std::string const &name)
    -> bool {
	static std::unordered_set<std::string_view> const names =
	    builtin_function_names();
	return names.contains(std::string_view(name));
}

[[nodiscard]] inline auto is_builtin_constructor_name(std::string const &name)
    -> bool {
	static std::unordered_set<std::string_view> const names =
	    builtin_constructor_names();
	return names.contains(std::string_view(name));
}

// -----------------------
// Tree walkers (visit.rs, the subsets needed by validate.rs)
// -----------------------

/// Call `f` on each direct child expression of `expr`.
template <typename F>
inline void for_each_child_expr(Expression const &expr, F &&f) {
	std::visit(
	    [&](auto const &v) {
		    using T = std::decay_t<decltype(v)>;
		    if constexpr (std::is_same_v<T, ParenthesizedExpression>) {
			    f(v.expression);
		    } else if constexpr (std::is_same_v<T, NamedComponentExpression>) {
			    f(v.base);
		    } else if constexpr (std::is_same_v<T, IndexingExpression>) {
			    f(v.base);
			    f(v.index);
		    } else if constexpr (std::is_same_v<T, UnaryExpression>) {
			    f(v.operand);
		    } else if constexpr (std::is_same_v<T, BinaryExpression>) {
			    f(v.left);
			    f(v.right);
		    } else if constexpr (std::is_same_v<T, FunctionCall>) {
			    for (auto const &arg : v.arguments) {
				    f(arg);
			    }
		    }
	    },
	    expr);
}

/// Call `f` on every expression node in the statement subtree
/// (mirrors `Visit::<ExpressionNode>::visit` on `Statement`).
template <typename F>
inline void for_each_expr_in_stmt(StatementNode const &stmt, F &&f) {
	std::visit(
	    [&](auto const &s) {
		    using T = std::decay_t<decltype(s)>;
		    if constexpr (std::is_same_v<T, CompoundStatement>) {
			    for (auto const &st : s.statements) {
				    for_each_expr_in_stmt(st, f);
			    }
		    } else if constexpr (std::is_same_v<T, AssignmentStatement>) {
			    f(s.lhs);
			    f(s.rhs);
		    } else if constexpr (std::is_same_v<T, IncrementStatement> ||
				                     std::is_same_v<T, DecrementStatement>) {
			    f(s.expression);
		    } else if constexpr (std::is_same_v<T, IfStatement>) {
			    f(s.if_clause.expression);
			    for (auto const &st : s.if_clause.body.statements) {
				    for_each_expr_in_stmt(st, f);
			    }
			    for (auto const &c : s.else_if_clauses) {
				    f(c.expression);
				    for (auto const &st : c.body.statements) {
					    for_each_expr_in_stmt(st, f);
				    }
			    }
			    if (s.else_clause) {
				    for (auto const &st : s.else_clause->body.statements) {
					    for_each_expr_in_stmt(st, f);
				    }
			    }
		    } else if constexpr (std::is_same_v<T, SwitchStatement>) {
			    f(s.expression);
			    for (auto const &clause : s.clauses) {
				    for (auto const &sel : clause.case_selectors) {
					    if (auto const *e = std::get_if<ExpressionNode>(&sel)) {
						    f(*e);
					    }
				    }
				    for (auto const &st : clause.body.statements) {
					    for_each_expr_in_stmt(st, f);
				    }
			    }
		    } else if constexpr (std::is_same_v<T, LoopStatement>) {
			    for (auto const &st : s.body.statements) {
				    for_each_expr_in_stmt(st, f);
			    }
			    if (s.continuing) {
				    for (auto const &st : s.continuing->body.statements) {
					    for_each_expr_in_stmt(st, f);
				    }
				    if (s.continuing->break_if) {
					    f(s.continuing->break_if->expression);
				    }
			    }
		    } else if constexpr (std::is_same_v<T, ForStatement>) {
			    if (s.initializer) {
				    for_each_expr_in_stmt(*s.initializer, f);
			    }
			    if (s.condition) {
				    f(*s.condition);
			    }
			    if (s.update) {
				    for_each_expr_in_stmt(*s.update, f);
			    }
			    for (auto const &st : s.body.statements) {
				    for_each_expr_in_stmt(st, f);
			    }
		    } else if constexpr (std::is_same_v<T, WhileStatement>) {
			    f(s.condition);
			    for (auto const &st : s.body.statements) {
				    for_each_expr_in_stmt(st, f);
			    }
		    } else if constexpr (std::is_same_v<T, ReturnStatement>) {
			    if (s.expression) {
				    f(*s.expression);
			    }
		    } else if constexpr (std::is_same_v<T, FunctionCallStatement>) {
			    for (auto const &arg : s.call.arguments) {
				    f(arg);
			    }
		    } else if constexpr (std::is_same_v<T, ConstAssert>) {
			    f(s.expression);
		    } else if constexpr (std::is_same_v<T, Declaration>) {
			    if (s.initializer) {
				    f(*s.initializer);
			    }
		    }
	    },
	    *stmt.node);
}

/// Call `f` on every expression node in the global declaration subtree
/// (mirrors `Visit::<ExpressionNode>::visit` on `GlobalDeclaration`).
template <typename F>
inline void for_each_expr_in_decl(GlobalDeclaration const &decl, F &&f) {
	std::visit(
	    [&](auto const &d) {
		    using T = std::decay_t<decltype(d)>;
		    if constexpr (std::is_same_v<T, Declaration>) {
			    if (d.initializer) {
				    f(*d.initializer);
			    }
		    } else if constexpr (std::is_same_v<T, Function>) {
			    for (auto const &st : d.body.statements) {
				    for_each_expr_in_stmt(st, f);
			    }
		    } else if constexpr (std::is_same_v<T, CompoundGlobalDeclaration>) {
			    for (auto const &sub : d.body) {
				    for_each_expr_in_decl(*sub.node, f);
			    }
		    }
	    },
	    decl);
}

/// Call `f` on every type expression inside an expression subtree
/// (mirrors `Visit::<TypeExpression>::visit_rec` on `Expression`).
template <typename F>
inline void for_each_ty_in_expr(ExpressionNode const &expr, F &&f) {
	if (auto const *ty = std::get_if<TypeExpression>(expr.node.get())) {
		f(*ty);
		if (ty->template_args) {
			for (auto const &arg : *ty->template_args) {
				for_each_ty_in_expr(arg.expression, f);
			}
		}
	} else if (auto const *call = std::get_if<FunctionCall>(expr.node.get())) {
		f(call->ty);
		if (call->ty.template_args) {
			for (auto const &arg : *call->ty.template_args) {
				for_each_ty_in_expr(arg.expression, f);
			}
		}
		for (auto const &arg : call->arguments) {
			for_each_ty_in_expr(arg, f);
		}
	} else {
		for_each_child_expr(*expr.node, [&](ExpressionNode const &child) {
			for_each_ty_in_expr(child, f);
		});
	}
}

/// Call `f` on every type expression inside an attribute
/// (mirrors `Visit::<TypeExpression>::visit` on `Attribute`).
template <typename F>
inline void for_each_ty_in_attr(Attribute const &attr, F &&f) {
	std::visit(
	    [&](auto const &a) {
		    using T = std::decay_t<decltype(a)>;
		    if constexpr (std::is_same_v<T, AlignAttr> ||
				              std::is_same_v<T, BindingAttr> ||
				              std::is_same_v<T, BlendSrcAttr> ||
				              std::is_same_v<T, GroupAttr> ||
				              std::is_same_v<T, IdAttr> ||
				              std::is_same_v<T, LocationAttr> ||
				              std::is_same_v<T, SizeAttr>) {
			    for_each_ty_in_expr(a.value, f);
		    } else if constexpr (std::is_same_v<T, WorkgroupSizeAttribute>) {
			    for_each_ty_in_expr(a.x, f);
			    if (a.y) {
				    for_each_ty_in_expr(*a.y, f);
			    }
			    if (a.z) {
				    for_each_ty_in_expr(*a.z, f);
			    }
		    } else if constexpr (std::is_same_v<T, CustomAttribute>) {
			    if (a.arguments) {
				    for (auto const &arg : *a.arguments) {
					    for_each_ty_in_expr(arg, f);
				    }
			    }
		    }
	    },
	    attr);
}

/// Call `f` on every type expression in the statement subtree
/// (mirrors `Visit::<TypeExpression>::visit_rec` on `Statement`).
template <typename F>
inline void for_each_ty_in_stmt(StatementNode const &stmt, F &&f) {
	std::visit(
	    [&](auto const &s) {
		    using T = std::decay_t<decltype(s)>;
		    auto const attrs = [&](Attributes const &a) {
			    for (auto const &attr : a) {
				    for_each_ty_in_attr(*attr.node, f);
			    }
		    };
		    if constexpr (std::is_same_v<T, CompoundStatement>) {
			    attrs(s.attributes);
			    for (auto const &st : s.statements) {
				    for_each_ty_in_stmt(st, f);
			    }
		    } else if constexpr (std::is_same_v<T, AssignmentStatement>) {
			    attrs(s.attributes);
			    for_each_ty_in_expr(s.lhs, f);
			    for_each_ty_in_expr(s.rhs, f);
		    } else if constexpr (std::is_same_v<T, IncrementStatement> ||
				                     std::is_same_v<T, DecrementStatement>) {
			    attrs(s.attributes);
			    for_each_ty_in_expr(s.expression, f);
		    } else if constexpr (std::is_same_v<T, IfStatement>) {
			    attrs(s.attributes);
			    for_each_ty_in_expr(s.if_clause.expression, f);
			    attrs(s.if_clause.body.attributes);
			    for (auto const &st : s.if_clause.body.statements) {
				    for_each_ty_in_stmt(st, f);
			    }
			    for (auto const &c : s.else_if_clauses) {
				    for_each_ty_in_expr(c.expression, f);
				    attrs(c.body.attributes);
				    for (auto const &st : c.body.statements) {
					    for_each_ty_in_stmt(st, f);
				    }
			    }
			    if (s.else_clause) {
				    attrs(s.else_clause->body.attributes);
				    for (auto const &st : s.else_clause->body.statements) {
					    for_each_ty_in_stmt(st, f);
				    }
			    }
		    } else if constexpr (std::is_same_v<T, SwitchStatement>) {
			    attrs(s.attributes);
			    for_each_ty_in_expr(s.expression, f);
			    attrs(s.body_attributes);
			    for (auto const &clause : s.clauses) {
				    attrs(clause.attributes);
				    for (auto const &sel : clause.case_selectors) {
					    if (auto const *e = std::get_if<ExpressionNode>(&sel)) {
						    for_each_ty_in_expr(*e, f);
					    }
				    }
				    attrs(clause.body.attributes);
				    for (auto const &st : clause.body.statements) {
					    for_each_ty_in_stmt(st, f);
				    }
			    }
		    } else if constexpr (std::is_same_v<T, LoopStatement>) {
			    attrs(s.attributes);
			    attrs(s.body.attributes);
			    for (auto const &st : s.body.statements) {
				    for_each_ty_in_stmt(st, f);
			    }
			    if (s.continuing) {
				    attrs(s.continuing->attributes);
				    attrs(s.continuing->body.attributes);
				    for (auto const &st : s.continuing->body.statements) {
					    for_each_ty_in_stmt(st, f);
				    }
				    if (s.continuing->break_if) {
					    attrs(s.continuing->break_if->attributes);
					    for_each_ty_in_expr(s.continuing->break_if->expression, f);
				    }
			    }
		    } else if constexpr (std::is_same_v<T, ForStatement>) {
			    attrs(s.attributes);
			    if (s.initializer) {
				    for_each_ty_in_stmt(*s.initializer, f);
			    }
			    if (s.condition) {
				    for_each_ty_in_expr(*s.condition, f);
			    }
			    if (s.update) {
				    for_each_ty_in_stmt(*s.update, f);
			    }
			    attrs(s.body.attributes);
			    for (auto const &st : s.body.statements) {
				    for_each_ty_in_stmt(st, f);
			    }
		    } else if constexpr (std::is_same_v<T, WhileStatement>) {
			    attrs(s.attributes);
			    for_each_ty_in_expr(s.condition, f);
			    attrs(s.body.attributes);
			    for (auto const &st : s.body.statements) {
				    for_each_ty_in_stmt(st, f);
			    }
		    } else if constexpr (std::is_same_v<T, BreakStatement> ||
				                     std::is_same_v<T, ContinueStatement> ||
				                     std::is_same_v<T, DiscardStatement>) {
			    attrs(s.attributes);
		    } else if constexpr (std::is_same_v<T, ReturnStatement>) {
			    attrs(s.attributes);
			    if (s.expression) {
				    for_each_ty_in_expr(*s.expression, f);
			    }
		    } else if constexpr (std::is_same_v<T, FunctionCallStatement>) {
			    attrs(s.attributes);
			    f(s.call.ty);
			    if (s.call.ty.template_args) {
				    for (auto const &arg : *s.call.ty.template_args) {
					    for_each_ty_in_expr(arg.expression, f);
				    }
			    }
			    for (auto const &arg : s.call.arguments) {
				    for_each_ty_in_expr(arg, f);
			    }
		    } else if constexpr (std::is_same_v<T, ConstAssert>) {
			    attrs(s.attributes);
			    for_each_ty_in_expr(s.expression, f);
		    } else if constexpr (std::is_same_v<T, Declaration>) {
			    attrs(s.attributes);
			    if (s.ty) {
				    f(*s.ty);
			    }
			    if (s.initializer) {
				    for_each_ty_in_expr(*s.initializer, f);
			    }
		    }
	    },
	    *stmt.node);
}

/// Call `f` on every type expression in the global declaration subtree
/// (mirrors `Visit::<TypeExpression>::visit_rec` on `GlobalDeclaration`).
template <typename F>
inline void for_each_ty_in_decl(GlobalDeclaration const &decl, F &&f) {
	std::visit(
	    [&](auto const &d) {
		    using T = std::decay_t<decltype(d)>;
		    auto const attrs = [&](Attributes const &a) {
			    for (auto const &attr : a) {
				    for_each_ty_in_attr(*attr.node, f);
			    }
		    };
		    if constexpr (std::is_same_v<T, Declaration>) {
			    attrs(d.attributes);
			    if (d.ty) {
				    f(*d.ty);
			    }
			    if (d.initializer) {
				    for_each_ty_in_expr(*d.initializer, f);
			    }
		    } else if constexpr (std::is_same_v<T, TypeAlias>) {
			    attrs(d.attributes);
			    f(d.ty);
		    } else if constexpr (std::is_same_v<T, Struct>) {
			    attrs(d.attributes);
			    for (auto const &member : d.members) {
				    attrs(member.node->attributes);
				    f(member.node->ty);
			    }
		    } else if constexpr (std::is_same_v<T, Function>) {
			    attrs(d.attributes);
			    for (auto const &param : d.parameters) {
				    attrs(param.attributes);
				    f(param.ty);
			    }
			    attrs(d.return_attributes);
			    if (d.return_type) {
				    f(*d.return_type);
			    }
			    attrs(d.body.attributes);
			    for (auto const &st : d.body.statements) {
				    for_each_ty_in_stmt(st, f);
			    }
		    } else if constexpr (std::is_same_v<T, ConstAssert>) {
			    attrs(d.attributes);
			    for_each_ty_in_expr(d.expression, f);
		    } else if constexpr (std::is_same_v<T, CompoundGlobalDeclaration>) {
			    attrs(d.attributes);
			    for (auto const &sub : d.body) {
				    for_each_ty_in_decl(*sub.node, f);
			    }
		    }
	    },
	    decl);
}

// -----------------------
// Validation (validate.rs)
// -----------------------

[[nodiscard]] inline auto make_validate_diagnostic(ValidateError const &e)
    -> Diagnostic {
	Diagnostic d;
	d.error = e.to_error();
	return d;
}

/// An identifier is linked to a declaration if its use-count is greater than
/// 1, or if it is a built-in name. Mirrors `check_defined_symbols`.
[[nodiscard]] inline auto check_ty(TypeExpression const &ty)
    -> std::expected<void, Diagnostic>;

[[nodiscard]] inline auto check_expr(ExpressionNode const &expr)
    -> std::expected<void, Diagnostic> {
	if (auto const *ty = std::get_if<TypeExpression>(expr.node.get())) {
		if (auto r = check_ty(*ty); !r) {
			return std::unexpected(r.error().with_span(expr.span));
		}
	} else if (auto const *call = std::get_if<FunctionCall>(expr.node.get())) {
		if (auto r = check_ty(call->ty); !r) {
			return std::unexpected(r.error().with_span(expr.span));
		}
		for (auto const &arg : call->arguments) {
			if (auto r = check_expr(arg); !r) {
				return r;
			}
		}
	} else {
		std::expected<void, Diagnostic> result{};
		for_each_child_expr(*expr.node, [&](ExpressionNode const &child) {
			if (result) {
				if (auto r = check_expr(child); !r) {
					result = std::unexpected(r.error());
				}
			}
		});
		return result;
	}
	return {};
}

[[nodiscard]] inline auto check_ty(TypeExpression const &ty)
    -> std::expected<void, Diagnostic> {
	if (!ty.path.has_value() && ty.ident.use_count() == 1 &&
	    !is_builtin_name(ty.ident.name()) && ty.ident.name() != "_") {
		return std::unexpected(make_validate_diagnostic(ValidateError{
		    ValidateError::Kind::UndefinedSymbol, ty.ident.name(), "", ""}));
	}
	if (ty.template_args) {
		for (auto const &arg : *ty.template_args) {
			if (auto r = check_expr(arg.expression); !r) {
				return r;
			}
		}
	}
	return {};
}

/// Defined-symbol check for a single declaration, including the type
/// positions that are not reachable through expression nodes.
[[nodiscard]] inline auto check_defined_symbols_in_decl(
    GlobalDeclaration const &decl) -> std::expected<void, Diagnostic> {
	std::optional<std::string> decl_name;
	if (auto const id = detail::global_decl_ident(decl)) {
		decl_name = id->name();
	}
	auto const attach = [&](Diagnostic d) {
		if (decl_name) {
			d.detail = "declaration: `" + *decl_name + "`";
		}
		return d;
	};

	std::expected<void, Diagnostic> result{};
	for_each_expr_in_decl(decl, [&](ExpressionNode const &expr) {
		if (result) {
			if (auto r = check_expr(expr); !r) {
				result = std::unexpected(attach(r.error()));
			}
		}
	});
	if (!result) {
		return result;
	}

	// type positions without an expression parent
	std::visit(
	    [&](auto const &d) -> void {
		    using T = std::decay_t<decltype(d)>;
		    if constexpr (std::is_same_v<T, Declaration>) {
			    if (d.ty) {
				    if (auto e = check_ty(*d.ty); !e) {
					    result = std::unexpected(attach(e.error()));
				    }
			    }
		    } else if constexpr (std::is_same_v<T, TypeAlias>) {
			    if (auto e = check_ty(d.ty); !e) {
				    result = std::unexpected(attach(e.error()));
			    }
		    } else if constexpr (std::is_same_v<T, Struct>) {
			    for (auto const &member : d.members) {
				    if (!result) {
					    break;
				    }
				    if (auto e = check_ty(member.node->ty); !e) {
					    result = std::unexpected(attach(e.error()));
				    }
			    }
		    } else if constexpr (std::is_same_v<T, Function>) {
			    for (auto const &param : d.parameters) {
				    if (!result) {
					    break;
				    }
				    if (auto e = check_ty(param.ty); !e) {
					    result = std::unexpected(attach(e.error()));
				    }
			    }
			    if (result && d.return_type) {
				    if (auto e = check_ty(*d.return_type); !e) {
					    result = std::unexpected(attach(e.error()));
				    }
			    }
		    }
	    },
	    decl);
	return result;
}

[[nodiscard]] inline auto check_defined_symbols(TranslationUnit const &module)
    -> std::expected<void, Diagnostic> {
	for (auto const &decl : module.global_declarations) {
		if (auto r = check_defined_symbols_in_decl(*decl.node); !r) {
			return r;
		}
	}
	return {};
}

[[nodiscard]] inline auto check_duplicate_ident(
    Ident const &id,
    std::unordered_set<std::string> &unique)
    -> std::expected<void, Diagnostic> {
	if (unique.contains(id.name())) {
		Diagnostic d = make_validate_diagnostic(
		    ValidateError{.kind = ValidateError::Kind::Duplicate,
				              .name = id.name(),
				              .aux1 = "",
				              .aux2 = ""});
		d.detail = "declaration: `" + id.name() + "`";
		return std::unexpected(d);
	}
	unique.insert(id.name());
	return {};
}

[[nodiscard]] inline auto check_import_content(
    ImportContent const &content,
    std::unordered_set<std::string> &unique)
    -> std::expected<void, Diagnostic> {
	return std::visit(
	    [&](auto const &c) -> std::expected<void, Diagnostic> {
		    using T = std::decay_t<decltype(c)>;
		    if constexpr (std::is_same_v<T, ImportItem>) {
			    return check_duplicate_ident(c.rename.value_or(c.ident), unique);
		    } else {
			    for (auto const &sub : c.imports) {
				    if (auto r = check_import_content(sub.content, unique); !r) {
					    return r;
				    }
			    }
			    return {};
		    }
	    },
	    content);
}

/// Duplicate-declaration check. Declarations carrying conditional
/// compilation attributes (`@if` / `@elif` / `@else`) are skipped.
/// Mirrors `check_duplicate_decl`.
[[nodiscard]] inline auto check_duplicate_decl(TranslationUnit const &module)
    -> std::expected<void, Diagnostic> {
	std::unordered_set<std::string> unique;

	for (auto const &import : module.imports) {
		if (has_condcomp_attribute(import.attributes)) {
			continue;
		}
		if (auto r = check_import_content(import.content, unique); !r) {
			return r;
		}
	}
	for (auto const &decl : module.global_declarations) {
		if (has_condcomp_attribute(decl_attributes(*decl.node))) {
			continue;
		}
		if (auto const id = detail::global_decl_ident(*decl.node)) {
			if (auto r = check_duplicate_ident(*id, unique); !r) {
				return r;
			}
		}
	}
	return {};
}

[[nodiscard]] inline auto check_decl_cycles(Ident const &id,
                                            GlobalDeclaration const &decl,
                                            std::unordered_set<Ident> &unique,
                                            TranslationUnit const &module)
    -> std::optional<ValidateError> {
	std::optional<ValidateError> res;
	auto const visit_ty = [&](TypeExpression const &ty) {
		if (res.has_value()) {
			return;
		}
		if (ty.ident == id) {
			auto const decl_id = detail::global_decl_ident(decl);
			res = ValidateError{ValidateError::Kind::Cycle, id.name(),
			                    decl_id.has_value() ? decl_id->name() : std::string{},
			                    ""};
		} else if (unique.insert(ty.ident).second) {
			for (auto const &other : module.global_declarations) {
				auto const other_id = detail::global_decl_ident(*other.node);
				if (other_id && *other_id == ty.ident) {
					res = check_decl_cycles(id, *other.node, unique, module);
					break;
				}
			}
		}
	};
	// Walk every expression in the declaration subtree and collect the type
	// expressions inside it. Rust's `Visit::<TypeExpression>::visit_rec`
	// reaches every identifier used as an expression (each `TypeOrIdentifier`
	// is itself a `TypeExpression`), so cycles through template arguments or
	// index expressions (e.g. `alias a = array<b, 1>; alias b = a;` or
	// `const x = y[0]; const y = x;`) are part of the dependency graph.
	for_each_expr_in_decl(decl, [&](ExpressionNode const &expr) {
		if (!res.has_value()) {
			for_each_ty_in_expr(expr, visit_ty);
		}
	});
	// Walk the type positions that are not expression children (declared
	// types, alias types, struct members, parameters, return types and
	// attributes), recursing into the template arguments of those root types
	// like `visit_rec` does on a `TypeExpression`.
	for_each_ty_in_decl(decl, [&](TypeExpression const &ty) {
		if (res.has_value()) {
			return;
		}
		visit_ty(ty);
		if (!res.has_value() && ty.template_args) {
			for (auto const &arg : *ty.template_args) {
				if (res.has_value()) {
					break;
				}
				for_each_ty_in_expr(arg.expression, visit_ty);
			}
		}
	});
	return res;
}

/// Cyclic-declaration check. Mirrors `check_cycles`.
[[nodiscard]] inline auto check_cycles(TranslationUnit const &module)
    -> std::expected<void, Diagnostic> {
	for (auto const &decl : module.global_declarations) {
		if (auto const id = detail::global_decl_ident(*decl.node)) {
			std::unordered_set<Ident> unique;
			if (auto e = check_decl_cycles(*id, *decl.node, unique, module)) {
				Diagnostic d = make_validate_diagnostic(*e);
				d.detail = "declaration: `" + id->name() + "`";
				return std::unexpected(d);
			}
		}
	}
	return {};
}

[[nodiscard]] inline auto check_call(FunctionCall const &call,
                                     Ident const &ident,
                                     TranslationUnit const &module)
    -> std::optional<ValidateError> {
	GlobalDeclaration const *decl = nullptr;
	for (auto const &d : module.global_declarations) {
		auto const di = detail::global_decl_ident(*d.node);
		if (di && *di == ident) {
			decl = d.node.get();
			break;
		}
	}

	auto const param_count = [&](std::size_t expected) {
		return ValidateError{.kind = ValidateError::Kind::ParamCount,
		                     .name = ident.name(),
		                     .aux1 = std::to_string(expected),
		                     .aux2 = std::to_string(call.arguments.size())};
	};

	if (decl == nullptr) {
		if (is_builtin_function_name(ident.name()) ||
		    is_builtin_constructor_name(ident.name())) {
			// TODO: check args for builtin functions
			return std::nullopt;
		}
		// the ident is not a global declaration, it must be a local variable
		return ValidateError{ValidateError::Kind::NotCallable, ident.name(), "",
		                     ""};
	}
	if (auto const *fn = std::get_if<Function>(decl)) {
		if (call.arguments.size() != fn->parameters.size()) {
			return param_count(fn->parameters.size());
		}
	} else if (auto const *st = std::get_if<Struct>(decl)) {
		if (call.arguments.size() != st->members.size() &&
		    !call.arguments.empty()) {
			return param_count(st->members.size());
		}
	} else if (auto const *ta = std::get_if<TypeAlias>(decl)) {
		if (!ta->ty.template_args.has_value()) {
			return check_call(call, ta->ty.ident, module);
		}
		// TODO: check args for builtin functions
	} else {
		return ValidateError{ValidateError::Kind::NotCallable, ident.name(), "",
		                     ""};
	}
	return std::nullopt;
}

/// Function-call arity check. Mirrors `check_function_calls`.
[[nodiscard]] inline auto check_function_calls(TranslationUnit const &module)
    -> std::expected<void, Diagnostic> {
	for (auto const &decl : module.global_declarations) {
		std::optional<std::string> decl_name;
		if (auto const id = detail::global_decl_ident(*decl.node)) {
			decl_name = id->name();
		}
		std::expected<void, Diagnostic> result{};
		for_each_expr_in_decl(*decl.node, [&](ExpressionNode const &expr) {
			if (!result) {
				return;
			}
			if (auto const *call = std::get_if<FunctionCall>(expr.node.get())) {
				if (auto e = check_call(*call, call->ty.ident, module)) {
					Diagnostic d = make_validate_diagnostic(*e);
					d.span = expr.span;
					if (decl_name) {
						d.detail = "declaration: `" + *decl_name + "`";
					}
					result = std::unexpected(d);
				}
			}
		});
		if (!result) {
			return result;
		}
	}
	return {};
}

}  // namespace detail

/// Validate an intermediate WESL module: defined symbols, duplicate
/// declarations (skipping condcomp-decorated nodes) and declaration cycles.
/// Mirrors `pass::validate_wesl`.
[[nodiscard]] inline auto validate_wesl(TranslationUnit const &module)
    -> std::expected<void, Diagnostic> {
	if (auto r = detail::check_defined_symbols(module); !r) {
		return r;
	}
	if (auto r = detail::check_duplicate_decl(module); !r) {
		return r;
	}
	if (auto r = detail::check_cycles(module); !r) {
		return r;
	}
	return {};
}

/// Validate the final output (valid WGSL): everything `validate_wesl` checks,
/// plus function-call arity checks. Mirrors `pass::validate_wgsl`.
[[nodiscard]] inline auto validate_wgsl(TranslationUnit const &module)
    -> std::expected<void, Diagnostic> {
	if (auto r = validate_wesl(module); !r) {
		return r;
	}
	if (auto r = detail::check_function_calls(module); !r) {
		return r;
	}
	return {};
}

}  // namespace wesl
