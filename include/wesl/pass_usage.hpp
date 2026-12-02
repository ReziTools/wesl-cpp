// Import model, usage analysis and identifier retargeting passes.
// Ported from wesl-rs crates/wesl/src/pass/{import.rs,usage_analysis.rs,
// retarget_idents.rs} and the fixpoint driver in pass/compile.rs.
//
// Contents:
// * [`ImportedItem`], [`Imports`], [`flatten_imports`], [`imported_item_path`]
//   -- the import model: import statements flattened to alias -> item bindings.
// * [`Module`], [`UsedItems`], [`module_usage_analysis`], [`usage_analysis`],
//   [`analyze_usage`] -- fixpoint usage analysis computing which declarations
//   of which modules are reachable from the main module.
// * [`retarget_idents`], [`retarget_modules`] -- scope-aware canonicalization
//   of identifiers, then rewriting of type paths to point at the defining
//   declaration (following public-import re-export chains).
#pragma once

#include <algorithm>
#include <expected>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "wesl/error.hpp"     // for UsageError, Error
#include "wesl/options.hpp"   // for StrippingOptions
#include "wesl/parser.hpp"    // for parse_translation_unit (module loading)
#include "wesl/resolver.hpp"  // for Resolver, ModulePathLess
#include "wesl/syntax.hpp"    // for the AST

namespace wesl {

// -----------------------
// Import model (pass/import.rs)
// -----------------------

/// An item brought into scope by an import statement.
/// Mirrors `ImportedItem` (pass/import.rs).
struct ImportedItem {
	ModulePath path;
	Ident ident;  // the ident's original name before `as` renaming
	Visibility visibility = Visibility::Package;
};

/// Flattened imports of a module: binding name (alias or last segment) ->
/// the imported item. Keyed by `Ident` with address-based hash/equality:
/// lookups by name must scan (mirrors the Rust `HashMap<Ident, ImportedItem>`
/// with `Ident`'s reference-based `Hash`).
using Imports = std::unordered_map<Ident, ImportedItem>;

/// Find an import binding by name (linear scan, since `Ident` hashes by
/// address, not by name).
[[nodiscard]] inline auto imports_find(Imports const &imports,
                                       std::string_view name)
    -> std::optional<std::pair<Ident, ImportedItem const *>> {
	for (auto const &[ident, item] : imports) {
		if (ident.name() == name) {
			return std::pair{ident, &item};
		}
	}
	return std::nullopt;
}

/// Flatten import statements to a map from binding name to imported item.
///
/// `import a::{b, c::{d, e as f}}` flattens to separate bindings keyed by
/// the alias or last path segment: `b -> a::b`, `d -> a::c::d`,
/// `f -> a::c::e` (with `e`'s original ident). An import statement without a
/// path (`import {foo::bar}`) treats the first segment as a package name.
/// Mirrors `flatten_imports` (pass/import.rs).
[[nodiscard]] inline auto flatten_imports(
    std::vector<ImportStatement> const &imports,
    ModulePath const &path) -> Imports {
	Imports res;

	// the parameter is named `module_path` to avoid shadowing the enclosing
	// `path` parameter (-Wshadow).
	auto rec = [&](auto &&self, ImportContent const &content,
	               ModulePath module_path, Visibility visibility) -> void {
		if (auto const *item = std::get_if<ImportItem>(&content)) {
			Ident const &ident =
			    item->rename.has_value() ? *item->rename : item->ident;
			res.insert_or_assign(ident,
			                     ImportedItem{module_path, item->ident, visibility});
		} else {
			auto const &coll = std::get<ImportCollection>(content);
			for (auto const &import : coll.imports) {
				self(self, import.content, module_path.join(import.path), visibility);
			}
		}
	};

	for (auto const &import : imports) {
		Visibility const visibility = import.visibility;
		if (import.path.has_value()) {
			rec(rec, import.content, path.join_path(*import.path), visibility);
		} else {
			// covers `import foo;` (no-op) and `import {foo, ...};`
			if (std::holds_alternative<ImportItem>(import.content)) {
				// `import foo;` does nothing currently
			} else {
				auto const &coll = std::get<ImportCollection>(import.content);
				for (auto const &sub_import : coll.imports) {
					auto components = sub_import.path;
					if (!components.empty()) {
						// `import {foo::bar}`: foo becomes the
						// package name
						std::string pkg = std::move(components.front());
						components.erase(components.begin());
						rec(rec, sub_import.content,
						    ModulePath(PackageOrigin{std::move(pkg)},
						               std::move(components)),
						    visibility);
					}
				}
			}
		}
	}

	return res;
}

/// Find the normalized module path for an identifier in source, if it refers
/// to an external declaration.
///
/// Inline imports differ from import statements only in case of package
/// imports: the package component may refer to a local import shadowing the
/// package name. Mirrors `imported_item_path` (pass/import.rs).
[[nodiscard]] inline auto imported_item_path(TypeExpression const &ty_expr,
                                             ModulePath const &parent_path,
                                             Imports const &imports)
    -> std::optional<std::pair<ModulePath, Ident>> {
	if (ty_expr.path.has_value()) {
		ModulePath const &path = *ty_expr.path;
		if (auto const *pkg = std::get_if<PackageOrigin>(&path.origin)) {
			// the path could be either a package, or referencing an
			// imported module alias.
			if (auto found = imports_find(imports, pkg->package)) {
				// this inline path references an imported item. Example:
				// import a::b::c as foo; foo::bar::baz()
				//   => a::b::c::bar::baz()
				ModulePath res = found->second->path;   // a::b
				res.push(found->second->ident.name());  // c (not foo)
				res = res.join(path.components);        // a::b::c::bar
				return std::pair{std::move(res), ty_expr.ident};
			}
		}
		return std::pair{parent_path.join_path(path), ty_expr.ident};
	}
	if (auto it = imports.find(ty_expr.ident); it != imports.end()) {
		return std::pair{it->second.path, it->second.ident};
	}
	return std::nullopt;
}

// -----------------------
// Syntax helpers (SyntaxUtil in wesl-rs util.rs / syntax_impl.rs)
// -----------------------

namespace detail {

/// The ident of a global declaration, if it is a named declaration.
[[nodiscard]] inline auto global_decl_ident(GlobalDeclaration const &decl)
    -> std::optional<Ident> {
	return std::visit(
	    [](auto const &v) -> std::optional<Ident> {
		    using V = std::decay_t<decltype(v)>;
		    if constexpr (std::is_same_v<V, Declaration> ||
				              std::is_same_v<V, TypeAlias> ||
				              std::is_same_v<V, Struct> ||
				              std::is_same_v<V, Function>) {
			    return v.ident;
		    } else {
			    return std::nullopt;
		    }
	    },
	    decl);
}

/// The visibility of a global declaration (`Private` for void/const_assert/
/// compound). Mirrors `GlobalDeclaration::visibility`.
[[nodiscard]] inline auto global_decl_visibility(GlobalDeclaration const &decl)
    -> Visibility {
	return std::visit(
	    [](auto const &v) -> Visibility {
		    using V = std::decay_t<decltype(v)>;
		    if constexpr (std::is_same_v<V, Declaration> ||
				              std::is_same_v<V, TypeAlias> ||
				              std::is_same_v<V, Struct> ||
				              std::is_same_v<V, Function>) {
			    return v.visibility;
		    } else {
			    return Visibility::Private;
		    }
	    },
	    decl);
}

[[nodiscard]] inline auto is_const_assert(GlobalDeclaration const &decl)
    -> bool {
	return std::holds_alternative<ConstAssert>(decl);
}

/// Find the ident of the first global declaration named `name`.
/// Mirrors `SyntaxUtil::decl_ident`.
[[nodiscard]] inline auto decl_ident(TranslationUnit const &tu,
                                     std::string_view name)
    -> std::optional<Ident> {
	for (auto const &decl : tu.global_declarations) {
		if (auto ident = global_decl_ident(decl.node_ref());
		    ident.has_value() && ident->name() == name) {
			return ident;
		}
	}
	return std::nullopt;
}

/// Entry point functions (with `@vertex`/`@fragment`/`@compute`).
/// Mirrors `SyntaxUtil::entry_points`.
[[nodiscard]] inline auto entry_points(TranslationUnit const &tu)
    -> std::vector<Ident> {
	std::vector<Ident> res;
	for (auto const &decl : tu.global_declarations) {
		if (auto const *fn = std::get_if<Function>(&decl.node_ref())) {
			bool const is_ep =
			    std::any_of(fn->attributes.begin(), fn->attributes.end(),
					            [](AttributeNode const &attr) {
				                return is_entry_point(attr.node_ref());
			                });
			if (is_ep) {
				res.push_back(fn->ident);
			}
		}
	}
	return res;
}

[[nodiscard]] inline auto visibility_name(Visibility vis) -> std::string_view {
	switch (vis) {
		case Visibility::Private:
			return "private";
		case Visibility::Package:
			return "package";
		case Visibility::Public:
			return "public";
	}
	return "unknown";
}

/// Build the `UsageError` payload for a visibility mismatch, mirroring the
/// `thiserror` message of Rust's `UsageError::Visibility`.
[[nodiscard]] inline auto make_visibility_error(
    std::optional<std::pair<ModulePath, Ident>> const &orig,
    std::pair<ModulePath, Ident> const &decl,
    Visibility min_vis,
    Visibility decl_vis) -> UsageError {
	std::string orig_str = orig.has_value() ? "`" + to_string(orig->first) +
	                                              "::" + orig->second.name() + "`"
	                                        : "another declaration";
	return UsageError{
	    .kind = UsageError::Kind::Visibility,
	    .module = to_string(decl.first),
	    .name = decl.second.name(),
	    .detail = "`" + to_string(decl.first) + "::" + decl.second.name() +
			          "` is declared with `" +
			          std::string(visibility_name(decl_vis)) + "` visibility, but " +
			          orig_str + " imports it with `" +
			          std::string(visibility_name(min_vis)) + "` visibility",
	};
}

// -----------------------
// TypeExpression visitors (pass/visit.rs)
// -----------------------

// The visitors below mirror the `Visit<TypeExpression>` implementations of
// pass/visit.rs. `Rec` selects `visit_rec` semantics (recurse into a
// TypeExpression's template arguments) versus plain `visit` semantics.

template <bool Rec, typename Expr, typename F>
void visit_ty_exprs_in_expr(Expr &e, F &&f);

template <bool Rec, typename Ty, typename F>
void visit_ty_exprs_in_ty(Ty &ty, F &&f) {
	f(ty);
	if constexpr (Rec) {
		if (ty.template_args.has_value()) {
			for (auto &arg : *ty.template_args) {
				visit_ty_exprs_in_expr<Rec>(*arg.expression.node, f);
			}
		}
	}
}

template <bool Rec, typename Expr, typename F>
void visit_ty_exprs_in_expr(Expr &e, F &&f) {
	std::visit(
	    [&](auto &v) {
		    using V = std::decay_t<decltype(v)>;
		    if constexpr (std::is_same_v<V, TypeExpression>) {
			    visit_ty_exprs_in_ty<Rec>(v, f);
		    } else if constexpr (std::is_same_v<V, ParenthesizedExpression>) {
			    visit_ty_exprs_in_expr<Rec>(*v.expression.node, f);
		    } else if constexpr (std::is_same_v<V, NamedComponentExpression>) {
			    visit_ty_exprs_in_expr<Rec>(*v.base.node, f);
		    } else if constexpr (std::is_same_v<V, IndexingExpression>) {
			    visit_ty_exprs_in_expr<Rec>(*v.base.node, f);
			    visit_ty_exprs_in_expr<Rec>(*v.index.node, f);
		    } else if constexpr (std::is_same_v<V, UnaryExpression>) {
			    visit_ty_exprs_in_expr<Rec>(*v.operand.node, f);
		    } else if constexpr (std::is_same_v<V, BinaryExpression>) {
			    visit_ty_exprs_in_expr<Rec>(*v.left.node, f);
			    visit_ty_exprs_in_expr<Rec>(*v.right.node, f);
		    } else if constexpr (std::is_same_v<V, FunctionCall>) {
			    visit_ty_exprs_in_ty<Rec>(v.ty, f);
			    for (auto &arg : v.arguments) {
				    visit_ty_exprs_in_expr<Rec>(*arg.node, f);
			    }
		    }
		    // LiteralExpression: nothing to visit
	    },
	    e);
}

template <bool Rec, typename Attr, typename F>
void visit_ty_exprs_in_attr(Attr &a, F &&f) {
	std::visit(
	    [&](auto &v) {
		    using V = std::decay_t<decltype(v)>;
		    if constexpr (std::is_same_v<V, AlignAttr> ||
				              std::is_same_v<V, BindingAttr> ||
				              std::is_same_v<V, BlendSrcAttr> ||
				              std::is_same_v<V, GroupAttr> ||
				              std::is_same_v<V, IdAttr> ||
				              std::is_same_v<V, LocationAttr> ||
				              std::is_same_v<V, SizeAttr>) {
			    visit_ty_exprs_in_expr<Rec>(*v.value.node, f);
		    } else if constexpr (std::is_same_v<V, WorkgroupSizeAttribute>) {
			    visit_ty_exprs_in_expr<Rec>(*v.x.node, f);
			    if (v.y.has_value()) {
				    visit_ty_exprs_in_expr<Rec>(*v.y->node, f);
			    }
			    if (v.z.has_value()) {
				    visit_ty_exprs_in_expr<Rec>(*v.z->node, f);
			    }
		    } else if constexpr (std::is_same_v<V, CustomAttribute>) {
			    if (v.arguments.has_value()) {
				    for (auto &arg : *v.arguments) {
					    visit_ty_exprs_in_expr<Rec>(*arg.node, f);
				    }
			    }
		    }
		    // other attributes (incl. @if/@elif conditions) hold no
		    // TypeExpression per pass/visit.rs
	    },
	    a);
}

template <bool Rec, typename Attrs, typename F>
void visit_ty_exprs_in_attributes(Attrs &attrs, F &&f) {
	for (auto &attr : attrs) {
		visit_ty_exprs_in_attr<Rec>(*attr.node, f);
	}
}

template <bool Rec, typename Stmt, typename F>
void visit_ty_exprs_in_statement(Stmt &s, F &&f);

template <bool Rec, typename StmtNode, typename F>
void visit_ty_exprs_in_statement_node(StmtNode &sn, F &&f) {
	visit_ty_exprs_in_statement<Rec>(*sn.node, f);
}

template <bool Rec, typename Compound, typename F>
void visit_ty_exprs_in_compound(Compound &c, F &&f) {
	visit_ty_exprs_in_attributes<Rec>(c.attributes, f);
	for (auto &stmt : c.statements) {
		visit_ty_exprs_in_statement_node<Rec>(stmt, f);
	}
}

template <bool Rec, typename Stmt, typename F>
void visit_ty_exprs_in_statement(Stmt &s, F &&f) {
	std::visit(
	    [&](auto &v) {
		    using V = std::decay_t<decltype(v)>;
		    if constexpr (std::is_same_v<V, Void>) {
		    } else if constexpr (std::is_same_v<V, CompoundStatement>) {
			    visit_ty_exprs_in_compound<Rec>(v, f);
		    } else if constexpr (std::is_same_v<V, AssignmentStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_expr<Rec>(*v.lhs.node, f);
			    visit_ty_exprs_in_expr<Rec>(*v.rhs.node, f);
		    } else if constexpr (std::is_same_v<V, IncrementStatement> ||
				                     std::is_same_v<V, DecrementStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_expr<Rec>(*v.expression.node, f);
		    } else if constexpr (std::is_same_v<V, IfStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_expr<Rec>(*v.if_clause.expression.node, f);
			    visit_ty_exprs_in_compound<Rec>(v.if_clause.body, f);
			    for (auto &clause : v.else_if_clauses) {
				    visit_ty_exprs_in_expr<Rec>(*clause.expression.node, f);
				    visit_ty_exprs_in_compound<Rec>(clause.body, f);
			    }
			    if (v.else_clause.has_value()) {
				    visit_ty_exprs_in_compound<Rec>(v.else_clause->body, f);
			    }
		    } else if constexpr (std::is_same_v<V, SwitchStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_expr<Rec>(*v.expression.node, f);
			    visit_ty_exprs_in_attributes<Rec>(v.body_attributes, f);
			    for (auto &clause : v.clauses) {
				    visit_ty_exprs_in_attributes<Rec>(clause.attributes, f);
				    for (auto &sel : clause.case_selectors) {
					    if (auto *expr = std::get_if<ExpressionNode>(&sel)) {
						    visit_ty_exprs_in_expr<Rec>(*expr->node, f);
					    }
				    }
				    visit_ty_exprs_in_compound<Rec>(clause.body, f);
			    }
		    } else if constexpr (std::is_same_v<V, LoopStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_compound<Rec>(v.body, f);
			    if (v.continuing.has_value()) {
				    visit_ty_exprs_in_attributes<Rec>(v.continuing->attributes, f);
				    visit_ty_exprs_in_compound<Rec>(v.continuing->body, f);
				    if (v.continuing->break_if.has_value()) {
					    auto &bi = *v.continuing->break_if;
					    visit_ty_exprs_in_attributes<Rec>(bi.attributes, f);
					    visit_ty_exprs_in_expr<Rec>(*bi.expression.node, f);
				    }
			    }
		    } else if constexpr (std::is_same_v<V, ForStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    if (v.initializer.has_value()) {
				    visit_ty_exprs_in_statement_node<Rec>(*v.initializer, f);
			    }
			    if (v.condition.has_value()) {
				    visit_ty_exprs_in_expr<Rec>(*v.condition->node, f);
			    }
			    if (v.update.has_value()) {
				    visit_ty_exprs_in_statement_node<Rec>(*v.update, f);
			    }
			    visit_ty_exprs_in_compound<Rec>(v.body, f);
		    } else if constexpr (std::is_same_v<V, WhileStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_expr<Rec>(*v.condition.node, f);
			    visit_ty_exprs_in_compound<Rec>(v.body, f);
		    } else if constexpr (std::is_same_v<V, BreakStatement> ||
				                     std::is_same_v<V, ContinueStatement> ||
				                     std::is_same_v<V, DiscardStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
		    } else if constexpr (std::is_same_v<V, ReturnStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    if (v.expression.has_value()) {
				    visit_ty_exprs_in_expr<Rec>(*v.expression->node, f);
			    }
		    } else if constexpr (std::is_same_v<V, FunctionCallStatement>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_ty<Rec>(v.call.ty, f);
			    for (auto &arg : v.call.arguments) {
				    visit_ty_exprs_in_expr<Rec>(*arg.node, f);
			    }
		    } else if constexpr (std::is_same_v<V, ConstAssert>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_expr<Rec>(*v.expression.node, f);
		    } else if constexpr (std::is_same_v<V, Declaration>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    if (v.ty.has_value()) {
				    visit_ty_exprs_in_ty<Rec>(*v.ty, f);
			    }
			    if (v.initializer.has_value()) {
				    visit_ty_exprs_in_expr<Rec>(*v.initializer->node, f);
			    }
		    }
	    },
	    s);
}

template <bool Rec, typename GD, typename F>
void visit_ty_exprs_in_global_decl(GD &gd, F &&f) {
	std::visit(
	    [&](auto &v) {
		    using V = std::decay_t<decltype(v)>;
		    if constexpr (std::is_same_v<V, Void>) {
		    } else if constexpr (std::is_same_v<V, Declaration>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    if (v.ty.has_value()) {
				    visit_ty_exprs_in_ty<Rec>(*v.ty, f);
			    }
			    if (v.initializer.has_value()) {
				    visit_ty_exprs_in_expr<Rec>(*v.initializer->node, f);
			    }
		    } else if constexpr (std::is_same_v<V, TypeAlias>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_ty<Rec>(v.ty, f);
		    } else if constexpr (std::is_same_v<V, Struct>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    for (auto &member : v.members) {
				    visit_ty_exprs_in_attributes<Rec>(member.node->attributes, f);
				    visit_ty_exprs_in_ty<Rec>(member.node->ty, f);
			    }
		    } else if constexpr (std::is_same_v<V, Function>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    for (auto &param : v.parameters) {
				    visit_ty_exprs_in_attributes<Rec>(param.attributes, f);
				    visit_ty_exprs_in_ty<Rec>(param.ty, f);
			    }
			    visit_ty_exprs_in_attributes<Rec>(v.return_attributes, f);
			    if (v.return_type.has_value()) {
				    visit_ty_exprs_in_ty<Rec>(*v.return_type, f);
			    }
			    visit_ty_exprs_in_compound<Rec>(v.body, f);
		    } else if constexpr (std::is_same_v<V, ConstAssert>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    visit_ty_exprs_in_expr<Rec>(*v.expression.node, f);
		    } else if constexpr (std::is_same_v<V, CompoundGlobalDeclaration>) {
			    visit_ty_exprs_in_attributes<Rec>(v.attributes, f);
			    for (auto &decl : v.body) {
				    visit_ty_exprs_in_global_decl<Rec>(*decl.node, f);
			    }
		    }
	    },
	    gd);
}

}  // namespace detail

// -----------------------
// Module and UsedItems (pass/usage_analysis.rs)
// -----------------------

/// A module: its syntax tree, its path, and its flattened imports.
/// Mirrors `Module` (pass/usage_analysis.rs).
struct Module {
	TranslationUnit syntax;
	ModulePath path;
	Imports imports;

	Module() = default;
	Module(ModulePath p, TranslationUnit syntax_)
	    : syntax(std::move(syntax_)),
	      path(std::move(p)),
	      imports(flatten_imports(syntax.imports, path)) { }

	/// Mirrors `Module::new`.
	static auto create(ModulePath path, TranslationUnit syntax) -> Module {
		return Module(std::move(path), std::move(syntax));
	}
};

/// Module declarations used, computed by usage analysis.
/// Mirrors `UsedItems` (pass/usage_analysis.rs): an ordered map from module
/// path to the used idents of that module with their minimum required
/// visibility.
struct UsedItems {
	std::map<ModulePath, std::unordered_map<Ident, Visibility>, ModulePathLess>
	    used_items;

	static auto create() -> UsedItems { return UsedItems{}; }

	[[nodiscard]] auto get_module(ModulePath const &path) const
	    -> std::unordered_map<Ident, Visibility> const * {
		auto it = used_items.find(path);
		return it == used_items.end() ? nullptr : &it->second;
	}

	[[nodiscard]] auto contains_module(ModulePath const &path) const -> bool {
		return used_items.contains(path);
	}

	[[nodiscard]] auto get_ident(ModulePath const &path, Ident const &ident) const
	    -> std::optional<Visibility> {
		auto const *items = get_module(path);
		if (items == nullptr) {
			return std::nullopt;
		}
		auto it = items->find(ident);
		return it == items->end() ? std::optional<Visibility>{} : it->second;
	}

	[[nodiscard]] auto get_name(ModulePath const &path,
	                            std::string_view name) const
	    -> std::optional<std::pair<Ident, Visibility>> {
		auto const *items = get_module(path);
		if (items == nullptr) {
			return std::nullopt;
		}
		for (auto const &[ident, vis] : *items) {
			if (ident.name() == name) {
				return std::pair{ident, vis};
			}
		}
		return std::nullopt;
	}

	/// Returns true if inserted.
	[[nodiscard]] auto insert_module(ModulePath path,
	                                 std::unordered_map<Ident, Visibility> idents)
	    -> bool {
		return used_items.emplace(std::move(path), std::move(idents)).second;
	}

	/// Returns true if inserted. Sets the visibility to
	/// max(vis, old_vis) if there was an entry.
	[[nodiscard]] auto insert_ident(ModulePath path,
	                                Ident ident,
	                                Visibility visibility) -> bool {
		auto &entry = used_items[path];
		auto [it, inserted] = entry.emplace(ident, visibility);
		if (!inserted && it->second < visibility) {
			it->second = visibility;
		}
		return inserted;
	}

	/// Returns true if deleted.
	[[nodiscard]] auto remove_module(ModulePath const &path) -> bool {
		return used_items.erase(path) != 0;
	}

	[[nodiscard]] auto is_empty() const -> bool { return used_items.empty(); }

	[[nodiscard]] auto begin() const { return used_items.begin(); }
	[[nodiscard]] auto end() const { return used_items.end(); }
};

// -----------------------
// Usage analysis (pass/usage_analysis.rs)
// -----------------------

namespace detail {

/// Find identifiers used by a declaration (fwd for mutual recursion).
inline auto decl_usage_analysis(Module const &module,
                                GlobalDeclaration const &decl,
                                UsedItems &already_used,
                                UsedItems &to_analyze,
                                bool ignore_visibility)
    -> std::expected<void, UsageError>;

}  // namespace detail

/// Find declarations used in external modules which this module depends on,
/// no matter what: currently only items referenced by module-scope
/// `const_assert`s are always included. Mirrors `module_usage_analysis`.
inline auto module_usage_analysis(Module const &module,
                                  UsedItems &already_used,
                                  UsedItems &to_analyze,
                                  bool ignore_visibility)
    -> std::expected<void, UsageError> {
	if (already_used.contains_module(module.path)) {
		return {};
	}

	(void)already_used.insert_module(module.path, {});
	for (auto const &decl : module.syntax.global_declarations) {
		if (!detail::is_const_assert(decl.node_ref())) {
			continue;
		}
		if (auto res =
		        detail::decl_usage_analysis(module, decl.node_ref(), already_used,
		                                    to_analyze, ignore_visibility);
		    !res.has_value()) {
			return std::unexpected(res.error());
		}
	}

	return {};
}

/// Find declaration names which a local declaration depends on.
///
/// Adds *external* referenced idents to `to_analyze` with their minimum
/// required visibility. Performs usage analysis recursively with *local*
/// referenced idents, adding them to `already_used` with their declaration
/// visibility. At the end, `to_analyze` contains incomplete usage analysis
/// which needs to continue in a separate module; `already_used` contains
/// finished analysis.
///
/// `min_vis` is the minimum visibility requirement for the declaration.
/// Returns `UsageError::NotFound` if the declaration is not found, and
/// `UsageError::Visibility` if it is found but does not have the required
/// visibility (unless `ignore_visibility`). Mirrors `usage_analysis`.
inline auto usage_analysis(Module const &module,
                           std::string_view decl_name,
                           Visibility min_vis,
                           UsedItems &already_used,
                           UsedItems &to_analyze,
                           bool ignore_visibility)
    -> std::expected<void, UsageError> {
	if (auto found = already_used.get_name(module.path, decl_name)) {
		auto const &[decl_ident, decl_vis] = *found;
		if (!ignore_visibility && decl_vis < min_vis) {
			return std::unexpected(detail::make_visibility_error(
			    std::nullopt, {module.path, decl_ident}, min_vis, decl_vis));
		}
	} else {
		GlobalDeclaration const *decl = nullptr;
		for (auto const &d : module.syntax.global_declarations) {
			if (auto ident = detail::global_decl_ident(d.node_ref());
			    ident.has_value() && ident->name() == decl_name) {
				decl = &d.node_ref();
				break;
			}
		}
		if (decl != nullptr) {
			// we found a declaration with the right name, let's analyze it.
			Visibility const decl_vis = detail::global_decl_visibility(*decl);
			Ident const decl_ident = detail::global_decl_ident(*decl).value();
			if (!ignore_visibility && decl_vis < min_vis) {
				return std::unexpected(detail::make_visibility_error(
				    std::nullopt, {module.path, decl_ident}, min_vis, decl_vis));
			}
			if (auto res = detail::decl_usage_analysis(module, *decl, already_used,
			                                           to_analyze, ignore_visibility);
			    !res.has_value()) {
				return std::unexpected(res.error());
			}
		} else if (auto import_found = imports_find(module.imports, decl_name)) {
			// there is no declaration with this name, but there is a
			// re-export.
			auto const &[ident, item] = *import_found;
			if (!ignore_visibility && item->visibility < min_vis) {
				return std::unexpected(detail::make_visibility_error(
				    std::nullopt, {module.path, ident}, min_vis, item->visibility));
			}
			(void)to_analyze.insert_ident(item->path, item->ident, item->visibility);
		} else {
			return std::unexpected(UsageError{
			    .kind = UsageError::Kind::NotFound,
			    .module = to_string(module.path),
			    .name = std::string(decl_name),
			    .detail = "",
			});
		}
	}
	return {};
}

namespace detail {

/// Find identifiers used by a declaration. Mirrors `decl_usage_analysis`.
inline auto decl_usage_analysis(Module const &module,
                                GlobalDeclaration const &decl,
                                UsedItems &already_used,
                                UsedItems &to_analyze,
                                bool ignore_visibility)
    -> std::expected<void, UsageError> {
	std::optional<Ident> const decl_ident = global_decl_ident(decl);
	if (decl_ident.has_value() &&
	    !already_used.insert_ident(module.path, *decl_ident,
	                               global_decl_visibility(decl))) {
		// the ident has already been analyzed.
		return {};
	}

	// inside the visitor below we can't simply exit the function, so we
	// mutate this instead.
	std::expected<void, UsageError> res{};

	auto visitor = [&](TypeExpression const &ty_expr) {
		// if this ident refers to an imported item, we add it to the list
		// of used items.
		if (auto ext = imported_item_path(ty_expr, module.path, module.imports)) {
			auto const &[import_path, import_ident] = *ext;
			Visibility const min_vis = [&] {
				if (std::holds_alternative<AbsoluteOrigin>(import_path.origin) ||
				    std::holds_alternative<RelativeOrigin>(import_path.origin)) {
					return Visibility::Package;
				}
				if (import_path.origin == module.path.origin) {
					return Visibility::Package;
				}
				return Visibility::Public;
			}();
			if (auto found =
			        already_used.get_name(import_path, ty_expr.ident.name())) {
				auto const &[found_ident, decl_vis] = *found;
				if (!ignore_visibility && decl_vis < min_vis) {
					res = std::unexpected(make_visibility_error(
					    decl_ident.has_value()
					        ? std::optional<std::pair<ModulePath, Ident>>{std::pair{
					              module.path, *decl_ident}}
					        : std::nullopt,
					    {import_path, found_ident}, min_vis, decl_vis));
				}
			} else {
				(void)to_analyze.insert_ident(import_path, import_ident, min_vis);
			}
		} else {
			// this ident refers to a local declaration, we analyze it
			// recursively. Look up a global decl with the same ident -
			// not just the same name, because it could be shadowed by a
			// local decl.
			GlobalDeclaration const *local_decl = nullptr;
			for (auto const &d : module.syntax.global_declarations) {
				if (auto ident = global_decl_ident(d.node_ref());
				    ident.has_value() && *ident == ty_expr.ident) {
					local_decl = &d.node_ref();
					break;
				}
			}
			if (local_decl != nullptr) {
				if (auto r = decl_usage_analysis(module, *local_decl, already_used,
				                                 to_analyze, ignore_visibility);
				    !r.has_value()) {
					res = std::unexpected(r.error());
				}
			}
		}
	};

	visit_ty_exprs_in_global_decl<true>(decl, visitor);

	return res;
}

}  // namespace detail

// -----------------------
// Usage analysis driver (pass/compile.rs fixpoint)
// -----------------------

/// The result of the usage-analysis fixpoint: all loaded modules and the
/// computed used items.
struct UsageAnalysis {
	std::vector<Module> modules;
	UsedItems used_items;
};

// fwd: retarget_idents is defined below but needed when loading modules
// (mirrors the Rust pipeline, where load_module calls retarget_idents).
inline void retarget_idents(TranslationUnit &module);

namespace detail {

/// Resolve + parse + retarget a module (mirrors `CompilationPass::
/// load_module` without condcomp and validation).
inline auto load_module_impl(ModulePath const &path, Resolver const &resolver)
    -> std::expected<TranslationUnit, Error> {
	auto source = resolver.resolve_source(path);
	if (!source.has_value()) {
		return std::unexpected(source.error().to_error());
	}
	auto parsed = parse_translation_unit(*source);
	if (!parsed.has_value()) {
		Diagnostic diag = std::move(parsed.error());
		diag = diag.with_module_path(to_string(path),
		                             resolver.display_name(path).value_or(""));
		return std::unexpected(diag.error);
	}
	TranslationUnit tu = std::move(*parsed);
	retarget_idents(tu);
	return tu;
}

}  // namespace detail

/// Compute the declarations used by the main module, by fixpoint traversal
/// over the modules resolved by `resolver`.
///
/// Entry points of the analysis are determined by `strip`:
/// * `KeepPipelineVisible`: the main module entry points (`@vertex` etc.);
/// * `KeepMainModule` or no stripping: all main module declarations;
/// * `Keep(names)`: the listed main module declarations.
///
/// If `strip` is `std::nullopt` (stripping disabled), all declarations of
/// every visited module are usage-analyzed. `ignore_visibility` corresponds
/// to `!options.visibility`. Mirrors the `compile` fixpoint loop of
/// pass/compile.rs.
inline auto analyze_usage(ModulePath const &main_path,
                          Resolver const &resolver,
                          std::optional<StrippingOptions> const &strip,
                          bool ignore_visibility)
    -> std::expected<UsageAnalysis, Error> {
	auto main_tu = detail::load_module_impl(main_path, resolver);
	if (!main_tu.has_value()) {
		return std::unexpected(main_tu.error());
	}

	// main entry points, with no visibility requirements (Private).
	std::unordered_map<Ident, Visibility> main_entrypoints;
	if (!strip.has_value() || std::holds_alternative<KeepMainModule>(*strip)) {
		for (auto const &decl : main_tu->global_declarations) {
			if (auto ident = detail::global_decl_ident(decl.node_ref())) {
				main_entrypoints.emplace(*ident, Visibility::Private);
			}
		}
	} else if (std::holds_alternative<KeepPipelineVisible>(*strip)) {
		for (auto const &ident : detail::entry_points(*main_tu)) {
			main_entrypoints.emplace(ident, Visibility::Private);
		}
	} else {
		auto const &names = std::get<std::vector<std::string>>(*strip);
		for (auto const &name : names) {
			auto ident = detail::decl_ident(*main_tu, name);
			if (!ident.has_value()) {
				return std::unexpected(UsageError{.kind = UsageError::Kind::NotFound,
				                                  .module = to_string(main_path),
				                                  .name = name,
				                                  .detail = ""}
				                           .to_error());
			}
			main_entrypoints.emplace(*ident, Visibility::Private);
		}
	}

	UsageAnalysis result;
	result.modules.push_back(Module::create(main_path, std::move(*main_tu)));

	UsedItems &used_items = result.used_items;
	UsedItems to_analyze;
	(void)to_analyze.insert_module(main_path, std::move(main_entrypoints));

	while (true) {
		UsedItems next_to_analyze;

		for (auto const &[path, items_to_analyze] : to_analyze.used_items) {
			ModulePath canonical = resolver.canonical_path(path);
			Module *module = nullptr;
			for (auto &m : result.modules) {
				if (m.path == canonical) {
					module = &m;
					break;
				}
			}
			if (module == nullptr) {
				auto tu = detail::load_module_impl(canonical, resolver);
				if (!tu.has_value()) {
					return std::unexpected(tu.error());
				}
				result.modules.push_back(Module::create(canonical, std::move(*tu)));
				module = &result.modules.back();
			}

			if (auto r = module_usage_analysis(*module, used_items, next_to_analyze,
			                                   ignore_visibility);
			    !r.has_value()) {
				return std::unexpected(r.error().to_error());
			}

			// when strip is disabled, all declarations in the module are
			// included so they must be usage-analyzed.
			if (!strip.has_value()) {
				for (auto const &decl : module->syntax.global_declarations) {
					if (auto ident = detail::global_decl_ident(decl.node_ref())) {
						if (auto r = usage_analysis(
						        *module, ident->name(),
						        detail::global_decl_visibility(decl.node_ref()), used_items,
						        next_to_analyze, ignore_visibility);
						    !r.has_value()) {
							return std::unexpected(r.error().to_error());
						}
					}
				}
			}

			for (auto const &[item, min_vis] : items_to_analyze) {
				if (auto r = usage_analysis(*module, item.name(), min_vis, used_items,
				                            next_to_analyze, ignore_visibility);
				    !r.has_value()) {
					return std::unexpected(r.error().to_error());
				}
			}
		}

		if (next_to_analyze.is_empty()) {
			break;
		}
		to_analyze = std::move(next_to_analyze);
	}

	return result;
}

// -----------------------
// retarget_idents (pass/retarget_idents.rs)
// -----------------------

namespace detail {

/// All built-in WGSL names as shared `Ident`s (wgsl-types idents.rs,
/// default features). Using these idents allows better use-count tracking.
[[nodiscard]] inline auto builtin_ident(std::string_view name)
    -> std::optional<Ident> {
	static std::unordered_map<std::string, Ident> const table = [] {
		static char const *const names[] = {
		    "__AbstractInt",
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
		    "u32",
		    "array",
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
		    "vec4",
		    "__frexp_result_f32",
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
		    "__atomic_compare_exchange_result",
		    "vec2i",
		    "vec3i",
		    "vec4i",
		    "vec2u",
		    "vec3u",
		    "vec4u",
		    "vec2f",
		    "vec3f",
		    "vec4f",
		    "vec2h",
		    "vec3h",
		    "vec4h",
		    "mat2x2f",
		    "mat2x3f",
		    "mat2x4f",
		    "mat3x2f",
		    "mat3x3f",
		    "mat3x4f",
		    "mat4x2f",
		    "mat4x3f",
		    "mat4x4f",
		    "mat2x2h",
		    "mat2x3h",
		    "mat2x4h",
		    "mat3x2h",
		    "mat3x3h",
		    "mat3x4h",
		    "mat4x2h",
		    "mat4x3h",
		    "mat4x4h",
		    "mat4x4h",
		    "read",
		    "write",
		    "read_write",
		    "function",
		    "private",
		    "workgroup",
		    "uniform",
		    "storage",
		    "immediate",
		    "rgba8unorm",
		    "rgba8snorm",
		    "rgba8uint",
		    "rgba8sint",
		    "rgba16uint",
		    "rgba16sint",
		    "rgba16float",
		    "r32uint",
		    "r32sint",
		    "r32float",
		    "rg32uint",
		    "rg32sint",
		    "rg32float",
		    "rgba32uint",
		    "rgba32sint",
		    "rgba32float",
		    "bgra8unorm",
		    "bitcast",
		    "all",
		    "any",
		    "select",
		    "arrayLength",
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
		    "dpdx",
		    "dpdxCoarse",
		    "dpdxFine",
		    "dpdy",
		    "dpdyCoarse",
		    "dpdyFine",
		    "fwidth",
		    "fwidthCoarse",
		    "fwidthFine",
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
		    "storageBarrier",
		    "textureBarrier",
		    "workgroupBarrier",
		    "workgroupUniformLoad",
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
		    "quadBroadcast",
		    "quadSwapDiagonal",
		    "quadSwapX",
		    "quadSwapY",
		};
		std::unordered_map<std::string, Ident> map;
		for (char const *n : names) {
			map.emplace(n, Ident::create(n));
		}
		return map;
	}();
	auto it = table.find(std::string(name));
	return it == table.end() ? std::optional<Ident>{} : it->second;
}

/// A lexical scope: a name -> ident map with a parent scope.
/// Mirrors `Scope`/`ScopeInner` (pass/retarget_idents.rs).
struct ScopeInner {
	std::unordered_map<std::string, Ident> local;
	std::shared_ptr<ScopeInner> parent;
};

struct Scope {
	std::shared_ptr<ScopeInner> inner;

	static auto create() -> Scope {
		return Scope{std::make_shared<ScopeInner>()};
	}

	[[nodiscard]] auto push() const -> Scope {
		return Scope{std::make_shared<ScopeInner>(ScopeInner{{}, inner})};
	}

	/// Find the ident bound to `name`, searching this scope then parents.
	[[nodiscard]] auto find(std::string const &name) const
	    -> std::optional<Ident> {
		if (auto it = inner->local.find(name); it != inner->local.end()) {
			return it->second;
		}
		if (inner->parent != nullptr) {
			return Scope{inner->parent}.find(name);
		}
		return std::nullopt;
	}

	/// Insert in scope; or if already present, retarget the ident.
	void insert(Ident &ident) {
		if (inner.use_count() != 1) {
			throw std::logic_error("Scope::insert: scope use-count > 1");
		}
		auto [it, inserted] = inner->local.emplace(ident.name(), ident);
		if (!inserted) {
			ident = it->second;
		}
	}
};

/// Retarget a type expression in scope: unqualified idents are canonicalized
/// to the ident of the declaration they refer to (or a builtin ident);
/// qualified paths are left alone. Then recurse into template arguments.
inline void retarget_ty(TypeExpression &ty, Scope const &scope) {
	if (!ty.path.has_value()) {
		if (auto id = scope.find(ty.ident.name())) {
			ty.ident = *id;
		} else if (auto builtin = builtin_ident(ty.ident.name())) {
			ty.ident = *builtin;
		}
	}
	if (ty.template_args.has_value()) {
		for (auto &arg : *ty.template_args) {
			visit_ty_exprs_in_expr<true>(
			    *arg.expression.node,
			    [&](TypeExpression &t) { retarget_ty(t, scope); });
		}
	}
}

/// Visit the binding ident (alias or item ident) of each flattened import.
template <typename F>
void for_each_import_binding(std::vector<ImportStatement> &imports, F &&f) {
	auto rec = [&](auto &&self, ImportContent &content) -> void {
		if (auto *item = std::get_if<ImportItem>(&content)) {
			f(item->rename.has_value() ? *item->rename : item->ident);
		} else {
			for (auto &import : std::get<ImportCollection>(content).imports) {
				self(self, import.content);
			}
		}
	};
	for (auto &import : imports) {
		rec(rec, import.content);
	}
}

/// Scope-aware retargeting of the statements of a compound, threading the
/// scope through nested statements (shadowing). Mirrors `retarget_stats`.
inline auto retarget_stats(std::vector<StatementNode> stats, Scope scope)
    -> Scope {
	auto rt = [&](TypeExpression &ty, Scope const &s) { retarget_ty(ty, s); };
	auto rt_attrs = [&](Attributes &attrs, Scope const &s) {
		visit_ty_exprs_in_attributes<false>(
		    attrs, [&](TypeExpression &ty) { retarget_ty(ty, s); });
	};
	auto rt_expr = [&](ExpressionNode &e, Scope const &s) {
		visit_ty_exprs_in_expr<false>(*e.node,
		                              [&](TypeExpression &ty) { rt(ty, s); });
	};
	auto rt_compound_attrs_only = [&](CompoundStatement &c, Scope const &s) {
		rt_attrs(c.attributes, s);
	};

	for (auto &stmt : stats) {
		std::visit(
		    [&](auto &v) {
			    using V = std::decay_t<decltype(v)>;
			    if constexpr (std::is_same_v<V, Void>) {
			    } else if constexpr (std::is_same_v<V, CompoundStatement>) {
				    rt_attrs(v.attributes, scope);
				    retarget_stats(v.statements, scope.push());
			    } else if constexpr (std::is_same_v<V, AssignmentStatement>) {
				    rt_attrs(v.attributes, scope);
				    rt_expr(v.lhs, scope);
				    rt_expr(v.rhs, scope);
			    } else if constexpr (std::is_same_v<V, IncrementStatement> ||
					                     std::is_same_v<V, DecrementStatement>) {
				    rt_attrs(v.attributes, scope);
				    rt_expr(v.expression, scope);
			    } else if constexpr (std::is_same_v<V, IfStatement>) {
				    rt_attrs(v.attributes, scope);
				    rt_expr(v.if_clause.expression, scope);
				    rt_compound_attrs_only(v.if_clause.body, scope);
				    for (auto &clause : v.else_if_clauses) {
					    rt_expr(clause.expression, scope);
					    rt_compound_attrs_only(clause.body, scope);
				    }
				    if (v.else_clause.has_value()) {
					    rt_compound_attrs_only(v.else_clause->body, scope);
				    }
				    retarget_stats(v.if_clause.body.statements, scope.push());
				    for (auto &clause : v.else_if_clauses) {
					    retarget_stats(clause.body.statements, scope.push());
				    }
				    if (v.else_clause.has_value()) {
					    retarget_stats(v.else_clause->body.statements, scope.push());
				    }
			    } else if constexpr (std::is_same_v<V, SwitchStatement>) {
				    rt_attrs(v.attributes, scope);
				    rt_expr(v.expression, scope);
				    rt_attrs(v.body_attributes, scope);
				    for (auto &clause : v.clauses) {
					    rt_attrs(clause.attributes, scope);
					    for (auto &sel : clause.case_selectors) {
						    if (auto *expr = std::get_if<ExpressionNode>(&sel)) {
							    rt_expr(*expr, scope);
						    }
					    }
					    rt_compound_attrs_only(clause.body, scope);
				    }
				    for (auto &clause : v.clauses) {
					    retarget_stats(clause.body.statements, scope.push());
				    }
			    } else if constexpr (std::is_same_v<V, LoopStatement>) {
				    rt_attrs(v.attributes, scope);
				    rt_attrs(v.body.attributes, scope);
				    Scope body_scope = retarget_stats(v.body.statements, scope.push());
				    // continuing, if present, must be the last statement of
				    // the loop body and therefore has access to the scope at
				    // the end of the body.
				    if (v.continuing.has_value()) {
					    rt_attrs(v.continuing->attributes, body_scope);
					    rt_attrs(v.continuing->body.attributes, body_scope);
					    Scope cont_scope = retarget_stats(v.continuing->body.statements,
							                                  body_scope.push());
					    // break-if, if present, must be the last statement
					    // of the continuing body and therefore has access
					    // to the scope at the end of the body.
					    if (v.continuing->break_if.has_value()) {
						    auto &bi = *v.continuing->break_if;
						    rt_attrs(bi.attributes, cont_scope);
						    rt_expr(bi.expression, cont_scope);
					    }
				    }
			    } else if constexpr (std::is_same_v<V, ForStatement>) {
				    rt_attrs(v.attributes, scope);
				    Scope for_scope =
				        v.initializer.has_value()
						        ? retarget_stats(std::vector<StatementNode>{*v.initializer},
						                         scope.push())
						        : scope.push();
				    if (v.condition.has_value()) {
					    rt_expr(*v.condition, for_scope);
				    }
				    rt_attrs(v.body.attributes, for_scope);
				    if (v.update.has_value()) {
					    retarget_stats(std::vector<StatementNode>{*v.update},
							               for_scope.push());
				    }
				    retarget_stats(v.body.statements, std::move(for_scope));
			    } else if constexpr (std::is_same_v<V, WhileStatement>) {
				    rt_attrs(v.attributes, scope);
				    rt_expr(v.condition, scope);
				    rt_attrs(v.body.attributes, scope);
				    retarget_stats(v.body.statements, scope.push());
			    } else if constexpr (std::is_same_v<V, BreakStatement> ||
					                     std::is_same_v<V, ContinueStatement> ||
					                     std::is_same_v<V, DiscardStatement>) {
				    rt_attrs(v.attributes, scope);
			    } else if constexpr (std::is_same_v<V, ReturnStatement>) {
				    rt_attrs(v.attributes, scope);
				    if (v.expression.has_value()) {
					    rt_expr(*v.expression, scope);
				    }
			    } else if constexpr (std::is_same_v<V, FunctionCallStatement>) {
				    rt_attrs(v.attributes, scope);
				    retarget_ty(v.call.ty, scope);
				    for (auto &arg : v.call.arguments) {
					    rt_expr(arg, scope);
				    }
			    } else if constexpr (std::is_same_v<V, ConstAssert>) {
				    rt_attrs(v.attributes, scope);
				    rt_expr(v.expression, scope);
			    } else if constexpr (std::is_same_v<V, Declaration>) {
				    rt_attrs(v.attributes, scope);
				    if (v.ty.has_value()) {
					    retarget_ty(*v.ty, scope);
				    }
				    if (v.initializer.has_value()) {
					    rt_expr(*v.initializer, scope);
				    }
				    scope.insert(v.ident);
			    }
		    },
		    *stmt.node);
	}
	return scope;
}

}  // namespace detail

/// Make all identifiers that point to the same declaration refer to the same
/// `Ident`.
///
/// Retargets local references to the local declaration ident and global
/// references to the global declaration ident, by keeping track of the local
/// declarations scope. Same-scope declarations with the same name (only
/// valid with `@if` conditional declarations) share the same ident.
/// Mirrors `retarget_idents` (pass/retarget_idents.rs).
inline void retarget_idents(TranslationUnit &module) {
	using detail::retarget_ty;
	using detail::Scope;

	Scope scope = Scope::create();

	// import bindings are inserted first (they can shadow globals).
	detail::for_each_import_binding(module.imports,
	                                [&](Ident &ident) { scope.insert(ident); });

	// due to hoisting, all global decl idents are visible at module scope.
	for (auto &decl : module.global_declarations) {
		std::visit(
		    [&](auto &v) {
			    using V = std::decay_t<decltype(v)>;
			    if constexpr (std::is_same_v<V, Declaration> ||
					              std::is_same_v<V, TypeAlias> ||
					              std::is_same_v<V, Struct> ||
					              std::is_same_v<V, Function>) {
				    scope.insert(v.ident);
			    }
		    },
		    *decl.node);
	}

	for (auto &decl : module.global_declarations) {
		std::visit(
		    [&](auto &v) {
			    using V = std::decay_t<decltype(v)>;
			    auto retarget = [&](TypeExpression &ty) { retarget_ty(ty, scope); };
			    if constexpr (std::is_same_v<V, Void>) {
			    } else if constexpr (std::is_same_v<V, Declaration>) {
				    detail::visit_ty_exprs_in_attributes<false>(v.attributes, retarget);
				    if (v.ty.has_value()) {
					    detail::visit_ty_exprs_in_ty<false>(*v.ty, retarget);
				    }
				    if (v.initializer.has_value()) {
					    detail::visit_ty_exprs_in_expr<false>(*v.initializer->node,
							                                      retarget);
				    }
			    } else if constexpr (std::is_same_v<V, TypeAlias>) {
				    detail::visit_ty_exprs_in_attributes<false>(v.attributes, retarget);
				    detail::visit_ty_exprs_in_ty<false>(v.ty, retarget);
			    } else if constexpr (std::is_same_v<V, Struct>) {
				    detail::visit_ty_exprs_in_attributes<false>(v.attributes, retarget);
				    for (auto &member : v.members) {
					    detail::visit_ty_exprs_in_attributes<false>(
					        member.node->attributes, retarget);
					    detail::visit_ty_exprs_in_ty<false>(member.node->ty, retarget);
				    }
			    } else if constexpr (std::is_same_v<V, Function>) {
				    Scope fn_scope = scope.push();
				    auto rt_fn = [&](TypeExpression &ty) { retarget_ty(ty, fn_scope); };
				    detail::visit_ty_exprs_in_attributes<false>(v.attributes, rt_fn);
				    for (auto &param : v.parameters) {
					    detail::visit_ty_exprs_in_attributes<false>(param.attributes,
							                                            rt_fn);
					    detail::visit_ty_exprs_in_ty<false>(param.ty, rt_fn);
				    }
				    detail::visit_ty_exprs_in_attributes<false>(v.return_attributes,
						                                            rt_fn);
				    if (v.return_type.has_value()) {
					    detail::visit_ty_exprs_in_ty<false>(*v.return_type, rt_fn);
				    }
				    detail::visit_ty_exprs_in_attributes<false>(v.body.attributes,
						                                            rt_fn);
				    Scope body_scope = fn_scope.push();
				    for (auto &param : v.parameters) {
					    body_scope.insert(param.ident);
				    }
				    detail::retarget_stats(v.body.statements, std::move(body_scope));
			    } else if constexpr (std::is_same_v<V, ConstAssert>) {
				    detail::visit_ty_exprs_in_attributes<false>(v.attributes, retarget);
				    detail::visit_ty_exprs_in_expr<false>(*v.expression.node, retarget);
			    } else if constexpr (std::is_same_v<V, CompoundGlobalDeclaration>) {
				    detail::visit_ty_exprs_in_attributes<false>(v.attributes, retarget);
				    for (auto &d : v.body) {
					    detail::visit_ty_exprs_in_global_decl<false>(*d.node, retarget);
				    }
			    }
		    },
		    *decl.node);
	}
}

// -----------------------
// retarget_modules (pass/retarget_idents.rs)
// -----------------------

namespace detail {

/// Retarget one type expression to point at the defining declaration,
/// following public-import re-export chains. Mirrors the inner `retarget_ty`
/// of `retarget_modules`.
inline void retarget_module_ty(
    TypeExpression &ty,
    ModulePath const &module_path,
    Imports const &module_imports,
    std::unordered_map<Ident, Visibility> const &module_idents,
    std::vector<Module const *> const &other_modules,
    Resolver const &resolver) {
	// first the recursive call on template arguments
	if (ty.template_args.has_value()) {
		for (auto &arg : *ty.template_args) {
			visit_ty_exprs_in_expr<false>(
			    *arg.expression.node, [&](TypeExpression &t) {
				    retarget_module_ty(t, module_path, module_imports, module_idents,
						                   other_modules, resolver);
			    });
		}
	}

	auto ext = imported_item_path(ty, module_path, module_imports);
	if (!ext.has_value()) {
		return;
	}
	ModulePath import_path = resolver.canonical_path(ext->first);
	Ident import_ident = ext->second;

	// because of re-exports, we may have to look up the import module in a
	// loop.
	while (true) {
		if (import_path == module_path) {
			// the import path points to a local decl; this is a special
			// case but does the same as the code below, because the
			// current module is not stored in `other_modules`.
			std::optional<Ident> found;
			for (auto const &[ident, vis] : module_idents) {
				(void)vis;
				if (ident.name() == import_ident.name()) {
					found = ident;
					break;
				}
			}
			if (found.has_value()) {
				// we found a declaration with the right name.
				ty.path = std::nullopt;
				ty.ident = *found;
				return;
			}
			if (auto item = imports_find(module_imports, ty.ident.name())) {
				// there is no declaration with this name, but there is a
				// re-export: loop again with a new path and ident.
				import_path = resolver.canonical_path(item->second->path);
				import_ident = item->second->ident;
			} else {
				return;  // no declaration: leave the type expression alone
			}
		} else {
			Module const *import_module = nullptr;
			for (auto *m : other_modules) {
				if (m->path == import_path) {
					import_module = m;
					break;
				}
			}
			if (import_module == nullptr) {
				return;  // no importable module: leave it alone
			}
			if (auto ident = decl_ident(import_module->syntax, import_ident.name())) {
				// we found a declaration with the right name.
				ty.path = std::nullopt;
				ty.ident = *ident;
				return;
			}
			if (auto item =
			        imports_find(import_module->imports, import_ident.name())) {
				// re-export: loop again with a new path and ident.
				import_path = resolver.canonical_path(item->second->path);
				import_ident = item->second->ident;
			} else {
				return;  // no declaration: leave the type expression alone
			}
		}
	}
}

}  // namespace detail

/// Retarget used identifiers to point at the corresponding declaration.
///
/// Called after usage analysis: only declarations listed in `used_items` are
/// retargeted. Type expression paths are rewritten to point at the defining
/// declaration, following public-import re-export chains. Mirrors
/// `retarget_modules` (pass/retarget_idents.rs).
inline void retarget_modules(std::vector<Module> &modules,
                             UsedItems const &used_items,
                             Resolver const &resolver) {
	for (std::size_t i = 0; i < modules.size(); ++i) {
		// gather pointers to the other modules (avoids double borrows)
		std::vector<Module const *> other_modules;
		other_modules.reserve(modules.size() - 1);
		for (std::size_t j = 0; j < modules.size(); ++j) {
			if (j != i) {
				other_modules.push_back(&modules[j]);
			}
		}

		Module &module = modules[i];
		auto const *module_used_items = used_items.get_module(module.path);
		if (module_used_items == nullptr) {
			continue;  // missing module in used items: nothing to retarget
		}

		for (auto &decl : module.syntax.global_declarations) {
			// we only retarget used declarations; other declarations are
			// not checked.
			if (auto ident = detail::global_decl_ident(decl.node_ref());
			    ident.has_value() &&
			    module_used_items->find(*ident) == module_used_items->end()) {
				continue;
			}
			detail::visit_ty_exprs_in_global_decl<false>(
			    *decl.node, [&](TypeExpression &ty) {
				    detail::retarget_module_ty(ty, module.path, module.imports,
						                           *module_used_items, other_modules,
						                           resolver);
			    });
		}
	}
}

}  // namespace wesl
