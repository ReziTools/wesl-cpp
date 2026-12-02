// Conditional translation pass: evaluates @if/@elif/@else attributes and
// eliminates the branches that evaluate to false.
//
// Ported from wesl-rs crates/wesl/src/pass/condcomp.rs.
//
// * expressions in @if/@elif are restricted to `true`/`false` literals,
//   parentheses, `!`, `&&`, `||` and feature identifiers; anything else is an
//   `InvalidExpression` error, and an identifier with template arguments is
//   an `InvalidFeatureFlag` error
// * feature flags are looked up in `Features::flags`, falling back to
//   `Features::default_feature`: Enable -> true, Disable -> false,
//   Keep -> left unevaluated, Error -> `UnexpectedFeatureFlag`
// * at most one @if/@elif/@else per node (`DuplicateIf`), and @elif/@else
//   must follow a sibling @if/@elif (`NoPrecedingIf`)
// * an @if(true) (or resolved equivalent) decorating a compound statement or
//   compound global declaration is flattened: the braces are removed and the
//   children spliced into the parent list, recursively
// * processing order: remove_voids, imports, global directives, global
//   declarations, then struct members, function parameters and statements
//   (including switch clauses, loop continuing/break if, and for
//   initializer/update)
#pragma once

#include "wesl/display.hpp"  // for to_string, remove_voids
#include "wesl/error.hpp"    // for CondCompError, Error
#include "wesl/options.hpp"  // for Feature, Features
#include "wesl/syntax.hpp"   // for the syntax tree

#include <algorithm>
#include <cstddef>
#include <expected>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace wesl {
namespace detail {

// -----------------------
// Attribute access helpers (the Rust `SyntaxNode::attributes_mut` trait)
// -----------------------

/// A `Void` node has no attributes; return a shared empty list so that
/// generic code over the `Statement`/`GlobalDeclaration` variants compiles.
/// The list is never populated (and `condcomp` removes `Void` nodes before
/// walking the tree), so a per-thread instance is enough to keep concurrent
/// compilations from sharing mutable state.
inline auto condcomp_attributes_of(Void &) -> Attributes & {
	static thread_local Attributes empty;
	return empty;
}

inline auto condcomp_attributes_of(ImportStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(DiagnosticDirective &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(EnableDirective &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(RequiresDirective &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(Declaration &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(TypeAlias &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(Struct &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(Function &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(ConstAssert &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(CompoundGlobalDeclaration &n)
    -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(CompoundStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(AssignmentStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(IncrementStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(DecrementStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(IfStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(SwitchStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(SwitchClause &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(LoopStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(ContinuingStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(BreakIfStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(ForStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(WhileStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(BreakStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(ContinueStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(ReturnStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(DiscardStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(FunctionCallStatement &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(StructMember &n) -> Attributes & {
	return n.attributes;
}
inline auto condcomp_attributes_of(FormalParameter &n) -> Attributes & {
	return n.attributes;
}

/// Variant nodes delegate to the active alternative.
template <typename... Ts>
auto condcomp_attributes_of(std::variant<Ts...> &v) -> Attributes & {
	return std::visit(
	    [](auto &alt) -> Attributes & { return condcomp_attributes_of(alt); }, v);
}

/// Spanned nodes delegate to their inner node.
template <typename T>
auto condcomp_attributes_of(Spanned<T> &n) -> Attributes & {
	return condcomp_attributes_of(*n.node);
}

// -----------------------
// Expression evaluation
// -----------------------

inline Expression const COND_EXPR_TRUE = Expression{LiteralExpression{true}};
inline Expression const COND_EXPR_FALSE = Expression{LiteralExpression{false}};

/// Whether `expr` is the `true` literal. (Only comparisons against the
/// `true`/`false` literals are needed by the algorithm, and not all
/// `Expression` alternatives are equality-comparable.)
inline auto cond_expr_is_true(Expression const &expr) -> bool {
	auto const *lit = std::get_if<LiteralExpression>(&expr);
	return lit != nullptr && std::holds_alternative<bool>(*lit) &&
	       std::get<bool>(*lit);
}

/// Whether `expr` is the `false` literal.
inline auto cond_expr_is_false(Expression const &expr) -> bool {
	auto const *lit = std::get_if<LiteralExpression>(&expr);
	return lit != nullptr && std::holds_alternative<bool>(*lit) &&
	       !std::get<bool>(*lit);
}

inline auto eval_attr(ExpressionNode const &expr, Features const &features)
    -> std::expected<Expression, Error>;

inline auto eval_attr_impl(Expression const &expr, Features const &features)
    -> std::expected<Expression, Error> {
	auto eval_rec =
	    [&](ExpressionNode const &e) -> std::expected<Expression, Error> {
		return eval_attr(e, features);
	};

	if (auto const *lit = std::get_if<LiteralExpression>(&expr)) {
		if (std::holds_alternative<bool>(*lit)) {
			return expr;
		}
		return std::unexpected(
		    make_error(CondCompError::InvalidExpression, to_string(expr)));
	}
	if (auto const *paren = std::get_if<ParenthesizedExpression>(&expr)) {
		auto inner = eval_rec(paren->expression);
		if (!inner) {
			return std::unexpected(inner.error());
		}
		if (std::holds_alternative<BinaryExpression>(*inner)) {
			return Expression{ParenthesizedExpression{
			    ExpressionNode{std::move(*inner), paren->expression.span}}};
		}
		return std::move(*inner);
	}
	if (auto const *unary = std::get_if<UnaryExpression>(&expr)) {
		auto operand = eval_rec(unary->operand);
		if (!operand) {
			return std::unexpected(operand.error());
		}
		if (unary->operator_ == UnaryOperator::LogicalNegation) {
			if (cond_expr_is_true(*operand)) {
				return COND_EXPR_FALSE;
			}
			if (cond_expr_is_false(*operand)) {
				return COND_EXPR_TRUE;
			}
			return expr;
		}
		return std::unexpected(
		    make_error(CondCompError::InvalidExpression, to_string(expr)));
	}
	if (auto const *binary = std::get_if<BinaryExpression>(&expr)) {
		auto left = eval_rec(binary->left);
		if (!left) {
			return std::unexpected(left.error());
		}
		auto right = eval_rec(binary->right);
		if (!right) {
			return std::unexpected(right.error());
		}
		bool const l_true = cond_expr_is_true(*left);
		bool const l_false = cond_expr_is_false(*left);
		bool const r_true = cond_expr_is_true(*right);
		bool const r_false = cond_expr_is_false(*right);
		switch (binary->operator_) {
			case BinaryOperator::ShortCircuitOr:
				if (l_true || r_true) {
					return COND_EXPR_TRUE;
				}
				if (l_false && r_false) {
					return std::move(*left);  // false
				}
				if (l_false) {
					return std::move(*right);
				}
				if (r_false) {
					return std::move(*left);
				}
				return Expression{BinaryExpression{
				    .operator_ = binary->operator_,
				    .left = ExpressionNode{std::move(*left), binary->left.span},
				    .right = ExpressionNode{std::move(*right), binary->right.span}}};
			case BinaryOperator::ShortCircuitAnd:
				if (l_true && r_true) {
					return std::move(*left);  // true
				}
				if (l_false || r_false) {
					return COND_EXPR_FALSE;
				}
				if (l_true) {
					return std::move(*right);
				}
				if (r_true) {
					return std::move(*left);
				}
				return Expression{BinaryExpression{
				    .operator_ = binary->operator_,
				    .left = ExpressionNode{std::move(*left), binary->left.span},
				    .right = ExpressionNode{std::move(*right), binary->right.span}}};
			default:
				return std::unexpected(
				    make_error(CondCompError::InvalidExpression, to_string(expr)));
		}
	}
	if (auto const *ty = std::get_if<TypeExpression>(&expr)) {
		if (ty->template_args.has_value()) {
			return std::unexpected(
			    make_error(CondCompError::InvalidFeatureFlag, to_string(*ty)));
		}
		auto it = features.flags.find(ty->ident.name());
		Feature const feat =
		    it != features.flags.end() ? it->second : features.default_feature;
		switch (feat) {
			case Feature::Enable:
				return COND_EXPR_TRUE;
			case Feature::Disable:
				return COND_EXPR_FALSE;
			case Feature::Keep:
				return expr;
			case Feature::Error:
				return std::unexpected(
				    make_error(CondCompError::UnexpectedFeatureFlag, ty->ident.name()));
		}
	}
	return std::unexpected(
	    make_error(CondCompError::InvalidExpression, to_string(expr)));
}

inline auto eval_attr(ExpressionNode const &expr, Features const &features)
    -> std::expected<Expression, Error> {
	return eval_attr_impl(*expr.node, features);
}

// -----------------------
// If/elif/else chain state machine
// -----------------------

/// Find the single @if/@elif/@else attribute of a node, or error with
/// `DuplicateIf` if there are several. Returns nullptr if there is none.
inline auto get_single_attr(Attributes &attrs)
    -> std::expected<AttributeNode *, Error> {
	AttributeNode *found = nullptr;
	for (auto &attr : attrs) {
		if (is_condcomp(*attr.node)) {
			if (found != nullptr) {
				return std::unexpected(make_error(CondCompError::DuplicateIf));
			}
			found = &attr;
		}
	}
	return found;
}

/// Whether the node still has an unresolved @if/@elif/@else attribute,
/// e.g. because its feature flag is set to `Feature::Keep`.
template <typename N>
auto has_condcomp_attr(N &node) -> bool {
	return std::ranges::any_of(condcomp_attributes_of(node),
	                           [](AttributeNode const &attr) -> bool {
		                           return is_condcomp(*attr.node);
	                           });
}

/// Conditional state of a syntax node.
struct NodeEval {
	/// Whether the syntax node has an if, elif or else attribute.
	bool has_condcomp = false;
	/// Whether the node evaluates to false and is removed,
	/// e.g. `@if(false)` or `@if(true) ... @else`.
	bool is_false = false;
	/// Whether this node, or a previous node in the if/elif chain, evaluates
	/// to true. All following elif/else nodes in the chain therefore
	/// evaluate to false.
	bool chain_has_true = false;
};

inline auto eval_if_attr_impl(Attributes &attrs,
                              NodeEval &prev,
                              Features const &features)
    -> std::expected<void, Error> {
	auto attr_res = get_single_attr(attrs);
	if (!attr_res) {
		return std::unexpected(attr_res.error());
	}
	AttributeNode *attr = *attr_res;
	if (attr != nullptr) {
		// Note: the Rust code assigns `prev.has_condcomp` before these checks,
		// which would make them unreachable; the intended (and specified)
		// behavior is to test whether the *previous* sibling had a
		// condcomp attribute.
		bool const prev_had_condcomp = prev.has_condcomp;
		prev.has_condcomp = true;
		if (auto *if_attr = std::get_if<IfAttr>(&*attr->node)) {
			auto ev = eval_attr(if_attr->condition, features);
			if (!ev) {
				return std::unexpected(ev.error());
			}
			*if_attr->condition.node = std::move(*ev);
			// a new `if` starts a new if/elif/else chain
			prev.chain_has_true = false;
		} else if (auto *elif_attr = std::get_if<ElifAttr>(&*attr->node)) {
			if (!prev_had_condcomp) {
				return std::unexpected(make_error(CondCompError::NoPrecedingIf));
			}
			auto ev = eval_attr(elif_attr->condition, features);
			if (!ev) {
				return std::unexpected(ev.error());
			}
			*elif_attr->condition.node = std::move(*ev);
		} else if (std::holds_alternative<ElseAttr>(*attr->node) &&
		           !prev_had_condcomp) {
			return std::unexpected(make_error(CondCompError::NoPrecedingIf));
		}
	} else {
		prev.has_condcomp = false;
	}

	bool is_false = false;

	Attributes kept;
	kept.reserve(attrs.size());
	for (auto &a : attrs) {
		bool remove_attr = false;
		Attribute &attr_value = *a.node;
		if (auto *if_attr = std::get_if<IfAttr>(&attr_value)) {
			if (cond_expr_is_true(*if_attr->condition.node)) {
				remove_attr = true;
				prev.chain_has_true = true;
			} else if (cond_expr_is_false(*if_attr->condition.node)) {
				is_false = true;
			}
		} else if (auto *elif_attr = std::get_if<ElifAttr>(&attr_value)) {
			if (prev.chain_has_true ||
			    cond_expr_is_false(*elif_attr->condition.node)) {
				// a previous node was chosen, delete the whole node
				is_false = true;
			} else if (cond_expr_is_true(*elif_attr->condition.node)) {
				if (prev.is_false) {
					// the previous node is false and is deleted, so
					// elif(true) can be removed
					remove_attr = true;
				} else {
					// the previous node is undecided, but elif(true) can
					// become else
					attr_value = ElseAttr{};
				}
				prev.chain_has_true = true;
			} else if (prev.is_false) {
				// the previous node is false and is deleted, elif becomes if
				attr_value = IfAttr{elif_attr->condition};
			}
		} else if (std::holds_alternative<ElseAttr>(attr_value)) {
			if (prev.chain_has_true) {
				// a previous node was chosen, delete the whole node
				is_false = true;
			} else if (prev.is_false) {
				// the previous node was deleted, delete this attribute
				remove_attr = true;
				prev.chain_has_true = true;
			}
		} else {
			// we keep non-condcomp attributes
			kept.push_back(std::move(a));
			continue;
		}
		if (!remove_attr) {
			kept.push_back(std::move(a));
		}
	}
	attrs = std::move(kept);

	prev.is_false = is_false;
	return {};
}

/// Evaluate the @if/@elif/@else attribute of a node, updating the chain
/// state `prev` and removing/keeping/rewriting the attribute in place.
template <typename N>
auto eval_if_attr(N &node, NodeEval &prev, Features const &features)
    -> std::expected<void, Error> {
	return eval_if_attr_impl(condcomp_attributes_of(node), prev, features);
}

/// Evaluate an optional node (loop `continuing`, `break if`, for-loop
/// initializer/update), removing it when it evaluates to false.
template <typename T>
auto eval_opt_attr(std::optional<T> &opt_node,
                   NodeEval &prev,
                   Features const &features) -> std::expected<void, Error> {
	if (opt_node.has_value()) {
		auto res = eval_if_attr(*opt_node, prev, features);
		if (!res) {
			return std::unexpected(res.error());
		}
		if (prev.is_false) {
			opt_node.reset();
		}
	}
	return {};
}

/// Evaluate a list of sibling nodes as an if/elif/else chain, physically
/// removing the nodes that evaluate to false. Returns the chain state after
/// the last node.
template <typename T>
auto eval_if_attrs(std::vector<T> &nodes, Features const &features)
    -> std::expected<NodeEval, Error> {
	NodeEval prev;
	std::optional<Error> err;

	std::vector<T> kept;
	kept.reserve(nodes.size());
	for (auto &node : nodes) {
		auto res = eval_if_attr(node, prev, features);
		if (!res && !err.has_value()) {
			err = res.error();
		}
		if (!prev.is_false) {
			kept.push_back(std::move(node));
		}
	}
	nodes = std::move(kept);

	if (err.has_value()) {
		return std::unexpected(std::move(*err));
	}
	return prev;
}

// -----------------------
// Statements
// -----------------------

auto stmt_rec(std::vector<StatementNode> &stmts, Features const &feats)
    -> std::expected<NodeEval, Error>;

inline auto rec_eval_inside_stmt(StatementNode &stmt, Features const &feats)
    -> std::expected<void, Error> {
	Statement &s = *stmt.node;
	if (auto *compound = std::get_if<CompoundStatement>(&s)) {
		auto res = stmt_rec(compound->statements, feats);
		if (!res) {
			return std::unexpected(res.error());
		}
	} else if (auto *if_stmt = std::get_if<IfStatement>(&s)) {
		auto res = stmt_rec(if_stmt->if_clause.body.statements, feats);
		if (!res) {
			return std::unexpected(res.error());
		}
		for (auto &elif : if_stmt->else_if_clauses) {
			auto r = stmt_rec(elif.body.statements, feats);
			if (!r) {
				return std::unexpected(r.error());
			}
		}
		if (if_stmt->else_clause.has_value()) {
			auto r = stmt_rec(if_stmt->else_clause->body.statements, feats);
			if (!r) {
				return std::unexpected(r.error());
			}
		}
	} else if (auto *switch_stmt = std::get_if<SwitchStatement>(&s)) {
		auto res = eval_if_attrs(switch_stmt->clauses, feats);
		if (!res) {
			return std::unexpected(res.error());
		}
		for (auto &clause : switch_stmt->clauses) {
			auto r = stmt_rec(clause.body.statements, feats);
			if (!r) {
				return std::unexpected(r.error());
			}
		}
	} else if (auto *loop = std::get_if<LoopStatement>(&s)) {
		auto prev_res = stmt_rec(loop->body.statements, feats);
		if (!prev_res) {
			return std::unexpected(prev_res.error());
		}
		NodeEval prev = *prev_res;
		auto res = eval_opt_attr(loop->continuing, prev, feats);
		if (!res) {
			return std::unexpected(res.error());
		}
		if (loop->continuing.has_value()) {
			auto r = stmt_rec(loop->continuing->body.statements, feats);
			if (!r) {
				return std::unexpected(r.error());
			}
			auto r2 = eval_opt_attr(loop->continuing->break_if, prev, feats);
			if (!r2) {
				return std::unexpected(r2.error());
			}
		}
		auto r = stmt_rec(loop->body.statements, feats);
		if (!r) {
			return std::unexpected(r.error());
		}
	} else if (auto *for_stmt = std::get_if<ForStatement>(&s)) {
		for (auto *header : {&for_stmt->initializer, &for_stmt->update}) {
			NodeEval prev;
			auto res = eval_opt_attr(*header, prev, feats);
			if (!res) {
				return std::unexpected(res.error());
			}
		}
		if (for_stmt->initializer.has_value()) {
			auto res = rec_eval_inside_stmt(*for_stmt->initializer, feats);
			if (!res) {
				return std::unexpected(res.error());
			}
		}
		if (for_stmt->update.has_value()) {
			auto res = rec_eval_inside_stmt(*for_stmt->update, feats);
			if (!res) {
				return std::unexpected(res.error());
			}
		}
		auto res = stmt_rec(for_stmt->body.statements, feats);
		if (!res) {
			return std::unexpected(res.error());
		}
	} else if (auto *while_stmt = std::get_if<WhileStatement>(&s)) {
		auto res = stmt_rec(while_stmt->body.statements, feats);
		if (!res) {
			return std::unexpected(res.error());
		}
	}
	return {};
}

/// Evaluate the @if/@elif/@else chains of a statement list, flattening
/// compound statements whose condition evaluated to true.
inline auto stmt_rec(std::vector<StatementNode> &stmts, Features const &feats)
    -> std::expected<NodeEval, Error> {
	NodeEval prev;

	std::size_t i = 0;
	while (i < stmts.size()) {
		StatementNode &node = stmts[i];
		auto res = eval_if_attr(node, prev, feats);
		if (!res) {
			return std::unexpected(res.error());
		}
		if (auto *compound = std::get_if<CompoundStatement>(&*node.node);
		    compound != nullptr && prev.has_condcomp && !prev.is_false &&
		    !has_condcomp_attr(node)) {
			// replace the compound statement with its contents
			std::vector<StatementNode> body = std::move(compound->statements);
			auto rec_res = stmt_rec(body, feats);
			if (!rec_res) {
				return std::unexpected(rec_res.error());
			}
			std::size_t const n = body.size();
			stmts.erase(stmts.begin() + static_cast<std::ptrdiff_t>(i));
			stmts.insert(stmts.begin() + static_cast<std::ptrdiff_t>(i),
			             std::make_move_iterator(body.begin()),
			             std::make_move_iterator(body.end()));
			i += n;
		} else if (prev.is_false) {
			stmts.erase(stmts.begin() + static_cast<std::ptrdiff_t>(i));
		} else {
			auto inside = rec_eval_inside_stmt(node, feats);
			if (!inside) {
				return std::unexpected(inside.error());
			}
			++i;
		}
	}

	return prev;
}

inline auto stmt_eval_if_attrs(std::vector<StatementNode> &statements,
                               Features const &features)
    -> std::expected<void, Error> {
	auto res = stmt_rec(statements, features);
	if (!res) {
		return std::unexpected(res.error());
	}
	return {};
}

/// Evaluate the @if/@elif/@else chains of a global declaration list,
/// flattening compound global declarations whose condition evaluated to
/// true.
inline auto eval_flatten_compound(std::vector<GlobalDeclarationNode> &decls,
                                  Features const &features)
    -> std::expected<void, Error> {
	NodeEval prev;

	std::size_t i = 0;
	while (i < decls.size()) {
		GlobalDeclarationNode &node = decls[i];
		auto res = eval_if_attr(node, prev, features);
		if (!res) {
			return std::unexpected(res.error());
		}
		if (auto *compound = std::get_if<CompoundGlobalDeclaration>(&*node.node);
		    compound != nullptr && prev.has_condcomp && !prev.is_false &&
		    !has_condcomp_attr(node)) {
			// replace the compound declaration with its contents
			std::vector<GlobalDeclarationNode> body = std::move(compound->body);
			auto rec_res = eval_flatten_compound(body, features);
			if (!rec_res) {
				return std::unexpected(rec_res.error());
			}
			std::size_t const n = body.size();
			decls.erase(decls.begin() + static_cast<std::ptrdiff_t>(i));
			decls.insert(decls.begin() + static_cast<std::ptrdiff_t>(i),
			             std::make_move_iterator(body.begin()),
			             std::make_move_iterator(body.end()));
			i += n;
		} else if (prev.is_false) {
			decls.erase(decls.begin() + static_cast<std::ptrdiff_t>(i));
		} else {
			++i;
		}
	}

	return {};
}

}  // namespace detail

/// Run the conditional translation phase, eliminating unused code branches.
///
/// On success returns a default-constructed `std::expected`; on failure
/// returns the `Error` (a `CondComp` error) of the first problem found.
[[nodiscard]] inline auto condcomp(TranslationUnit &module,
                                   Features const &features)
    -> std::expected<void, Error> {
	remove_voids(module);

	if (auto res = detail::eval_if_attrs(module.imports, features); !res) {
		return std::unexpected(res.error());
	}
	if (auto res = detail::eval_if_attrs(module.global_directives, features);
	    !res) {
		return std::unexpected(res.error());
	}
	if (auto res =
	        detail::eval_flatten_compound(module.global_declarations, features);
	    !res) {
		return std::unexpected(res.error());
	}

	for (auto &decl : module.global_declarations) {
		if (auto *strukt = std::get_if<Struct>(&*decl.node)) {
			if (auto res = detail::eval_if_attrs(strukt->members, features); !res) {
				return std::unexpected(res.error());
			}
		} else if (auto *fn = std::get_if<Function>(&*decl.node)) {
			if (auto res = detail::eval_if_attrs(fn->parameters, features); !res) {
				return std::unexpected(res.error());
			}
			if (auto res = detail::stmt_eval_if_attrs(fn->body.statements, features);
			    !res) {
				return std::unexpected(res.error());
			}
		}
	}

	return {};
}

}  // namespace wesl
