from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALAR_METRIC = ROOT / "src/offshore_dl/evaluation/scalar_metric.py"
COMPARE = ROOT / "src/offshore_dl/analysis/compare.py"


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _type_aliases(tree: ast.Module) -> dict[str, ast.expr]:
    aliases: dict[str, ast.expr] = {}
    for node in tree.body:
        if not isinstance(node, ast.AnnAssign):
            continue
        if not isinstance(node.target, ast.Name) or node.value is None:
            continue
        if not isinstance(node.annotation, ast.Name):
            continue
        if node.annotation.id == "TypeAlias":
            aliases[node.target.id] = node.value
    return aliases


def _references_object(
    expression: ast.expr,
    aliases: dict[str, ast.expr],
    visited: frozenset[str],
) -> bool:
    if isinstance(expression, ast.Name):
        if expression.id == "object":
            return True
        if expression.id in aliases and expression.id not in visited:
            return _references_object(
                aliases[expression.id], aliases, visited | {expression.id}
            )
        return False
    return any(
        _references_object(child, aliases, visited)
        for child in ast.iter_child_nodes(expression)
        if isinstance(child, ast.expr)
    )


def _repair_function_casts(
    path: Path,
    function_names: frozenset[str],
) -> list[tuple[str, int]]:
    violations: list[tuple[str, int]] = []
    for node in _parse(path).body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name not in function_names:
            continue
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            if isinstance(child.func, ast.Name) and child.func.id == "cast":
                violations.append((node.name, child.lineno))
            elif isinstance(child.func, ast.Attribute) and child.func.attr == "cast":
                violations.append((node.name, child.lineno))
    return violations


def test_metric_container_input_does_not_alias_object_directly_or_indirectly() -> None:
    aliases = _type_aliases(_parse(SCALAR_METRIC))
    metric_input = aliases["MetricContainerInput"]

    assert not _references_object(metric_input, aliases, frozenset())


def test_nullable_metric_repair_functions_do_not_use_typing_cast() -> None:
    scalar_casts = _repair_function_casts(
        SCALAR_METRIC, frozenset({"is_json_value", "is_json_object"})
    )
    compare_casts = _repair_function_casts(
        COMPARE, frozenset({"get_metric_value"})
    )

    assert [*scalar_casts, *compare_casts] == []
