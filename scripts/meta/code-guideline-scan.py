#!/usr/bin/env python3
"""Measure what CODE-GUIDELINES.md asks an audit to look at, so the auditor does not count by hand.

Usage: python3 scripts/meta/code-guideline-scan.py <file-or-directory>...

Prints one line per function and per class. It measures; it does not judge:
which length or count is too much is the auditor's call (S002, S003, S004,
C003, C004, C009). `else` counts `else` blocks of statements only; the `else` of a
conditional expression and the conditions of comprehensions are not counted.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

NESTING = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def python_files(arguments: list[str]) -> list[Path]:
    paths = [Path(argument) for argument in arguments]
    return sorted(file for path in paths for file in ([path] if path.is_file() else path.rglob("*.py")))


def depth(node: ast.AST) -> int:
    """Levels of nested blocks under `node`, not entering nested functions or classes."""
    children = [child for child in ast.iter_child_nodes(node) if not isinstance(child, (*FUNCTIONS, ast.ClassDef))]
    deepest = max((depth(child) for child in children), default=0)
    return deepest + isinstance(node, NESTING)


def else_count(function: ast.AST) -> int:
    branches = (node for node in ast.walk(function) if isinstance(node, (ast.If, ast.For, ast.While, ast.Try)))
    return sum(1 for node in branches if node.orelse and not is_elif(node))


def is_elif(node: ast.AST) -> bool:
    return isinstance(node, ast.If) and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If)


def parameter_count(function: ast.FunctionDef) -> int:
    arguments = function.args
    names = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    return len([name for name in names if name.arg not in ("self", "cls")])


def instance_variables(class_node: ast.ClassDef) -> int:
    fields = {node.target.id for node in class_node.body
              if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
              and "ClassVar" not in ast.unparse(node.annotation)}
    assigned = {node.attr for node in ast.walk(class_node)
                if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
                and isinstance(node.value, ast.Name) and node.value.id == "self"}
    return len(fields | assigned)


def function_line(file: Path, function: ast.FunctionDef) -> str:
    length = function.end_lineno - function.lineno + 1
    return (f"function\t{file}:{function.lineno}\t{function.name}\tlines={length}\tdepth={depth(function)}"
            f"\telse={else_count(function)}\tparameters={parameter_count(function)}")


def class_line(file: Path, class_node: ast.ClassDef) -> str:
    methods = [node for node in class_node.body if isinstance(node, FUNCTIONS)]
    return (f"class\t{file}:{class_node.lineno}\t{class_node.name}\tmethods={len(methods)}"
            f"\tinstance_variables={instance_variables(class_node)}")


def scan(file: Path) -> list[str]:
    tree = ast.parse(file.read_text(encoding="utf-8"))
    functions = [function_line(file, node) for node in ast.walk(tree) if isinstance(node, FUNCTIONS)]
    classes = [class_line(file, node) for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    return functions + classes


if __name__ == "__main__":
    for path in python_files(sys.argv[1:]):
        print("\n".join(scan(path)))
