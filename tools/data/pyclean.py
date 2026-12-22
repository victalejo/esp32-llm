"""Reduce a Python solution to the shape the code model writes: one function, nothing else.

normalize() keeps a solution only if, after dropping docstrings, type
annotations and imports from typing, it is a single top-level function with
no imports and no module-level code, and keeps only the tests that call it
and use nothing but builtins. The code comes back through ast.unparse, so
comments go too: the model is to write code, not English prose.
"""
import ast
import builtins
import warnings

BUILTINS = set(dir(builtins))
HARMLESS_IMPORTS = {"typing", "__future__"}


def _is_docstring(node):
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _is_main_guard(node):
    return isinstance(node, ast.If) and "__main__" in ast.unparse(node.test)


def _harmless_import(node):
    if isinstance(node, ast.ImportFrom):
        return node.module in HARMLESS_IMPORTS
    return isinstance(node, ast.Import) and all(a.name in HARMLESS_IMPORTS for a in node.names)


class _Strip(ast.NodeTransformer):
    """Drop annotations and docstrings; refuse what the model is not to write."""

    def __init__(self):
        self.ok = True

    def visit_FunctionDef(self, node):
        if node.decorator_list:
            self.ok = False
        node.returns = None
        args = node.args
        for a in args.posonlyargs + args.args + args.kwonlyargs + [args.vararg, args.kwarg]:
            if a is not None:
                a.annotation = None
        node.body = [n for n in node.body if not _is_docstring(n)] or [ast.Pass()]
        self.generic_visit(node)
        return node

    def visit_AnnAssign(self, node):
        if node.value is None:
            return None
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value, lineno=node.lineno), node)

    def generic_visit(self, node):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.ClassDef, ast.AsyncFunctionDef, ast.Await)):
            self.ok = False
        return super().generic_visit(node)


def _parse(source):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # e.g. "\d" in a plain string
        return ast.parse(source)


def _test_ok(test, name):
    try:
        tree = _parse(test)
    except (SyntaxError, ValueError):
        return False
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return False
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return name in names and names <= BUILTINS | {name}


def normalize(code, tests):
    """Return (code, tests, function name), or None if the solution does not fit."""
    try:
        tree = _parse(code)
    except (SyntaxError, ValueError):
        return None
    funcs = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs.append(node)
        elif not (_is_docstring(node) or _is_main_guard(node) or _harmless_import(node)):
            return None
    if len(funcs) != 1:
        return None
    strip = _Strip()
    fn = ast.fix_missing_locations(strip.visit(funcs[0]))
    if not strip.ok:
        return None
    # names the body may lean on, e.g. List from typing: refuse, it would not run
    loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    assigned = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    assigned |= {a.arg for n in ast.walk(fn) if isinstance(n, ast.arguments)
                 for a in n.posonlyargs + n.args + n.kwonlyargs + [n.vararg, n.kwarg] if a is not None}
    assigned |= {n.name for n in ast.walk(fn) if isinstance(n, ast.FunctionDef)}
    assigned |= {n.name for n in ast.walk(fn) if isinstance(n, ast.ExceptHandler) and n.name}
    if loaded - assigned - BUILTINS:
        return None
    kept = [t.strip() for t in tests if _test_ok(t.strip(), fn.name)]
    return ast.unparse(fn) + "\n", kept, fn.name
