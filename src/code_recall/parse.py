"""Find the functions in one Python file.

A function is a `def` or `async def` at module or class level, including inside
`if` and `try` blocks, with its decorators. Functions nested inside a function
belong to the outer one, so they are not listed separately.
"""

import ast
import warnings
from dataclasses import dataclass
from importlib.util import decode_source


@dataclass(frozen=True)
class Function:
    path: str  # file path inside the repo, with forward slashes
    qualname: str  # "helper", "Flask.run", "Outer.Inner.method"
    start: int  # first line, counting decorators (1-based)
    end: int  # last line, inclusive
    source: str  # the text of lines start..end

    @property
    def id(self) -> str:
        """File path plus qualified name. Several definitions can share one ID."""
        return f"{self.path}::{self.qualname}"

    @property
    def name(self) -> str:
        """The function's own name, without its class."""
        return self.qualname.rsplit(".", 1)[-1]


def parse_functions(path: str, source: bytes) -> list[Function]:
    """Return every function in the file, in file order.

    Raises SyntaxError or ValueError when the file isn't valid Python 3.
    """
    # decode_source reads any "# coding:" line and turns \r\n and \r into \n,
    # so the line numbers from ast match text.split("\n").
    text = decode_source(source)
    with warnings.catch_warnings():
        # Old code often has strings like "\d" that make Python 3.12 warn.
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(text)
    lines = text.split("\n")
    found: list[Function] = []
    _collect(tree.body, "", path, lines, found)
    return found


def _collect(
    statements: list[ast.stmt], prefix: str, path: str, lines: list[str], found: list[Function]
) -> None:
    for node in statements:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            source = "\n".join(lines[start - 1 : node.end_lineno])
            found.append(Function(path, prefix + node.name, start, node.end_lineno, source))
        elif isinstance(node, ast.ClassDef):
            _collect(node.body, prefix + node.name + ".", path, lines, found)
        elif isinstance(node, ast.If):
            _collect(node.body, prefix, path, lines, found)
            _collect(node.orelse, prefix, path, lines, found)
        elif isinstance(node, (ast.Try, ast.TryStar)):
            _collect(node.body, prefix, path, lines, found)
            for handler in node.handlers:
                _collect(handler.body, prefix, path, lines, found)
            _collect(node.orelse, prefix, path, lines, found)
            _collect(node.finalbody, prefix, path, lines, found)
