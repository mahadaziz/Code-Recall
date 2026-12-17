import textwrap

import pytest

from code_recall.parse import parse_functions


def parse(code: str):
    return parse_functions("pkg/mod.py", textwrap.dedent(code).encode("utf-8"))


def test_module_function_and_methods():
    funcs = parse(
        """
        def helper():
            return 1

        class App:
            def run(self):
                pass

            async def serve(self):
                pass
        """
    )
    assert [f.qualname for f in funcs] == ["helper", "App.run", "App.serve"]
    assert funcs[1].id == "pkg/mod.py::App.run"
    assert funcs[1].name == "run"


def test_line_range_and_source_include_decorators():
    funcs = parse(
        """
        x = 1

        @decorator
        @other(arg=2)
        def f():
            return x
        """
    )
    (f,) = funcs
    assert (f.start, f.end) == (4, 7)
    assert f.source == "@decorator\n@other(arg=2)\ndef f():\n    return x"


def test_nested_function_belongs_to_outer():
    funcs = parse(
        """
        def outer():
            def inner():
                pass
            class Local:
                def method(self):
                    pass
            return inner
        """
    )
    assert [f.qualname for f in funcs] == ["outer"]
    assert "def inner" in funcs[0].source


def test_nested_class_methods_are_found():
    funcs = parse(
        """
        class Outer:
            class Inner:
                def method(self):
                    pass
        """
    )
    assert [f.qualname for f in funcs] == ["Outer.Inner.method"]


def test_functions_inside_if_and_try_blocks():
    funcs = parse(
        """
        if PY2:
            def text(): pass
        elif PY3:
            def text(): return 3
        else:
            def text(): return 4

        try:
            def fast(): pass
        except ImportError:
            def fast(): return 2
        else:
            def after(): pass
        finally:
            def last(): pass

        class C:
            if DEBUG:
                def log(self): pass
        """
    )
    assert [f.qualname for f in funcs] == [
        "text",
        "text",
        "text",
        "fast",
        "fast",
        "after",
        "last",
        "C.log",
    ]


def test_functions_sharing_an_id_are_listed_separately():
    funcs = parse(
        """
        class C:
            @property
            def value(self):
                return self._v

            @value.setter
            def value(self, v):
                self._v = v
        """
    )
    assert [f.id for f in funcs] == ["pkg/mod.py::C.value", "pkg/mod.py::C.value"]
    assert funcs[0].start != funcs[1].start


def test_windows_line_endings():
    funcs = parse_functions("a.py", b"x = 1\r\n\r\ndef f():\r\n    return 2\r\n")
    (f,) = funcs
    assert (f.start, f.end) == (3, 4)
    assert f.source == "def f():\n    return 2"


def test_coding_declaration_is_respected():
    source = "# -*- coding: latin-1 -*-\ndef f():\n    return 'caf\u00e9'\n".encode("latin-1")
    (f,) = parse_functions("a.py", source)
    assert "caf\u00e9" in f.source


def test_python2_code_raises_syntax_error():
    with pytest.raises(SyntaxError):
        parse_functions("a.py", b"def f():\n    print 'hi'\n")
