"""Guard against tests that reach an application module through the src package.

The pytest configuration puts both src and the repository root on sys.path, and src has no
__init__.py, so it is a namespace package. A test that imports src.server therefore loads a
second copy of server.py under a second module name. The two copies hold separate globals, so a
monkeypatch on one copy does not reach the code under test, which imports the other copy.

This guard parses every Python file under tests/ and src/ and the root-level scripts that the
tests import. It fails on any import statement that names a module through the src prefix, and on
any string literal with that prefix passed to an import call or a patch call. It reads source text
only, so it cannot see a module name that is built at run time.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest

pytestmark = pytest.mark.unit

TESTS_DIR = Path(__file__).resolve().parent
_PACKAGE = "src"
_PREFIX = _PACKAGE + "."
# Each of these calls imports the module that its string argument names.
_IMPORT_CALLS = frozenset({"import_module", "__import__", "importorskip"})
# The scan treats string arguments to these patch.<helper> calls the same way as patch().
_PATCH_HELPERS = frozenset({"object", "dict", "multiple"})


class Finding(NamedTuple):
    path: str
    line: int
    found: str
    replacement: str | None

    def message(self) -> str:
        if self.replacement is None:
            fix = "import the module by its own name instead, for example `import server`"
        else:
            fix = f"use `{self.replacement}` instead"
        return f"{self.path}:{self.line}: `{self.found}` names a module through src, so {fix}."


def _is_src_module(name: str | None) -> bool:
    return name == _PACKAGE or (name is not None and name.startswith(_PREFIX))


def _is_src_submodule(name: str) -> bool:
    return name.startswith(_PREFIX)


def _canonical(name: str) -> str | None:
    """Return the name without the src prefix, or None for the bare src package."""
    return name.removeprefix(_PREFIX) if name.startswith(_PREFIX) else None


def _call_parts(func: ast.expr) -> tuple[str, ...]:
    """Return the dotted name of a call target, such as ("mock", "patch", "object")."""
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    return tuple(reversed(parts))


def _call_rule(parts: tuple[str, ...]) -> Callable[[str], bool] | None:
    """Return the predicate that flags a string argument, or None when the scan skips the call."""
    if not parts:
        return None
    if parts[-1] in _IMPORT_CALLS:
        return _is_src_module
    # The builtin setattr takes an attribute name, so only method calls such as
    # monkeypatch.setattr count here.
    if parts[-1] == "patch" or (len(parts) > 1 and parts[-1] in {"setattr", "delattr"}):
        return _is_src_submodule
    if len(parts) > 1 and parts[-2] == "patch" and parts[-1] in _PATCH_HELPERS:
        return _is_src_submodule
    return None


def _string_arguments(call: ast.Call) -> list[ast.Constant]:
    values = [*call.args, *(keyword.value for keyword in call.keywords)]
    return [v for v in values if isinstance(v, ast.Constant) and isinstance(v.value, str)]


def _import_replacement(node: ast.Import) -> str | None:
    aliases = []
    for alias in node.names:
        if not _is_src_module(alias.name):
            aliases.append(alias)
            continue
        canonical = _canonical(alias.name)
        if canonical is None:
            return None
        aliases.append(ast.alias(name=canonical, asname=alias.asname))
    return ast.unparse(ast.Import(names=aliases))


def _import_from_replacement(node: ast.ImportFrom) -> str | None:
    if node.module == _PACKAGE:
        # Every name imported from the src namespace package is itself a module.
        if any(alias.name == "*" for alias in node.names):
            return None
        return ast.unparse(ast.Import(names=node.names))
    module = _canonical(node.module or "")
    return ast.unparse(ast.ImportFrom(module=module, names=node.names, level=0))


def _call_replacement(node: ast.Call, flagged: Callable[[str], bool]) -> str | None:
    rewritten = copy.deepcopy(node)
    for argument in _string_arguments(rewritten):
        if flagged(argument.value):
            canonical = _canonical(argument.value)
            if canonical is None:
                return None
            argument.value = canonical
    return ast.unparse(rewritten)


def scan_source(source: str, path: str) -> list[Finding]:
    """Return every src-prefixed import or patch target in one file, in line order."""
    findings = []
    for node in ast.walk(ast.parse(source, filename=path)):
        if isinstance(node, ast.Import):
            if any(_is_src_module(alias.name) for alias in node.names):
                replacement = _import_replacement(node)
                findings.append(Finding(path, node.lineno, ast.unparse(node), replacement))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and _is_src_module(node.module):
                replacement = _import_from_replacement(node)
                findings.append(Finding(path, node.lineno, ast.unparse(node), replacement))
        elif isinstance(node, ast.Call):
            flagged = _call_rule(_call_parts(node.func))
            if flagged is None:
                continue
            if any(flagged(argument.value) for argument in _string_arguments(node)):
                replacement = _call_replacement(node, flagged)
                findings.append(Finding(path, node.lineno, ast.unparse(node), replacement))
    return sorted(findings, key=lambda finding: (finding.line, finding.found))


def test_no_python_file_names_a_module_through_src() -> None:
    root = TESTS_DIR.parent
    paths = sorted({*TESTS_DIR.rglob("*.py"), *(root / _PACKAGE).rglob("*.py"), *root.glob("*.py")})
    # The scan includes this file and eval_bench.py, so an empty or misdirected glob cannot pass
    # by accident.
    assert Path(__file__).resolve() in paths
    assert (root / "eval_bench.py").resolve() in paths

    findings = []
    for path in paths:
        relative = path.relative_to(root).as_posix()
        try:
            findings.extend(scan_source(path.read_text(encoding="utf-8"), relative))
        except SyntaxError as exc:
            pytest.fail(f"{relative} does not parse, so this guard cannot check it: {exc}")

    assert findings == [], "\n".join(finding.message() for finding in findings)


@pytest.mark.parametrize(
    ("snippet", "line", "replacement"),
    [
        ("import src.server", 1, "import server"),
        ("import src.server as srv", 1, "import server as srv"),
        ("import os, src.fieldwork.perception", 1, "import os, fieldwork.perception"),
        ("import src", 1, None),
        ("from src import server", 1, "import server"),
        ("from src import *", 1, None),
        ("from src.fieldwork import perception", 1, "from fieldwork import perception"),
        (
            "from src.mlebench.strategies.leaks import LeakHint, match_leak",
            1,
            "from mlebench.strategies.leaks import LeakHint, match_leak",
        ),
        (
            "def check():\n    from src.fieldwork import perception\n",
            2,
            "from fieldwork import perception",
        ),
        ("importlib.import_module('src.server')", 1, "importlib.import_module('server')"),
        ("import_module(name='src.server')", 1, "import_module(name='server')"),
        ("importlib.import_module('src')", 1, None),
        ("__import__('src.server')", 1, "__import__('server')"),
        ("pytest.importorskip('src.server')", 1, "pytest.importorskip('server')"),
        ("monkeypatch.setattr('src.server.MAX', 1)", 1, "monkeypatch.setattr('server.MAX', 1)"),
        ("monkeypatch.delattr('src.server.MAX')", 1, "monkeypatch.delattr('server.MAX')"),
        ("mock.patch('src.server.MAX')", 1, "mock.patch('server.MAX')"),
        ("unittest.mock.patch('src.server.MAX')", 1, "unittest.mock.patch('server.MAX')"),
        ("patch(target='src.server.MAX')", 1, "patch(target='server.MAX')"),
        ("mocker.patch('src.server.MAX')", 1, "mocker.patch('server.MAX')"),
        ("patch.object(holder, 'src.server.MAX', 1)", 1, "patch.object(holder, 'server.MAX', 1)"),
        ("mock.patch.dict('src.server.LIMITS', {})", 1, "mock.patch.dict('server.LIMITS', {})"),
        ("patch.multiple('src.server', MAX=1)", 1, "patch.multiple('server', MAX=1)"),
        (
            "@mock.patch('src.server.MAX')\ndef check():\n    pass\n",
            1,
            "mock.patch('server.MAX')",
        ),
    ],
)
def test_scanner_flags_each_src_form(snippet: str, line: int, replacement: str | None) -> None:
    findings = scan_source(snippet, "tests/snippet.py")

    assert [(finding.line, finding.replacement) for finding in findings] == [(line, replacement)]
    message = findings[0].message()
    assert message.startswith(f"tests/snippet.py:{line}: ")
    if replacement is not None:
        assert f"use `{replacement}` instead" in message


@pytest.mark.parametrize(
    "snippet",
    [
        '"""A docstring may quote from src.server import X."""',
        "# A comment may quote from src.server import X.",
        "SERVER_SCRIPT = 'src/server.py'",
        "Path('src/server.py').read_text()",
        "from server import ConcurrencyLimitMiddleware",
        "from fieldwork import perception",
        "from mlebench.strategies.leaks import LeakHint, match_leak",
        "from . import fakes",
        "import srcutils",
        "from srcutils import helper",
        "importlib.import_module('server')",
        "monkeypatch.setattr('server.MAX', 1)",
        "monkeypatch.setenv('SRC_ROOT', 'src/')",
        "logger.info('src.server moved to server')",
    ],
)
def test_scanner_passes_canonical_imports_and_plain_text(snippet: str) -> None:
    assert scan_source(snippet, "tests/snippet.py") == []


def test_scanner_reports_every_finding_in_line_order() -> None:
    source = "def check():\n    from src.fieldwork import perception\n\nimport src.server\n"

    findings = scan_source(source, "tests/snippet.py")

    assert [finding.line for finding in findings] == [2, 4]
