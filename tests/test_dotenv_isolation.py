"""
Spatial Atlas: .env isolation in the test session

src/server.py calls load_dotenv() when it is imported, and litellm, which server imports, also
calls load_dotenv() at import. tests/conftest.py sets PYTHON_DOTENV_DISABLED, which gates both
calls, so that a stray .env file cannot write into os.environ during a test run. These tests fail
if that guard is removed, and the collection-order test also fails if the guard moves into a
fixture. They use only decoy .env files in tmp_path and never read a real one.
"""

import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from dotenv import load_dotenv

DECOY_KEY = "SPATIAL_ATLAS_DOTENV_DECOY"
DECOY_VALUE = "leaked"
SRC_DIR = Path(__file__).resolve().parent.parent / "src"

# The child process points python-dotenv's own .env search at the decoy file and then imports
# server, so server's import-time load_dotenv() reads the decoy only when loading is enabled.
CHILD_CODE = """
import os
import sys

import dotenv.main

decoy_path = sys.argv[1]
dotenv.main.find_dotenv = lambda *args, **kwargs: decoy_path
sys.path.insert(0, sys.argv[2])
import server  # noqa: F401

print("DECOY=" + str(os.environ.get(sys.argv[3])))
"""


@pytest.fixture
def decoy_env_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text(f"{DECOY_KEY}={DECOY_VALUE}\n", encoding="utf-8")
    return path


def _import_server_in_child(decoy_path: Path, env: dict[str, str]) -> str:
    env.pop(DECOY_KEY, None)
    result = subprocess.run(
        [sys.executable, "-c", CHILD_CODE, str(decoy_path), str(SRC_DIR), DECOY_KEY],
        capture_output=True,
        text=True,
        timeout=45,
        env=env,
        cwd=decoy_path.parent,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    lines = [line for line in result.stdout.splitlines() if line.startswith("DECOY=")]
    assert len(lines) == 1, result.stdout[-2000:]
    return lines[0].removeprefix("DECOY=")


@pytest.mark.unit
def test_load_dotenv_is_disabled_for_the_whole_session(decoy_env_file):
    # Compare only the value, so that a failure does not print the rest of the environment.
    assert os.environ.get(DECOY_KEY) is None
    try:
        loaded = load_dotenv(dotenv_path=decoy_env_file)
        assert loaded is False
        assert os.environ.get(DECOY_KEY) is None
    finally:
        # If the guard is missing, load_dotenv has written the decoy, so remove it here.
        os.environ.pop(DECOY_KEY, None)


@pytest.mark.integration
def test_server_import_in_a_test_subprocess_ignores_dotenv(decoy_env_file):
    assert _import_server_in_child(decoy_env_file, dict(os.environ)) == "None"


@pytest.mark.integration
def test_server_import_still_loads_dotenv_without_the_guard(decoy_env_file):
    # This control shows that the child process reaches the decoy when PYTHON_DOTENV_DISABLED is
    # not set, so the test above can detect a leak. Importing server also imports litellm, which
    # calls load_dotenv as well, so this control does not show which of the two calls read it.
    env = dict(os.environ)
    env.pop("PYTHON_DOTENV_DISABLED", None)
    assert _import_server_in_child(decoy_env_file, env) == DECOY_VALUE


# The generated test module points python-dotenv's .env search at the decoy and then imports
# server at module level, so pytest runs that import while it collects the module.
GENERATED_TEST = """
import os

import dotenv.main

dotenv.main.find_dotenv = lambda *args, **kwargs: {decoy_path!r}
import server  # noqa: E402,F401


def test_decoy_key_is_absent_after_collection():
    # Compare only the value, so that a failure does not print the rest of the environment.
    value = os.environ.get({decoy_key!r})
    assert value is None, value
"""


@pytest.mark.integration
def test_guard_is_set_before_collection_imports_server(decoy_env_file):
    """A child pytest run collects a module that imports server at module level.

    The generated module sits in a hidden folder under tests, so the child run loads the committed
    tests/conftest.py as its conftest and nothing else sets the guard. The child gets no
    PYTHON_DOTENV_DISABLED from this process. Server and litellm, which server imports, both call
    load_dotenv at import, and PYTHON_DOTENV_DISABLED gates both calls. The generated test fails
    if the guard is removed, or if it moves into a fixture, because pytest imports the module
    during collection, before any fixture runs.
    """
    tests_dir = Path(__file__).resolve().parent
    work_dir = tests_dir / f".dotenv_order_{uuid.uuid4().hex}"
    work_dir.mkdir()
    try:
        test_file = work_dir / f"test_dotenv_order_{uuid.uuid4().hex}.py"
        test_file.write_text(
            GENERATED_TEST.format(decoy_path=str(decoy_env_file), decoy_key=DECOY_KEY),
            encoding="utf-8",
        )
        env = dict(os.environ)
        env.pop("PYTHON_DOTENV_DISABLED", None)
        env.pop(DECOY_KEY, None)
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", str(test_file)],
            capture_output=True,
            text=True,
            timeout=50,
            env=env,
            cwd=tests_dir.parent,
            check=False,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    output = result.stdout[-3000:] + result.stderr[-2000:]
    assert result.returncode == 0, output
    assert "1 passed" in result.stdout, output
