"""
Spatial Atlas: Test Configuration

Shared fixtures for all test modules.
"""

import io
import os
import socket

# src/server.py calls load_dotenv() when it is imported. tests/test_request_size_middleware.py
# and tests/test_demo_hardening.py import server during collection. litellm, which server and
# this file import, also calls load_dotenv() at import. Without this line, a .env file that
# either call finds, such as one in src or in the repository root, would write its values into
# os.environ for the whole session, outside monkeypatch. python-dotenv 1.2.2 skips loading when
# PYTHON_DOTENV_DISABLED is one of 1, true, t, yes or y, compared without case, and this one
# variable gates both calls. The line is unconditional, so an exported value such as 0
# cannot turn loading back on. The line covers every pytest run that loads this conftest. Pytest
# imports this file before it collects any test module under tests, including when a single test
# file is named on the command line, so the variable is set before the first import of server.
# Test subprocesses inherit it too. The server still loads .env outside pytest. Opt-in e2e and
# gpu runs under pytest no longer get settings from a .env file, so export them first, for
# example with set -a, then . ./.env, then set +a. tests/test_dotenv_isolation.py fails if this
# line is removed or moved into a fixture.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"

import pytest
from deadlines import lift_limit_for_cluster_tests

from config import Config
from llm import LLMClient


def pytest_addoption(parser):
    parser.addoption(
        "--agent-url",
        default="http://localhost:9019",
        help="Base URL of the running agent container",
    )


def pytest_configure(config):
    for marker in ("unit", "integration", "smoke", "e2e", "gpu", "network", "slow"):
        config.addinivalue_line("markers", marker)


def pytest_collection_modifyitems(config, items):
    # The suite-wide limit in pyproject.toml would fail a legitimate long cluster run, so tests
    # marked e2e or gpu run without it.
    lift_limit_for_cluster_tests(config, items)


@pytest.fixture(autouse=True)
def _no_network_in_unit(request, monkeypatch):
    """Hermeticity guard: @pytest.mark.unit tests may not reach the network, so an
    accidental real OpenAI/HTTP call fails fast (Google 'no network in small tests').

    We block name resolution + outbound connect (the paths httpx/openai use) rather
    than the socket constructor, so asyncio's event-loop self-pipe still works."""
    if request.node.get_closest_marker("unit") is None:
        return

    def _blocked(*_a, **_k):
        raise RuntimeError("network blocked in @pytest.mark.unit test")

    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture
def png_bytes():
    """Tiny valid PNG for image-decoding paths."""
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 120, 120)).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def agent_url(request):
    return request.config.getoption("--agent-url")


@pytest.fixture
def config():
    """Provide a default config for testing."""
    return Config()


@pytest.fixture
def llm(config):
    """Provide an LLM client (requires API keys in env)."""
    return LLMClient(config)
