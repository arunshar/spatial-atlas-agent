"""Tests for the deadline helpers that keep a regressed async test from hanging the suite."""

import asyncio
import tomllib

import pytest
from deadlines import DEADLINE_SECONDS, lift_limit_for_cluster_tests, settle, within

pytestmark = pytest.mark.unit


async def test_within_fails_with_its_message_when_the_deadline_passes():
    with pytest.raises(pytest.fail.Exception, match="Nothing came. No result arrived within"):
        await within(asyncio.Event().wait(), "Nothing came.", timeout=0.05)


async def test_within_raises_the_watched_task_error_instead_of_a_timeout():
    async def fails():
        raise RuntimeError("the first request failed early")

    task = asyncio.create_task(fails())
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError, match="the first request failed early"):
        await within(asyncio.Event().wait(), "unused", timeout=0.05, watch=task)


async def test_within_passes_through_a_timeout_error_from_the_awaited_code():
    async def times_out_on_its_own():
        raise TimeoutError("the awaited code timed out on its own")

    # The awaited code raised this error before the deadline, so within must not report it as its
    # own deadline.
    with pytest.raises(TimeoutError, match="timed out on its own"):
        await within(times_out_on_its_own(), "unused")


async def test_settle_cancels_a_running_task_and_reads_a_failed_task():
    async def fails():
        raise RuntimeError("failed before settle")

    failed = asyncio.create_task(fails())
    running = asyncio.create_task(asyncio.Event().wait())
    await asyncio.sleep(0)

    await settle(failed, running, timeout=1)

    assert running.cancelled()
    assert isinstance(failed.exception(), RuntimeError)


async def test_settle_fails_when_a_task_ignores_cancellation():
    release = asyncio.Event()

    async def ignores_cancellation():
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass

    task = asyncio.create_task(ignores_cancellation())
    await asyncio.sleep(0)
    try:
        with pytest.raises(pytest.fail.Exception, match=r"1 task\(s\) were still running"):
            await settle(task, timeout=0.05)
    finally:
        release.set()
        await asyncio.wait([task], timeout=5)
    assert task.done()


async def test_within_fails_fast_on_a_passed_task_that_ignores_cancellation():
    release = asyncio.Event()

    async def ignores_cancellation():
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass

    task = asyncio.create_task(ignores_cancellation())
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        with pytest.raises(pytest.fail.Exception, match="Stuck. No result arrived within"):
            await within(task, "Stuck.", timeout=0.05)
        # A passed-in task is left for settle, so within must not wait on its cancellation.
        assert loop.time() - started < 1
        assert not task.done()
    finally:
        release.set()
        await asyncio.wait([task], timeout=5)


async def test_within_raises_the_watched_task_error_at_once():
    async def fails():
        raise RuntimeError("the handler failed at once")

    task = asyncio.create_task(fails())
    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(RuntimeError, match="the handler failed at once"):
        await within(asyncio.Event().wait(), "unused", timeout=5, watch=task)
    assert loop.time() - started < 1


async def test_within_keeps_waiting_when_the_watched_task_finishes_cleanly():
    ready = asyncio.Event()

    async def finishes_cleanly():
        return "done"

    async def sets_ready_later():
        await asyncio.sleep(0.05)
        ready.set()

    watched = asyncio.create_task(finishes_cleanly())
    setter = asyncio.create_task(sets_ready_later())
    try:
        assert await within(ready.wait(), "unused", timeout=5, watch=watched) is True
    finally:
        await settle(watched, setter, timeout=1)


async def test_within_cancels_the_task_it_made_for_a_coroutine():
    cancelled = asyncio.Event()

    async def waits_forever():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    with pytest.raises(pytest.fail.Exception, match="No result arrived within"):
        await within(waits_forever(), "Forever.", timeout=0.05)
    assert cancelled.is_set()


class _Config:
    """Stands in for pytest's config, and reports the --timeout value that the operator passed."""

    def __init__(self, timeout=None):
        self.timeout = timeout

    def getoption(self, name, default=None):
        return self.timeout if name == "timeout" else default


def _plain_probe():
    pass


@pytest.mark.e2e
def _e2e_probe():
    pass


@pytest.mark.gpu
def _gpu_probe():
    pass


@pytest.mark.e2e
@pytest.mark.timeout(3600)
def _e2e_probe_with_its_own_limit():
    pass


def _item(request, func):
    """Build a real test item for func in this module, so markers resolve as in collection."""
    return pytest.Function.from_parent(request.node.parent, name=func.__name__, callobj=func)


@pytest.fixture
def no_operator_limit(monkeypatch):
    monkeypatch.delenv("PYTEST_TIMEOUT", raising=False)


def test_cluster_tests_run_without_the_suite_limit(request, no_operator_limit):
    plain, e2e, gpu = (_item(request, f) for f in (_plain_probe, _e2e_probe, _gpu_probe))

    lift_limit_for_cluster_tests(_Config(), [plain, e2e, gpu])

    assert plain.get_closest_marker("timeout") is None
    assert e2e.get_closest_marker("timeout").args == (0,)
    assert gpu.get_closest_marker("timeout").args == (0,)


def test_a_cluster_test_keeps_its_own_timeout_marker(request, no_operator_limit):
    item = _item(request, _e2e_probe_with_its_own_limit)

    lift_limit_for_cluster_tests(_Config(), [item])

    assert [marker.args for marker in item.iter_markers("timeout")] == [(3600,)]


def test_an_operator_limit_still_applies_to_cluster_tests(request, monkeypatch):
    monkeypatch.delenv("PYTEST_TIMEOUT", raising=False)
    from_flag = _item(request, _e2e_probe)
    lift_limit_for_cluster_tests(_Config(timeout=600.0), [from_flag])
    assert from_flag.get_closest_marker("timeout") is None

    monkeypatch.setenv("PYTEST_TIMEOUT", "600")
    from_env = _item(request, _e2e_probe)
    lift_limit_for_cluster_tests(_Config(), [from_env])
    assert from_env.get_closest_marker("timeout") is None


def test_the_suite_limit_is_configured_above_the_helper_deadlines(request):
    # Without the plugin, pytest only warns about the unknown timeout option and runs with no limit.
    assert request.config.pluginmanager.hasplugin("timeout")
    # The test reads the committed file, so a -o timeout override for one run does not fail it.
    pyproject = tomllib.loads((request.config.rootpath / "pyproject.toml").read_text())
    options = pyproject["tool"]["pytest"]["ini_options"]
    assert options["timeout_method"] == "signal"
    # within can wait DEADLINE_SECONDS and then one more second for the task it cancels, and settle
    # can wait DEADLINE_SECONDS after that. The suite limit must outlast both, so that a hang that
    # these helpers guard fails with their message.
    assert options["timeout"] > 2 * DEADLINE_SECONDS + 1
