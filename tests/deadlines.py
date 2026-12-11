"""Deadline helpers for async tests, so that a regression fails a test and never hangs the suite.

Tests import this module by its own name, as in `from deadlines import within`, the same way they
import fakes. Wrap each await that a production regression could leave waiting forever in within,
and settle each task that a test starts in a finally block. These helpers fail a test with a
message that names the missing result. The suite-wide pytest-timeout limit in pyproject.toml is
the backstop for any await that no helper wraps. It fails a hang in the test's own thread or event
loop. A hang inside a worker thread can still hold the run until the CI job limit ends it.
lift_limit_for_cluster_tests keeps the suite-wide limit off the opt-in cluster tests.
"""

import asyncio
import os

import pytest

DEADLINE_SECONDS = 5

# Tests with these markers run opt-in on a GPU cluster against real servers.
CLUSTER_MARKERS = ("e2e", "gpu")


def lift_limit_for_cluster_tests(config, items):
    """Exempt tests marked e2e or gpu from the suite-wide limit that pyproject.toml sets.

    A legitimate cluster run can take far longer than that limit, so each such test gets a timeout
    marker of 0, which pytest-timeout reads as no limit. A test that carries its own timeout marker
    keeps it. A limit that the operator passed with --timeout or PYTEST_TIMEOUT applies to every
    test, cluster tests included, because the operator chose it for this run.

    An ini override passed with -o timeout=N does not reach e2e and gpu tests, because this hook
    still gives them a marker of 0, and a marker outranks the ini value. Pass --timeout N to limit
    them. The exemption comes from tests/conftest.py, so a run of a folder that does not load that
    file (such as sessions/msi alone in the private repo) does not get it. Pass --timeout 0 there.
    """
    if config.getoption("timeout", None) is not None or os.environ.get("PYTEST_TIMEOUT"):
        return
    for item in items:
        if item.get_closest_marker("timeout") is not None:
            continue
        if any(item.get_closest_marker(name) is not None for name in CLUSTER_MARKERS):
            item.add_marker(pytest.mark.timeout(0))


async def within(awaitable, failure, timeout=DEADLINE_SECONDS, watch=None):
    """Await with a deadline so that a regression fails the test and never hangs the suite.

    The awaitable runs as a task, and this call waits for it with asyncio.wait, which returns at the
    deadline even when the task ignores cancellation. A task that the test passed in keeps running
    after a missed deadline, and settle cancels it in the test's finally block. A coroutine is
    wrapped in a task here, so this call cancels that task when the deadline passes. When watch is
    a task that finishes with an error first, that error is raised at once, because it explains the
    failure better. An error that the awaited code raises on its own, a TimeoutError included,
    passes through unchanged.
    """
    owned = not isinstance(awaitable, asyncio.Future)
    task = asyncio.ensure_future(awaitable)
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    try:
        while (remaining := end - loop.time()) > 0:
            waiting = {task} if watch is None or watch.done() else {task, watch}
            done, _pending = await asyncio.wait(
                waiting, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )
            if task in done:
                return task.result()
            if watch is not None and watch in done and not watch.cancelled():
                # A watched task that failed explains the failure, so its error is raised now.
                # One that finished cleanly changes nothing, and the wait goes on.
                watch.result()
        if watch is not None and watch.done() and not watch.cancelled():
            watch.result()
    finally:
        if owned and not task.done():
            task.cancel()
            await asyncio.wait({task}, timeout=1)
        if owned and task.done() and not task.cancelled():
            task.exception()
    pytest.fail(f"{failure} No result arrived within {timeout} seconds.")


async def settle(*tasks, timeout=DEADLINE_SECONDS):
    """Cancel each unfinished task and wait for every task to finish, so none outlives the test.

    asyncio.wait returns at the deadline even when a task ignores its cancellation, so this call
    cannot hang. The errors of finished tasks are read here, so that asyncio does not log them as
    never retrieved. A task that is still running at the deadline fails the test.
    """
    for task in tasks:
        task.cancel()
    _done, pending = await asyncio.wait(tasks, timeout=timeout)
    for task in tasks:
        if task.done() and not task.cancelled():
            task.exception()
    if pending:
        pytest.fail(f"{len(pending)} task(s) were still running {timeout} seconds after cancel.")
