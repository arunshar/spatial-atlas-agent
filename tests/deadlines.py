"""Deadline helpers for async tests, so that a regression fails a test and never hangs the suite.

Tests import this module by its own name, as in `from deadlines import within`, the same way they
import fakes. Wrap each await that a production regression could leave waiting forever in within,
and settle each task that a test starts in a finally block.
"""

import asyncio

import pytest

DEADLINE_SECONDS = 5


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
