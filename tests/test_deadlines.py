"""Tests for the deadline helpers that keep a regressed async test from hanging the suite."""

import asyncio

import pytest
from deadlines import settle, within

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
