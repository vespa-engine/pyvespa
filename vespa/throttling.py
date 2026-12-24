# Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

"""
Adaptive throttling for async requests to Vespa.

This module provides an AdaptiveThrottler class that dynamically adjusts
concurrency based on server response patterns to prevent overloading
Vespa applications with expensive operations (e.g., large embedding models).
"""

import asyncio
import collections
import time
from dataclasses import dataclass, field
from typing import Deque, List, Optional


class ResizableSemaphore:
    """
    Async semaphore whose limit can be changed while tasks hold or wait for it.

    `asyncio.Semaphore` has a fixed size, so replacing it with a new one only
    affects tasks that arrive afterwards. Tasks already waiting keep waiting on
    the old semaphore. This class keeps one object for the whole run and
    applies a new limit to the tasks that are already waiting.

    Lowering the limit does not interrupt tasks that already hold a slot. New
    slots are handed out only once fewer than `limit` tasks hold one.
    """

    def __init__(self, limit: int):
        self._limit = limit
        self._in_use = 0
        self._waiters: Deque[asyncio.Future] = collections.deque()

    @property
    def limit(self) -> int:
        """Maximum number of tasks that may hold the semaphore at once."""
        return self._limit

    def set_limit(self, limit: int) -> None:
        """Change the limit, waking waiting tasks if it was raised."""
        self._limit = limit
        self._wake_waiters()

    def locked(self) -> bool:
        """Return True if the semaphore cannot be acquired immediately."""
        return self._in_use >= self._limit or bool(self._waiters)

    async def acquire(self) -> bool:
        """Wait for a free slot and take it."""
        if not self.locked():
            self._in_use += 1
            return True

        waiter = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        try:
            await waiter
        except asyncio.CancelledError:
            if waiter.done() and not waiter.cancelled():
                # The slot was handed over just before the cancellation.
                self.release()
            else:
                try:
                    self._waiters.remove(waiter)
                except ValueError:
                    pass
            raise
        return True

    def release(self) -> None:
        """Give back a slot taken with `acquire`."""
        self._in_use -= 1
        self._wake_waiters()

    def _wake_waiters(self) -> None:
        while self._waiters and self._in_use < self._limit:
            waiter = self._waiters.popleft()
            if not waiter.done():
                # Hand the slot to the waiter directly so no other task can take it first.
                self._in_use += 1
                waiter.set_result(None)

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.release()


@dataclass
class AdaptiveThrottler:
    """
    Adaptive throttler that adjusts concurrency based on response status codes.

    The throttler starts with a conservative concurrency limit and automatically
    adjusts based on server responses:
    - Reduces concurrency when error rate exceeds threshold (504, 503, 429 errors)
    - Gradually increases concurrency during healthy periods after a cooldown

    Attributes:
        initial_concurrent: Starting concurrency limit (default: 10)
        min_concurrent: Minimum concurrency floor (default: 1)
        max_concurrent: Maximum concurrency ceiling (default: 100)
        error_threshold: Error rate that triggers reduction (default: 0.1 = 10%)
        success_window: Consecutive successes needed to increase (default: 50)
        reduction_factor: Factor to reduce concurrency by (default: 0.5 = 50%)
        increase_step: Amount to increase on success (default: 2)
        cooldown_seconds: Wait time before increasing after reduction (default: 5.0)

    Example:
        ```python
        throttler = AdaptiveThrottler(initial_concurrent=10, max_concurrent=50)

        async def make_request():
            async with throttler.semaphore:
                response = await do_request()
                await throttler.record_result(response.status_code)
                return response
        ```
    """

    initial_concurrent: int = 10
    min_concurrent: int = 1
    max_concurrent: int = 100
    error_threshold: float = 0.1
    success_window: int = 50
    reduction_factor: float = 0.5
    increase_step: int = 2
    cooldown_seconds: float = 5.0

    # Internal state (not part of __init__ signature)
    _current_concurrent: int = field(init=False, repr=False)
    _semaphore: Optional[ResizableSemaphore] = field(
        init=False, repr=False, default=None
    )
    _window: List[bool] = field(init=False, repr=False, default_factory=list)
    _last_reduction: float = field(init=False, repr=False, default=0.0)
    _lock: Optional[asyncio.Lock] = field(init=False, repr=False, default=None)

    def __post_init__(self):
        """Initialize internal state after dataclass construction."""
        self._current_concurrent = min(self.initial_concurrent, self.max_concurrent)
        # Note: _semaphore and _lock are lazily initialized to support Python 3.9
        # which requires a running event loop when creating asyncio primitives
        self._semaphore = None
        self._lock = None
        self._window = []
        self._last_reduction = 0.0

    @property
    def current_concurrent(self) -> int:
        """Current concurrency limit."""
        return self._current_concurrent

    @property
    def semaphore(self) -> ResizableSemaphore:
        """Async semaphore for rate limiting requests.

        The same semaphore is used for the throttler's whole life. When the
        concurrency limit changes, its limit is updated in place, so tasks that
        are already waiting on it follow the new limit.
        """
        if self._semaphore is None:
            self._semaphore = ResizableSemaphore(self._current_concurrent)
        return self._semaphore

    def _get_lock(self) -> asyncio.Lock:
        """Get the async lock, creating it lazily if needed."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def _is_error_status(self, status_code: int) -> bool:
        """Check if status code indicates server overload."""
        return status_code in (429, 503, 504) or status_code >= 500

    async def record_result(self, status_code: int) -> None:
        """
        Record a request result and adjust throttling if needed.

        Args:
            status_code: HTTP status code from the response
        """
        async with self._get_lock():
            is_success = not self._is_error_status(status_code)
            self._window.append(is_success)

            # Keep window bounded to last 100 results
            if len(self._window) > 100:
                self._window = self._window[-100:]

            # Check error rate after minimum sample size
            if len(self._window) >= 10:
                error_count = self._window.count(False)
                error_rate = error_count / len(self._window)

                if error_rate > self.error_threshold:
                    await self._reduce_concurrency()
                elif self._should_increase():
                    await self._increase_concurrency()

    def _should_increase(self) -> bool:
        """Check if conditions are met to increase concurrency."""
        if len(self._window) < self.success_window:
            return False

        # Check last N results are all successes
        recent = self._window[-self.success_window :]
        if all(recent):
            # Check cooldown period has elapsed
            return time.time() - self._last_reduction >= self.cooldown_seconds
        return False

    async def _reduce_concurrency(self) -> None:
        """Reduce concurrency when errors are detected."""
        new_limit = max(
            self.min_concurrent, int(self._current_concurrent * self.reduction_factor)
        )
        if new_limit < self._current_concurrent:
            self._current_concurrent = new_limit
            self.semaphore.set_limit(new_limit)
            self._last_reduction = time.time()
            self._window.clear()  # Reset window after adjustment

    async def _increase_concurrency(self) -> None:
        """Gradually increase concurrency during healthy periods."""
        new_limit = min(
            self.max_concurrent, self._current_concurrent + self.increase_step
        )
        if new_limit > self._current_concurrent:
            self._current_concurrent = new_limit
            self.semaphore.set_limit(new_limit)
            self._window.clear()  # Reset window after adjustment

    def reset(self) -> None:
        """Reset throttler to initial state."""
        self._current_concurrent = min(self.initial_concurrent, self.max_concurrent)
        self._semaphore = None  # Will be lazily recreated
        self._lock = None  # Will be lazily recreated
        self._window.clear()
        self._last_reduction = 0.0
