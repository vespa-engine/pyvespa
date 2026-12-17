# Copyright Vespa.ai. Licensed under the terms of the Apache 2.0 license. See LICENSE in the project root.

import asyncio
import unittest

from vespa.throttling import AdaptiveThrottler, ResizableSemaphore


class TestAdaptiveThrottler(unittest.TestCase):
    """Tests for the AdaptiveThrottler class."""

    def test_init_defaults(self):
        """Test default initialization."""
        throttler = AdaptiveThrottler()
        self.assertEqual(throttler.initial_concurrent, 10)
        self.assertEqual(throttler.min_concurrent, 1)
        self.assertEqual(throttler.max_concurrent, 100)
        self.assertEqual(throttler.current_concurrent, 10)
        self.assertEqual(throttler.error_threshold, 0.1)

    def test_init_custom_values(self):
        """Test initialization with custom values."""
        throttler = AdaptiveThrottler(
            initial_concurrent=5,
            min_concurrent=2,
            max_concurrent=50,
        )
        self.assertEqual(throttler.initial_concurrent, 5)
        self.assertEqual(throttler.current_concurrent, 5)
        self.assertEqual(throttler.max_concurrent, 50)

    def test_init_caps_initial_to_max(self):
        """Test that initial_concurrent is capped at max_concurrent."""
        throttler = AdaptiveThrottler(
            initial_concurrent=100,
            max_concurrent=20,
        )
        self.assertEqual(throttler.current_concurrent, 20)

    def test_record_success_does_not_reduce(self):
        """Test that successful requests don't reduce concurrency."""

        async def run_test():
            throttler = AdaptiveThrottler(initial_concurrent=10)
            for _ in range(20):
                await throttler.record_result(200)
            return throttler.current_concurrent

        result = asyncio.run(run_test())
        self.assertEqual(result, 10)

    def test_record_errors_reduces_concurrency(self):
        """Test that high error rate reduces concurrency."""

        async def run_test():
            throttler = AdaptiveThrottler(
                initial_concurrent=10,
                error_threshold=0.1,
                reduction_factor=0.5,
            )
            # Mix of successes and errors (>10% errors)
            for _ in range(8):
                await throttler.record_result(200)
            for _ in range(3):
                await throttler.record_result(504)
            return throttler.current_concurrent

        result = asyncio.run(run_test())
        # Should have reduced: 10 * 0.5 = 5
        self.assertEqual(result, 5)

    def test_reduces_on_503(self):
        """Test that 503 Service Unavailable triggers reduction."""

        async def run_test():
            throttler = AdaptiveThrottler(initial_concurrent=10)
            for _ in range(5):
                await throttler.record_result(200)
            for _ in range(6):
                await throttler.record_result(503)
            return throttler.current_concurrent

        result = asyncio.run(run_test())
        self.assertLess(result, 10)

    def test_reduces_on_429(self):
        """Test that 429 Too Many Requests triggers reduction."""

        async def run_test():
            throttler = AdaptiveThrottler(initial_concurrent=10)
            for _ in range(5):
                await throttler.record_result(200)
            for _ in range(6):
                await throttler.record_result(429)
            return throttler.current_concurrent

        result = asyncio.run(run_test())
        self.assertLess(result, 10)

    def test_minimum_concurrency_floor(self):
        """Test that concurrency doesn't go below min_concurrent."""

        async def run_test():
            throttler = AdaptiveThrottler(
                initial_concurrent=4,
                min_concurrent=2,
                reduction_factor=0.5,
            )
            # Force multiple reductions
            for _ in range(3):
                for _ in range(5):
                    await throttler.record_result(200)
                for _ in range(6):
                    await throttler.record_result(504)
            return throttler.current_concurrent

        result = asyncio.run(run_test())
        self.assertGreaterEqual(result, 2)

    def test_increase_after_cooldown(self):
        """Test that concurrency increases after successful period."""

        async def run_test():
            throttler = AdaptiveThrottler(
                initial_concurrent=5,
                max_concurrent=20,
                success_window=10,
                increase_step=2,
                cooldown_seconds=0.1,
            )
            # Force a reduction first
            for _ in range(5):
                await throttler.record_result(200)
            for _ in range(6):
                await throttler.record_result(504)

            reduced = throttler.current_concurrent

            # Wait for cooldown
            await asyncio.sleep(0.15)

            # Record enough successes to trigger increase
            for _ in range(15):
                await throttler.record_result(200)

            return reduced, throttler.current_concurrent

        reduced, final = asyncio.run(run_test())
        self.assertGreaterEqual(final, reduced)

    def test_semaphore_property(self):
        """Test that semaphore property returns valid semaphore."""

        async def run_test():
            throttler = AdaptiveThrottler(initial_concurrent=5)
            return throttler.semaphore

        sem = asyncio.run(run_test())
        self.assertIsInstance(sem, ResizableSemaphore)
        self.assertEqual(sem.limit, 5)

    def test_reset(self):
        """Test that reset returns throttler to initial state."""

        async def run_test():
            throttler = AdaptiveThrottler(initial_concurrent=10, max_concurrent=50)
            # Access semaphore to ensure it's created
            _ = throttler.semaphore

            # Manually modify state
            throttler._current_concurrent = 5
            throttler._window = [True, False, True]
            throttler._last_reduction = 12345.0

            throttler.reset()
            return throttler

        throttler = asyncio.run(run_test())
        self.assertEqual(throttler.current_concurrent, 10)
        self.assertEqual(len(throttler._window), 0)
        self.assertEqual(throttler._last_reduction, 0.0)

    def test_window_bounded(self):
        """Test that result window is bounded to 100 entries."""

        async def run_test():
            throttler = AdaptiveThrottler(initial_concurrent=10)
            for _ in range(150):
                await throttler.record_result(200)
            return len(throttler._window)

        result = asyncio.run(run_test())
        self.assertLessEqual(result, 100)

    def test_is_error_status(self):
        """Test error status detection."""
        throttler = AdaptiveThrottler()

        # Error statuses
        self.assertTrue(throttler._is_error_status(429))
        self.assertTrue(throttler._is_error_status(503))
        self.assertTrue(throttler._is_error_status(504))
        self.assertTrue(throttler._is_error_status(500))
        self.assertTrue(throttler._is_error_status(502))

        # Success statuses
        self.assertFalse(throttler._is_error_status(200))
        self.assertFalse(throttler._is_error_status(201))
        self.assertFalse(throttler._is_error_status(400))
        self.assertFalse(throttler._is_error_status(404))

    def test_semaphore_limit_follows_adjustments(self):
        """The throttler keeps one semaphore and updates its limit in place."""

        async def run_test():
            throttler = AdaptiveThrottler(
                initial_concurrent=10,
                error_threshold=0.1,
                reduction_factor=0.5,
            )
            sem = throttler.semaphore

            for _ in range(5):
                await throttler.record_result(200)
            for _ in range(6):
                await throttler.record_result(504)

            self.assertEqual(throttler.current_concurrent, 5)
            self.assertIs(throttler.semaphore, sem)
            self.assertEqual(sem.limit, 5)

        asyncio.run(run_test())

    def _run_requests(self, throttler, status_code, num_requests):
        """Send requests through the throttler, as query_many does.

        All requests are queued at once, so most of them are already waiting
        on the semaphore when the throttler changes its limit. Returns the
        largest number of requests in flight over the whole run and over the
        second half of the run.
        """
        in_flight = 0
        started = 0
        peak = 0
        late_peak = 0

        async def request():
            nonlocal in_flight, started, peak, late_peak
            async with throttler.semaphore:
                in_flight += 1
                started += 1
                peak = max(peak, in_flight)
                if started > num_requests // 2:
                    late_peak = max(late_peak, in_flight)
                await asyncio.sleep(0.001)
                in_flight -= 1
                await throttler.record_result(status_code)

        async def run_all():
            await asyncio.gather(*[request() for _ in range(num_requests)])

        asyncio.run(run_all())
        return peak, late_peak

    def test_waiting_requests_follow_increased_limit(self):
        """Requests already waiting get the extra slots when the limit grows."""
        throttler = AdaptiveThrottler(
            initial_concurrent=10,
            max_concurrent=40,
            success_window=10,
            cooldown_seconds=0,
        )
        peak, _ = self._run_requests(throttler, 200, 500)

        self.assertEqual(throttler.current_concurrent, 40)
        self.assertEqual(peak, 40)

    def test_waiting_requests_follow_reduced_limit(self):
        """Requests already waiting are held back when the limit drops."""
        throttler = AdaptiveThrottler(initial_concurrent=10)
        peak, late_peak = self._run_requests(throttler, 503, 100)

        self.assertEqual(throttler.current_concurrent, 1)
        self.assertEqual(peak, 10)  # The first requests start before any error.
        self.assertEqual(late_peak, 1)


class TestResizableSemaphore(unittest.TestCase):
    """Tests for the ResizableSemaphore class."""

    def test_limits_holders(self):
        async def run_test():
            sem = ResizableSemaphore(2)
            await sem.acquire()
            await sem.acquire()
            self.assertTrue(sem.locked())
            waiter = asyncio.ensure_future(sem.acquire())
            await asyncio.sleep(0)
            self.assertFalse(waiter.done())
            sem.release()
            await asyncio.sleep(0)
            self.assertTrue(waiter.done())

        asyncio.run(run_test())

    def test_raising_limit_wakes_waiters(self):
        async def run_test():
            sem = ResizableSemaphore(1)
            await sem.acquire()
            waiters = [asyncio.ensure_future(sem.acquire()) for _ in range(3)]
            await asyncio.sleep(0)
            self.assertEqual(sum(w.done() for w in waiters), 0)
            sem.set_limit(3)
            await asyncio.sleep(0)
            self.assertEqual(sum(w.done() for w in waiters), 2)

        asyncio.run(run_test())

    def test_lowering_limit_holds_waiters_until_below_limit(self):
        async def run_test():
            sem = ResizableSemaphore(3)
            for _ in range(3):
                await sem.acquire()
            waiter = asyncio.ensure_future(sem.acquire())
            sem.set_limit(1)
            sem.release()
            sem.release()
            await asyncio.sleep(0)
            self.assertFalse(waiter.done())
            sem.release()
            await asyncio.sleep(0)
            self.assertTrue(waiter.done())

        asyncio.run(run_test())

    def test_cancelled_waiter_does_not_take_a_slot(self):
        async def run_test():
            sem = ResizableSemaphore(1)
            await sem.acquire()
            cancelled = asyncio.ensure_future(sem.acquire())
            other = asyncio.ensure_future(sem.acquire())
            await asyncio.sleep(0)
            cancelled.cancel()
            await asyncio.sleep(0)
            sem.release()
            await asyncio.sleep(0)
            self.assertTrue(other.done())
            sem.release()
            self.assertFalse(sem.locked())

        asyncio.run(run_test())


if __name__ == "__main__":
    unittest.main()
