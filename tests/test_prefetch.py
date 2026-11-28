"""CPU-only tests for the episode prefetcher.

``prefetch`` only changes *when* an episode is built, never the order or the
contents of the stream, so these tests pin order, exception propagation and the
cooperative-stop path.
"""
from __future__ import annotations

import unittest

from pmcr.simple_repro import prefetch


def counter(count):
    yield from range(count)


class PrefetchTests(unittest.TestCase):
    def test_order_and_contents_are_unchanged(self):
        self.assertEqual(list(prefetch(counter(50), depth=3)), list(range(50)))

    def test_single_depth_still_produces_everything(self):
        self.assertEqual(list(prefetch(counter(10), depth=1)), list(range(10)))

    def test_generator_exception_reaches_the_consumer(self):
        def broken():
            yield 0
            raise RuntimeError("episode construction failed")

        consumed = []
        with self.assertRaises(RuntimeError):
            for item in prefetch(broken(), depth=2):
                consumed.append(item)
        self.assertEqual(consumed, [0])

    def test_stop_request_ends_the_stream_early(self):
        state = {"stop": False}

        def consumer_trips_stop():
            return state["stop"]

        stream = prefetch(counter(1000), depth=2, stop_requested=consumer_trips_stop)
        received = []
        for item in stream:
            received.append(item)
            if item == 3:
                state["stop"] = True
                break
        self.assertEqual(received, [0, 1, 2, 3])

    def test_invalid_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            list(prefetch(counter(3), depth=0))


if __name__ == "__main__":
    unittest.main()
