"""Scheduling tests for the cross-node chain row engine.

Uses a fake executor with the same row methods as MonolithicSpanExecutor, so the
tests exercise batching, input/output modes and the edge head without a GPU.
"""

from __future__ import annotations

import asyncio
import unittest

import torch

from bloombee.server.decode_chain import (
    _BATCH_COMPRESSED,
    RowEngine,
    _encode_batch_hello,
    _encode_batch_request,
    _read_frame,
    row_engine_modes,
)


class _FakeRowExecutor:
    hidden = 4

    def __init__(self) -> None:
        self.calls = []

    def step_rows(self, tokens, active, out_tokens=True):
        self.calls.append(("rows", tokens.clone(), active.clone(), bool(out_tokens)))
        if out_tokens:
            return torch.zeros(active.numel(), 1, dtype=torch.long)
        return torch.ones(active.numel(), 1, self.hidden)

    def step_hidden_rows(self, hidden, active, out_tokens=True):
        self.calls.append(("hidden_rows", hidden.clone(), active.clone(), bool(out_tokens)))
        if out_tokens:
            return torch.arange(active.numel()).view(active.numel(), 1)
        return torch.ones(active.numel(), 1, self.hidden)

    def apply_head_rows(self, hidden, active):
        self.calls.append(("head_rows", hidden.clone(), active.clone()))
        return (torch.arange(active.numel()) + 7).view(active.numel(), 1)

    def set_sampling(self, *args, **kwargs):
        pass


class RowEngineModeTests(unittest.TestCase):
    def test_modes(self):
        cases = [
            ((True, True, False), (True, True, False)),
            ((True, True, True), (True, False, True)),
            ((True, False, True), (True, False, False)),
            ((False, True, False), (False, True, False)),
            ((False, True, True), (False, False, True)),
            ((False, False, True), (False, False, False)),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                self.assertEqual(row_engine_modes(*args), expected)


class RowEngineSchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_token_input_rows_batch_and_return_hidden(self):
        executor = _FakeRowExecutor()
        engine = RowEngine(executor, 2, token_in=True, token_out=False)
        self.assertEqual({engine.acquire(), engine.acquire()}, {0, 1})

        results = await _gather(engine.step(0, 11), engine.step(1, 12))

        self.assertEqual(len(executor.calls), 1)
        kind, tokens, active, out_tokens = executor.calls[0]
        self.assertEqual(kind, "rows")
        self.assertFalse(out_tokens)
        self.assertEqual(active.tolist(), [True, True])
        self.assertEqual(tokens.tolist(), [[11], [12]])
        self.assertTrue(all(r.shape == (1, 1, 4) for r in results))

    async def test_hidden_input_rows_batch_and_return_tokens(self):
        executor = _FakeRowExecutor()
        engine = RowEngine(executor, 2, token_in=False, token_out=True)

        results = await _gather(
            engine.step_hidden(0, torch.zeros(1, 1, 4)),
            engine.step_hidden(1, torch.ones(1, 1, 4)),
        )

        self.assertEqual(len(executor.calls), 1)
        kind, _hidden, active, out_tokens = executor.calls[0]
        self.assertEqual(kind, "hidden_rows")
        self.assertTrue(out_tokens)
        self.assertEqual(active.tolist(), [True, True])
        self.assertEqual(results, [0, 1])

    async def test_edge_head_batches_after_downstream(self):
        executor = _FakeRowExecutor()
        engine = RowEngine(
            executor, 2, token_in=True, token_out=False, head_only=True,
        )

        results = await _gather(
            engine.apply_head(0, torch.zeros(1, 1, 4)),
            engine.apply_head(1, torch.ones(1, 1, 4)),
        )

        self.assertEqual(len(executor.calls), 1)
        kind, _hidden, active = executor.calls[0]
        self.assertEqual(kind, "head_rows")
        self.assertEqual(active.tolist(), [True, True])
        self.assertEqual(results, [7, 8])

    async def test_wrong_input_mode_is_rejected(self):
        executor = _FakeRowExecutor()
        engine = RowEngine(executor, 1, token_in=True, token_out=False)
        with self.assertRaises(RuntimeError):
            await engine.step_hidden(0, torch.zeros(1, 1, 4))
        engine = RowEngine(executor, 1, token_in=False, token_out=False)
        with self.assertRaises(RuntimeError):
            await engine.step(0, 3)

    async def test_batch_server_scatters_rows(self):
        executor = _FakeRowExecutor()
        engine = RowEngine(executor, 3, token_in=False, token_out=True)
        results = await engine.step_hidden_batch(
            [2, 0], torch.zeros(2, 1, 4)
        )
        self.assertEqual(executor.calls[-1][2].tolist(), [True, False, True])
        self.assertEqual(results.tolist(), [[2], [0]])

    async def test_batch_frame_roundtrip_including_compression(self):
        hidden = torch.randn(16, 1, 1024, dtype=torch.float16)
        frame = _encode_batch_request(0, list(range(16)), hidden)
        reader = asyncio.StreamReader()
        reader.feed_data(frame)
        reader.feed_eof()
        kind, payload = await _read_frame(reader)
        self.assertEqual(kind, "B")
        flags, row_ids, decoded = payload
        self.assertEqual(row_ids, list(range(16)))
        self.assertEqual(decoded.dtype, torch.float16)
        self.assertTrue(torch.equal(decoded, hidden))

    async def test_batch_frame_compression_flag_and_fp32(self):
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                hidden = torch.zeros(16, 1, 1024, dtype=dtype)
                frame = _encode_batch_request(0, list(range(16)), hidden)
                reader = asyncio.StreamReader()
                reader.feed_data(frame)
                reader.feed_eof()
                _kind, (flags, _rows, decoded) = await _read_frame(reader)
                self.assertTrue(flags & _BATCH_COMPRESSED)
                self.assertEqual(decoded.dtype, dtype)
                self.assertTrue(torch.equal(decoded, hidden))

    async def test_batch_frame_timing_metadata(self):
        hidden = torch.randn(4, 1, 1024, dtype=torch.float16)
        ready = {}
        frame = _encode_batch_request(0, list(range(4)), hidden, timing=ready)
        self.assertEqual(ready["raw_bytes"], 4 * 1024 * 2)
        self.assertEqual(ready["wire_bytes"], len(frame))
        reader = asyncio.StreamReader()
        reader.feed_data(frame)
        reader.feed_eof()
        received = {}
        kind, (flags, row_ids, decoded) = await _read_frame(reader, timing=received)
        self.assertEqual(kind, "B")
        self.assertEqual(row_ids, [0, 1, 2, 3])
        self.assertGreater(received["raw_recv_us"], 0)
        self.assertGreaterEqual(received["parse_ms"], 0.0)
        self.assertTrue(torch.equal(decoded, hidden))

    async def test_batch_hello(self):
        reader = asyncio.StreamReader()
        reader.feed_data(_encode_batch_hello(32))
        reader.feed_eof()
        kind, payload = await _read_frame(reader)
        self.assertEqual((kind, payload), ("K", 32))


async def _gather(*aws):
    return await asyncio.gather(*aws)


if __name__ == "__main__":
    unittest.main()
