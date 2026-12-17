"""Scheduling tests for the cross-node chain row engine.

Uses a fake executor with the same row methods as MonolithicSpanExecutor, so the
tests exercise batching, input/output modes and the edge head without a GPU.
"""

from __future__ import annotations

import unittest

import torch

from bloombee.server.decode_chain import RowEngine, row_engine_modes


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


async def _gather(*aws):
    import asyncio

    return await asyncio.gather(*aws)


if __name__ == "__main__":
    unittest.main()
