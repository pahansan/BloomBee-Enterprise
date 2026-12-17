"""Synchronous decode chain: the pipeline generates, the client only collects.

A BloomBee client normally drives every token: it embeds, sends hidden states
to the first worker, the last worker sends hidden states back, the client runs
the LM head and starts over. Every token therefore pays a full client round
trip (two libp2p exchanges) on top of the pipeline itself.

This module keeps the autoregressive loop *inside* the pipeline. Two layouts
are supported and both talk over one persistent TCP connection per hop (the
DHT is not on the data path):

1. Linear - the last stage owns the lm_head:

       client --T--> head stage (embed + first layers)
                           |  --H-->  tail stage (last layers + lm_head)
                           |  <--T--   next token
       client <--T----------+

2. Edge node (BLOOMBEE_HEAD_ON_EDGE=1) - the stage that embeds also owns the
   head, so a CPU laptop never has to stream the huge fp32 lm_head:

       client --T--> edge stage (embed + layers 0:k + norm + lm_head)
                           |  --H-->  middle stage (layers k:n, no head)
                           |  <--H--
                      applies the lm_head locally --T--> client

Frames (no protobuf envelope):
    'T' + u32 n + int64[n]                  token ids
    'h'/'H' + u32 rows + u32 dim + f16/f32[...] hidden states
    'G' + u32 k                             generate k tokens from the last one
    'S' + u32 flags + u32 rows + u32 max_len  greeting: what this stage can do
    'P' + u32 T_milli + u32 p_milli + u32 seed  per-session sampling parameters
    'K' + u32 rows                          batch-link handshake
    'B' + headers + row ids + f16/f32[...]  one batched inter-stage step
    'C' + u32 row + sampling fields         per-row sampling on a batch link

A token/hidden frame with more than one element starts a new session, a
single-element frame continues the current one.

The batch link is the performance-critical path for a multi-stage pipeline: one
frame carries every row that took part in a local replay, and the answer carries
the tokens (or hidden states) for all of them.  Per-row TCP connections serialise
every hidden state at the link rate before the receiver can even start a batch,
so a wide row engine over a slow link otherwise pays a batch-window timeout on
every step.
"""
from __future__ import annotations

import asyncio
import logging
import os
import struct
import threading
import time
from typing import Any, Optional, Tuple

import torch

try:
    import zstandard as _zstd
except Exception:  # optional: the batched link simply stays uncompressed
    _zstd = None

logger = logging.getLogger(__name__)

TRACE = os.environ.get("BLOOMBEE_CHAIN_TRACE", "0") == "1"
CHAIN_TIMING = os.environ.get("BLOOMBEE_CHAIN_TIMING", "0") == "1"

_U32 = struct.Struct("!I")
MAX_HIDDEN_ROWS = 8192


def _wall_us() -> int:
    """Wall-clock microseconds.  Stage timing needs comparable clocks across hosts."""
    return time.time_ns() // 1000


def _call_timed(fn):
    """Run one graph call on a worker thread and return (output, GPU ms)."""
    if torch.cuda.is_available():
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        return out, float(start.elapsed_time(end))
    start = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - start) * 1000.0

# On the GPU fast path the executor already computes in fp16. Widening the same
# values to fp32 for transport doubled every hidden-state frame for no gain;
# BLOOMBEE_CHAIN_HIDDEN_DTYPE=float32 restores the old wire format for debugging.
_HIDDEN_DTYPE_NAME = os.environ.get("BLOOMBEE_CHAIN_HIDDEN_DTYPE", "float16").strip().lower()
_HIDDEN_DTYPE = torch.float32 if _HIDDEN_DTYPE_NAME in ("float32", "fp32") else torch.float16

_BATCH_PREFILL = 1
_BATCH_FP16 = 2
_BATCH_COMPRESSED = 4

_CHAIN_COMPRESS = os.environ.get("BLOOMBEE_CHAIN_COMPRESS", "1").strip().lower() not in (
    "0", "false", "no", "off",
)
_CHAIN_COMPRESS_LEVEL = int(os.environ.get("BLOOMBEE_CHAIN_COMPRESS_LEVEL", "1"))
_CHAIN_COMPRESS_MIN_BYTES = int(
    os.environ.get("BLOOMBEE_CHAIN_COMPRESS_MIN_BYTES", "32768")
)
_zstd_local = threading.local()


def _zstd_compressor():
    compressor = getattr(_zstd_local, "compressor", None)
    if compressor is None:
        compressor = _zstd.ZstdCompressor(level=_CHAIN_COMPRESS_LEVEL)
        _zstd_local.compressor = compressor
    return compressor


def _zstd_decompressor():
    decompressor = getattr(_zstd_local, "decompressor", None)
    if decompressor is None:
        decompressor = _zstd.ZstdDecompressor()
        _zstd_local.decompressor = decompressor
    return decompressor


def _trace_frame(role: str, t0: float, *, local: float, down: float, payload: torch.Tensor) -> None:
    if not TRACE:
        return
    total = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "[CHAIN_STEP] role=%s cols=%d local=%.2f ms downstream=%.2f ms total=%.2f ms",
        role, payload.shape[1], local * 1000.0, down * 1000.0, total,
    )


def _encode_tokens(ids: torch.Tensor) -> bytes:
    flat = ids.reshape(-1).to(torch.int64).cpu().contiguous()
    return b"T" + _U32.pack(flat.numel()) + flat.numpy().tobytes()


def _encode_hidden(hidden: torch.Tensor) -> bytes:
    if hidden.dim() == 3:
        b, t, d = hidden.shape
        rows, dim = b * t, d
    else:  # [rows, dim]
        rows, dim = hidden.shape
    flat = hidden.reshape(rows, dim).detach().to(_HIDDEN_DTYPE).cpu().contiguous()
    kind = b"h" if _HIDDEN_DTYPE == torch.float16 else b"H"
    return kind + _U32.pack(rows) + _U32.pack(dim) + flat.numpy().tobytes()


def _encode_count(k: int) -> bytes:
    return b"G" + _U32.pack(int(k))


def _encode_hello(sampling: bool, rows: int, max_len: int, batch_link: bool = False) -> bytes:
    """Greeting: what this stage can do, so a client can tell greedy from sampled.

    Bit 1 advertises that this stage accepts the batched inter-stage protocol.
    It is only set for a terminal row-engine stage; an upstream stage asks its
    downstream with a probe and falls back to per-session links when it is absent.
    """
    flags = (1 if sampling else 0) | (2 if batch_link else 0)
    return b"S" + _U32.pack(flags) + _U32.pack(int(rows)) + _U32.pack(int(max_len))


def _encode_sampling(temperature: float, top_p: float, seed: int) -> bytes:
    return (b"P" + _U32.pack(int(round(max(0.0, temperature) * 1000)))
            + _U32.pack(int(round(min(1.0, max(0.0, top_p)) * 1000)))
            + _U32.pack(int(seed) & 0xFFFFFFFF))


def _encode_frame(kind: str, value: torch.Tensor) -> bytes:
    return _encode_tokens(value) if kind == "T" else _encode_hidden(value)


def _encode_batch_request(flags: int, row_ids: list[int], hidden: torch.Tensor,
                          *, timing: Optional[dict] = None) -> bytes:
    """One B frame: batch header, row ids, then the hidden rows.

    `hidden` is [count, t, dim]. Decode uses t=1 for a batch of rows, prefill
    uses count=1 and t=prompt length. The payload keeps the executor's fp16
    values instead of widening them to fp32; on links where the payload is
    large enough, the high byte lane is zstd-compressed.
    """
    if hidden.dim() == 2:
        hidden = hidden.unsqueeze(0)
    count, t, dim = hidden.shape
    if count != len(row_ids) or count <= 0 or t <= 0:
        raise ValueError("batch frame must have one row id per hidden row")
    dtype = hidden.dtype if hidden.dtype in (torch.float16, torch.float32) else _HIDDEN_DTYPE
    if dtype == torch.float16:
        flags |= _BATCH_FP16
    send_start = time.perf_counter() if timing is not None else 0.0
    payload = hidden.detach().to(dtype).cpu().contiguous()
    gpu2cpu_end = time.perf_counter() if timing is not None else 0.0
    ids = struct.pack(f"!{count}I", *[int(r) for r in row_ids])
    raw = payload.numpy().tobytes()
    body = raw
    # The high byte lane of fp16 activations is the compressible one: it holds
    # the sign, exponent and top mantissa bits.  Keeping the low lane raw gives
    # the same ratio as compressing both, at half the CPU cost.
    if (_CHAIN_COMPRESS and _zstd is not None
            and len(raw) >= _CHAIN_COMPRESS_MIN_BYTES):
        elem = payload.element_size()
        numel = count * t * dim
        if elem == 2:
            high, low = raw[1::2], raw[0::2]
        else:
            high = raw[3::4]
            low = bytearray(len(raw) - numel)
            low[0::3] = raw[0::4]
            low[1::3] = raw[1::4]
            low[2::3] = raw[2::4]
            low = bytes(low)
        comp_high = _zstd_compressor().compress(high)
        body = _U32.pack(len(comp_high)) + comp_high + low
        if len(body) < len(raw):
            flags |= _BATCH_COMPRESSED
        else:
            body = raw
    header = struct.pack("!IIII", int(flags), count, t, dim)
    frame = b"B" + header + ids + body
    if timing is not None:
        timing["gpu2cpu_ms"] = (gpu2cpu_end - send_start) * 1000.0
        timing["encode_ms"] = (time.perf_counter() - gpu2cpu_end) * 1000.0
        timing["raw_bytes"] = len(raw)
        timing["wire_bytes"] = len(frame)
    return frame


def _encode_batch_hello(rows: int) -> bytes:
    return b"K" + _U32.pack(int(rows))


def _encode_batch_sampling(row: int, temperature: float, top_p: float, seed: int) -> bytes:
    return (b"C" + _U32.pack(int(row))
            + _U32.pack(int(round(max(0.0, temperature) * 1000)))
            + _U32.pack(int(round(min(1.0, max(0.0, top_p)) * 1000)))
            + _U32.pack(int(seed) & 0xFFFFFFFF))


async def _read_frame(reader: asyncio.StreamReader,
                      *, timing: Optional[dict] = None) -> Tuple[str, Any]:
    kind = await reader.readexactly(1)
    if kind == b"T":
        (n,) = _U32.unpack(await reader.readexactly(4))
        raw = await reader.readexactly(8 * n)
        return "T", torch.frombuffer(bytearray(raw), dtype=torch.int64).view(1, n)
    if kind == b"G":
        (k,) = _U32.unpack(await reader.readexactly(4))
        return "G", int(k)
    if kind == b"S":  # server greeting: flags, rows, max_len
        flags, rows, max_len = struct.unpack("!III", await reader.readexactly(12))
        return "S", bool(flags & 1), int(rows), int(max_len), bool(flags & 2)
    if kind == b"P":  # per-session sampling: temperature, top-p (milli), seed
        t_ms, p_ms, seed = struct.unpack("!III", await reader.readexactly(12))
        return "P", (t_ms / 1000.0, p_ms / 1000.0, int(seed))
    if kind in (b"H", b"h"):
        (rows,) = _U32.unpack(await reader.readexactly(4))
        (dim,) = _U32.unpack(await reader.readexactly(4))
        if rows > MAX_HIDDEN_ROWS:
            raise ValueError(f"hidden frame too large: rows={rows}")
        dtype = torch.float16 if kind == b"h" else torch.float32
        width = 2 if dtype == torch.float16 else 4
        raw = await reader.readexactly(width * rows * dim)
        return "H", torch.frombuffer(bytearray(raw), dtype=dtype).view(1, rows, dim)
    if kind == b"K":
        (rows,) = _U32.unpack(await reader.readexactly(4))
        return "K", int(rows)
    if kind == b"B":
        flags, count, t, dim = struct.unpack("!IIII", await reader.readexactly(16))
        if count <= 0 or count > MAX_HIDDEN_ROWS or t <= 0:
            raise ValueError(f"bad batch shape: count={count} t={t}")
        raw_ids = await reader.readexactly(4 * count)
        row_ids = list(struct.unpack(f"!{count}I", raw_ids))
        dtype = torch.float16 if flags & _BATCH_FP16 else torch.float32
        width = 2 if dtype == torch.float16 else 4
        raw_size = width * count * t * dim
        if flags & _BATCH_COMPRESSED:
            if _zstd is None:
                raise RuntimeError("compressed batch frame requires the zstandard package")
            (comp_len,) = _U32.unpack(await reader.readexactly(4))
            comp_high = await reader.readexactly(comp_len)
            numel = count * t * dim
            low = await reader.readexactly(raw_size - numel)
            if timing is not None:
                timing["raw_recv_us"] = _wall_us()
                parse_start = time.perf_counter()
            high = _zstd_decompressor().decompress(
                comp_high, max_output_size=numel
            )
            if len(high) != numel:
                raise ValueError("compressed high lane has the wrong size")
            raw = bytearray(raw_size)
            if width == 2:
                raw[1::2] = high
                raw[0::2] = low
            else:
                raw[3::4] = high
                raw[0::4] = low[0::3]
                raw[1::4] = low[1::3]
                raw[2::4] = low[2::3]
            raw = bytes(raw)
        else:
            raw = await reader.readexactly(raw_size)
            if timing is not None:
                timing["raw_recv_us"] = _wall_us()
                parse_start = time.perf_counter()
        hidden = torch.frombuffer(bytearray(raw), dtype=dtype).view(count, t, dim)
        if timing is not None:
            timing["parse_ms"] = (time.perf_counter() - parse_start) * 1000.0
            timing["payload_bytes"] = raw_size
        return "B", (flags, row_ids, hidden)
    if kind == b"C":
        row, t_ms, p_ms, seed = struct.unpack("!IIII", await reader.readexactly(16))
        return "C", (int(row), t_ms / 1000.0, p_ms / 1000.0, int(seed))
    raise ValueError(f"bad frame kind {kind!r}")


async def _write_frame(writer: asyncio.StreamWriter, kind: str, value: torch.Tensor,
                      drain: bool = True) -> None:
    """Send one frame; `drain=False` lets a token stream fill the socket buffer first.

    A token frame is 13 bytes, and awaiting `drain()` for each of them costs an event
    loop turn per token on the hot path. The buffer is flushed once it grows past
    64 KiB (or when the caller asks), which keeps backpressure for a slow client.
    """
    writer.write(_encode_frame(kind, value))
    if drain or writer.transport.get_write_buffer_size() > (1 << 16):
        await writer.drain()


class ChainClient:
    """Bidirectional exchange with the next stage."""

    def __init__(self, host: str, port: int) -> None:
        self._host, self._port = host, port
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None

    async def connect(self, timeout: float = 5.0) -> None:
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self._host, self._port, limit=1 << 22), timeout
        )
        try:  # one small frame per token must not wait for Nagle
            self._writer.get_extra_info("socket").setsockopt(6, 1, 1)
        except Exception:
            pass
        kind, *info = await _read_frame(self._reader)  # the stage greets first
        if kind != "S":
            raise RuntimeError(f"unexpected greeting {kind!r}")
        self.info = tuple(info)
        self.batch_link = bool(info[3]) if len(info) > 3 else False

    async def send_sampling(self, temperature: float, top_p: float, seed: int) -> None:
        """Pass a session's parameters to the stage that actually decides tokens."""
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_sampling(temperature, top_p, seed))
        await self._writer.drain()

    async def exchange(self, kind: str, payload: torch.Tensor) -> Tuple[str, torch.Tensor]:
        """Send one frame and return whatever kind of frame the downstream sent back."""
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_frame(kind, payload))
        await self._writer.drain()
        return await _read_frame(self._reader)

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


class ChainBatchLink:
    """One batched TCP link to the next stage.

    All rows of a stage share this connection. A decode step gathers the hidden
    output of every row that just ran, sends one B frame, and scatters the
    returned tokens (or hidden states) back to the waiting sessions. This is
    what lets a wide row engine work over a slow link: the receiver gets the
    whole batch at once instead of one serialised 2-4 KiB frame per row, and no
    per-step window has to guess when the last frame will arrive.
    """

    def __init__(self, host: str, port: int, engine: "RowEngine") -> None:
        self._host, self._port = host, port
        self.engine = engine
        self.rows = int(engine.rows)
        self.hidden_dtype = getattr(engine.executor, "dtype", torch.float16)
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        # One request is in flight at a time. Prefills and controls take the
        # same lock so their frames cannot interleave with a decode batch.
        self._lock = asyncio.Lock()
        self._pending: dict[int, tuple[torch.Tensor, asyncio.Future]] = {}
        self._task: Optional[asyncio.Task] = None
        self._decode_seq = 0
        self._window = float(
            os.environ.get("BLOOMBEE_CHAIN_BATCH_LINK_WINDOW_MS", "5.0")
        ) / 1000.0

    async def _ensure(self) -> None:
        if self._writer is not None:
            return
        reader, writer = await asyncio.open_connection(
            self._host, self._port, limit=1 << 22
        )
        try:
            writer.get_extra_info("socket").setsockopt(6, 1, 1)
        except Exception:
            pass
        kind, *info = await _read_frame(reader)
        if kind != "S":
            raise RuntimeError(f"unexpected greeting {kind!r}")
        if len(info) < 4 or not info[3]:
            raise RuntimeError("downstream does not accept the batched chain link")
        if int(info[1]) != self.rows:
            raise RuntimeError(
                f"batched link width mismatch: upstream {self.rows}, downstream {info[1]}"
            )
        self._reader, self._writer = reader, writer
        if CHAIN_TIMING:
            self._decode_seq = 0
        self._writer.write(_encode_batch_hello(self.rows))
        await self._writer.drain()

    async def _exchange(self, frame: bytes,
                        *, timing: Optional[dict] = None) -> Tuple[str, torch.Tensor]:
        async with self._lock:
            await self._ensure()
            write_start = time.perf_counter() if timing is not None else 0.0
            if timing is not None:
                timing["send_start_us"] = _wall_us()
            self._writer.write(frame)
            await self._writer.drain()
            if timing is not None:
                timing["cpu2nic_ms"] = (time.perf_counter() - write_start) * 1000.0
                timing["send_end_us"] = _wall_us()
            response = await _read_frame(self._reader)
            if timing is not None:
                timing["reply_done_us"] = _wall_us()
            return response

    async def _control(self, frame: bytes) -> None:
        async with self._lock:
            await self._ensure()
            self._writer.write(frame)
            await self._writer.drain()

    async def set_sampling(self, row: int, temperature: float, top_p: float, seed: int) -> None:
        await self._control(
            _encode_batch_sampling(row, temperature, top_p, seed)
        )

    async def prefill(self, row: int, hidden: torch.Tensor) -> Tuple[str, torch.Tensor]:
        if hidden.dim() == 2:
            hidden = hidden.unsqueeze(0)
        frame = _encode_batch_request(_BATCH_PREFILL, [row], hidden)
        return await self._exchange(frame)

    async def decode(self, row: int, hidden: torch.Tensor) -> Any:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        self._pending[row] = (hidden, fut)
        if self._task is None or self._task.done():
            self._task = loop.create_task(self._pump())
        return await fut

    async def _settle(self) -> None:
        active = max(1, int(self.engine.active))
        if self._window <= 0 or len(self._pending) >= active:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._window
        while len(self._pending) < active:
            remain = deadline - loop.time()
            if remain <= 0:
                break
            await asyncio.sleep(min(0.0005, remain))

    async def _pump(self) -> None:
        loop = asyncio.get_running_loop()
        while self._pending:
            await self._settle()
            batch, self._pending = self._pending, {}
            rows = list(batch)
            try:
                # Preserve the request's row order so the reply's columns match.
                hidden = torch.cat(
                    [batch[r][0].reshape(1, 1, -1).to(self.hidden_dtype) for r in rows],
                    dim=0,
                )
                timing = {} if CHAIN_TIMING else None
                frame = _encode_batch_request(0, rows, hidden, timing=timing)
                kind, out = await self._exchange(frame, timing=timing)
                if timing is not None:
                    self._decode_seq += 1
                    logger.info(
                        "[CHAIN_TIMING] event=tx seq=%d rows=%d bytes=%d raw_bytes=%d "
                        "gpu2cpu_ms=%.3f encode_ms=%.3f cpu2nic_ms=%.3f send_end_us=%d",
                        self._decode_seq, len(rows),
                        timing.get("wire_bytes", 0), timing.get("raw_bytes", 0),
                        timing.get("gpu2cpu_ms", 0.0), timing.get("encode_ms", 0.0),
                        timing.get("cpu2nic_ms", 0.0), timing.get("send_end_us", 0),
                    )
                if kind == "T":
                    out = out.reshape(-1)
                    if out.numel() != len(rows):
                        raise RuntimeError(
                            f"batched link answered {out.numel()} tokens for {len(rows)} rows"
                        )
                    values = [
                        ("T", torch.tensor([[int(out[i])]], dtype=torch.long))
                        for i in range(len(rows))
                    ]
                elif kind == "H":
                    if out.shape[1] != len(rows):
                        raise RuntimeError(
                            f"batched link answered {out.shape[1]} rows for {len(rows)}"
                        )
                    values = [("H", out[:, i:i + 1, :]) for i in range(len(rows))]
                else:
                    raise RuntimeError(f"batched link answered with {kind!r}")
            except Exception as exc:
                for _hidden, fut in batch.values():
                    if not fut.done():
                        fut.set_exception(exc)
                self._pending.clear()
                return
            for row, value in zip(rows, values):
                _hidden, fut = batch[row]
                if not fut.done():
                    fut.set_result(value)


class RowEngine:
    """Batch one local span step per row; each row is one chain session.

    The replay width is the deployment's `rows` (BLOOMBEE_CHAIN_BATCH), never the
    number of clients currently online: a narrower GEMM selects a different tiling,
    and at an fp16 near-tie that flips a token. With a fixed width the same prompt
    decodes to the same tokens whether one client is connected or all of them.

    A stage owns one executor with `rows` KV slots. Each connection takes a row;
    a scheduler collects the pending input of every row and hands them to one
    replay, then scatters the results. The same scheduler works for token-input
    first stages and hidden-input downstream stages. A stage with a downstream
    link can additionally batch the head-only graph after the downstream answer.
    """

    def __init__(self, executor: Any, rows: int, *, token_in: bool = True,
                 token_out: bool = True, head_only: bool = False) -> None:
        self.executor = executor
        self.rows = int(rows)
        self.token_in = bool(token_in)
        self.token_out = bool(token_out)
        self.head_only = bool(head_only)
        self.hidden_dtype = getattr(executor, "dtype", torch.float32)
        self._free = list(range(self.rows))
        self._pending = {}
        self._task: Optional[asyncio.Task] = None
        self._pending_head = {}
        self._head_task: Optional[asyncio.Task] = None
        # prefill/step/head all run in worker threads; the executor's KV, row
        # buffers and sampling counters are shared, so they must never overlap
        self._lock = asyncio.Lock()

    @property
    def active(self) -> int:
        """How many connections hold a row right now (the batch they can form)."""
        return self.rows - len(self._free)

    def set_sampling(self, row: int, temperature: float, top_p: float, seed: int) -> None:
        self.executor.set_sampling(temperature, top_p, seed, row)

    def acquire(self) -> Optional[int]:
        return self._free.pop() if self._free else None

    def release(self, row: int) -> None:
        self._free.append(row)

    async def prefill(self, row: int, payload: torch.Tensor) -> torch.Tensor:
        """Prompt of one row: tokens for a first stage, hidden for a later stage."""
        loop = asyncio.get_running_loop()
        async with self._lock:
            if self.token_in:
                fn = lambda: self.executor.prefill_row(
                    row, payload, out_tokens=self.token_out)
            else:
                fn = lambda: self.executor.prefill_hidden_row(
                    row, payload, out_tokens=self.token_out)
            return await loop.run_in_executor(None, fn)

    async def step(self, row: int, token: int) -> Any:
        if not self.token_in:
            raise RuntimeError("row engine: this stage takes hidden states, not token ids")
        return await self._enqueue(row, int(token))

    async def step_hidden(self, row: int, hidden: torch.Tensor) -> Any:
        if self.token_in:
            raise RuntimeError("row engine: this stage takes token ids, not hidden states")
        return await self._enqueue(row, hidden)

    async def step_hidden_batch(self, row_ids: list[int], hidden: torch.Tensor) -> torch.Tensor:
        """Decode a whole batch received on the batched inter-stage link.

        The executor's graph is fixed at the deployment width, so the batch is
        scattered into a full-width buffer and the inactive rows are padded. The
        worker thread runs the same replay as the per-row scheduler would; only
        the transport changed.
        """
        if self.token_in:
            raise RuntimeError("row engine: this stage takes token ids, not hidden states")
        if hidden.dim() != 3 or hidden.shape[1] != 1:
            raise RuntimeError("row engine: a decode batch must be [count, 1, hidden]")
        if any(r < 0 or r >= self.rows for r in row_ids):
            raise RuntimeError("row engine: batch row id out of range")
        if len(set(row_ids)) != len(row_ids):
            raise RuntimeError("row engine: duplicate row id in batch")
        copy_start = time.perf_counter() if CHAIN_TIMING else 0.0
        full = torch.zeros(
            self.rows, 1, self.executor.hidden, dtype=self.hidden_dtype
        )
        active = torch.zeros(self.rows, dtype=torch.bool)
        for i, row in enumerate(row_ids):
            full[row] = hidden[i, 0].to(self.hidden_dtype)
            active[row] = True
        h2d_ms = 0.0
        if CHAIN_TIMING:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            h2d_ms = (time.perf_counter() - copy_start) * 1000.0
        loop = asyncio.get_running_loop()
        async with self._lock:
            fn = lambda: self.executor.step_hidden_rows(
                full, active, out_tokens=self.token_out
            )
            if CHAIN_TIMING:
                out, compute_ms = await loop.run_in_executor(
                    None, _call_timed, fn
                )
            else:
                out = await loop.run_in_executor(None, fn)
        if CHAIN_TIMING:
            logger.info(
                "[CHAIN_TIMING] event=tail_compute rows=%d h2d_ms=%.3f compute_ms=%.3f",
                len(row_ids), h2d_ms, compute_ms,
            )
        return out[row_ids]

    async def _enqueue(self, row: int, payload: Any) -> Any:
        fut = asyncio.get_running_loop().create_future()
        self._pending[row] = (payload, fut)
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._pump())
        return await fut

    def _window(self) -> float:
        return float(os.environ.get("BLOOMBEE_CHAIN_BATCH_WINDOW_MS", "1.0")) / 1000.0

    async def _settle(self, pending: dict, active: int) -> None:
        """Wait up to the batch window, but return as soon as every active row is in.

        A fixed `sleep(window)` paid the whole window even when all sessions
        submitted together; over a slow link that made a larger window strictly
        worse. Polling the pending count at sub-millisecond granularity keeps the
        latency of a full batch small while still allowing a longer window to
        synchronize jittery clients.
        """
        window = self._window()
        if window <= 0 or len(pending) >= active:
            return
        loop = asyncio.get_running_loop()
        deadline = loop.time() + window
        while len(pending) < active:
            remain = deadline - loop.time()
            if remain <= 0:
                break
            await asyncio.sleep(min(0.0005, remain))

    async def _pump(self) -> None:
        loop = asyncio.get_running_loop()
        while self._pending:
            await self._settle(self._pending, self.active)
            batch, self._pending = self._pending, {}
            active = torch.zeros(self.rows, dtype=torch.bool)
            if self.token_in:
                tokens = torch.zeros(self.rows, 1, dtype=torch.long)
                for row, (tok, _) in batch.items():
                    tokens[row, 0] = int(tok)
                    active[row] = True
                fn = lambda: self.executor.step_rows(
                    tokens, active, out_tokens=self.token_out)
            else:
                hidden = torch.zeros(self.rows, 1, self.executor.hidden, dtype=self.hidden_dtype)
                for row, (hid, _) in batch.items():
                    h = hid[:, -1:] if hid.dim() == 3 and hid.shape[1] > 1 else hid
                    hidden[row] = h.reshape(1, 1, -1)[0, 0].detach().cpu().to(self.hidden_dtype)
                    active[row] = True
                fn = lambda: self.executor.step_hidden_rows(
                    hidden, active, out_tokens=self.token_out)
            _t0 = time.perf_counter()
            try:
                async with self._lock:
                    if CHAIN_TIMING:
                        out, compute_ms = await loop.run_in_executor(
                            None, _call_timed, fn
                        )
                    else:
                        out = await loop.run_in_executor(None, fn)
            except Exception as exc:  # fail the waiters instead of leaving them hanging
                for row, (_, fut) in batch.items():
                    if not fut.done():
                        fut.set_exception(exc)
                self._pending.clear()
                return
            if CHAIN_TIMING:
                logger.info(
                    "[CHAIN_TIMING] event=compute role=%s rows=%d compute_ms=%.3f",
                    "first" if self.token_in else "middle",
                    int(active.sum()), compute_ms,
                )
            if TRACE:
                logger.info("[CHAIN_BATCH] rows=%s active=%d took=%.2f ms",
                            sorted(batch), int(active.sum()), (time.perf_counter() - _t0) * 1000)
            for row, (_, fut) in batch.items():
                if not fut.done():
                    if self.token_out:
                        fut.set_result(int(out[row, 0]))
                    else:
                        fut.set_result(out[row:row + 1])

    async def apply_head(self, row: int, hidden: torch.Tensor) -> int:
        """Apply the edge node's head to a downstream hidden answer."""
        if not self.head_only:
            raise RuntimeError("row engine: head-only mode is not enabled")
        fut = asyncio.get_running_loop().create_future()
        self._pending_head[row] = (hidden, fut)
        if self._head_task is None or self._head_task.done():
            self._head_task = asyncio.get_running_loop().create_task(self._pump_head())
        return await fut

    async def _pump_head(self) -> None:
        loop = asyncio.get_running_loop()
        while self._pending_head:
            await self._settle(self._pending_head, self.active)
            batch, self._pending_head = self._pending_head, {}
            hidden = torch.zeros(self.rows, 1, self.executor.hidden, dtype=self.hidden_dtype)
            active = torch.zeros(self.rows, dtype=torch.bool)
            for row, (hid, _) in batch.items():
                h = hid[:, -1:] if hid.dim() == 3 and hid.shape[1] > 1 else hid
                hidden[row] = h.reshape(1, 1, -1)[0, 0].detach().cpu().to(self.hidden_dtype)
                active[row] = True
            _t0 = time.perf_counter()
            try:
                async with self._lock:
                    out = await loop.run_in_executor(
                        None, lambda: self.executor.apply_head_rows(hidden, active))
            except Exception as exc:
                for row, (_, fut) in batch.items():
                    if not fut.done():
                        fut.set_exception(exc)
                self._pending_head.clear()
                return
            if TRACE:
                logger.info("[CHAIN_HEAD] rows=%s took=%.2f ms",
                            sorted(batch), (time.perf_counter() - _t0) * 1000)
            for row, (_, fut) in batch.items():
                if not fut.done():
                    fut.set_result(int(out[row, 0]))


def row_engine_modes(want_embed: bool, want_head: bool,
                     has_next: bool) -> tuple[bool, bool, bool]:
    """Modes a chain stage needs from its row executor.

    The first stage takes token ids from the client; every later stage takes
    hidden states.  A stage applies the head locally only when it is the end of
    the pipeline.  With a downstream link the head is applied *after* the
    downstream answered, so the local span emits hidden states.
    """
    return (
        bool(want_embed),
        bool(want_head and not has_next),
        bool(want_head and has_next),
    )


class ChainStage:
    """One pipeline stage.

    With a row engine, a connection claims a row when its first frame arrives and
    returns it on close; without one, each connection takes an executor replica
    from the shared MonolithicPool. A replica is returned when the connection
    closes, so a chain session never touches an RPC session's KV cache.
    """

    def __init__(
        self,
        pool: Any,
        want_embed: bool,
        want_head: bool,
        next_addr: Optional[str] = None,
        engine: Optional[RowEngine] = None,
    ) -> None:
        self.pool = pool
        self.want_embed = want_embed
        self.want_head = want_head
        self.next_addr = next_addr
        # A row engine can sit on any stage: token-in first stage, hidden-in
        # downstream stage, or an edge stage that applies the head after the
        # downstream answer.  Its flags were chosen by the server together with
        # the executor's row graphs.
        self.engine = engine
        self.max_len = int(getattr(pool.executor(0), "max_len", 0))
        # set by the startup probe: this stage may have no head, but a later one has
        self.downstream_sampling = False
        self.downstream_batch = False
        self.downstream_rows = 0
        # one shared, batched link for every row when the downstream accepts it
        self.batch_link: Optional[ChainBatchLink] = None

    def sampling_enabled(self) -> bool:
        """Can this chain sample? Either here or on the stage that owns the head."""
        executor = self.engine.executor if self.engine is not None else self.pool.executor(0)
        local = bool(getattr(executor, "_samp_rows", None) or getattr(executor, "_samp_single", None))
        return bool(local or (self.next_addr is not None and self.downstream_sampling))

    def source(self, slot: int) -> Any:
        """A GPU worker talks to its executor through the service thread."""
        return self.pool.executor(slot) if self.pool.in_process else self.pool.service(slot)


class _StageSession:
    """Per-connection state: one row or replica, one downstream link, one last token."""

    def __init__(self, stage: ChainStage, writer: asyncio.StreamWriter) -> None:
        self.stage = stage
        self.writer = writer
        self.slot: Optional[int] = None
        self.row: Optional[int] = None
        self.src: Any = None
        self._downstream: Optional[ChainClient] = None
        self.last: Optional[torch.Tensor] = None  # last generated token, for 'G' frames

    async def open(self) -> None:
        if self.stage.engine is not None:
            self.row = self.stage.engine.acquire()
            if self.row is None:
                raise RuntimeError("no free row")
            return
        timeout = float(os.environ.get("BLOOMBEE_CHAIN_ADMISSION_TIMEOUT", "5"))
        slot = await asyncio.get_running_loop().run_in_executor(None, self.stage.pool.acquire, timeout)
        if slot is None:
            raise RuntimeError("no free executor replica")
        self.slot = slot
        self.src = self.stage.source(slot)

    async def close(self) -> None:
        if self.row is not None:
            self.stage.engine.release(self.row)
            self.row = None
        if self._downstream is not None:
            await self._downstream.close()
            self._downstream = None
        if self.slot is not None:
            self.stage.pool.release(self.slot)
            self.slot = None

    async def apply_sampling(self, params) -> None:
        """A 'P' frame: temperature / top-p / seed for this connection's own session."""
        temperature, top_p, seed = params
        if self.stage.next_addr is not None and not self.stage.want_head:
            # This stage has no head: the tokens are decided further down, so the
            # parameters belong to that stage's session (whose position, KV and step
            # count mirror this one).
            if self.stage.batch_link is not None and self.row is not None:
                await self.stage.batch_link.set_sampling(
                    self.row, temperature, top_p, seed
                )
            else:
                if self._downstream is None:
                    host, _, port = self.stage.next_addr.rpartition(":")
                    self._downstream = ChainClient(host or "127.0.0.1", int(port))
                await self._downstream.send_sampling(temperature, top_p, seed)
            return
        try:
            if self.stage.engine is not None:
                self.stage.engine.set_sampling(self.row, temperature, top_p, seed)
            elif self.slot is not None:
                await self._run(self.src.set_sampling, temperature, top_p, seed)
        except Exception as exc:
            # a stage without sampling keeps decoding greedily; the session must
            # survive, otherwise a client asking for a temperature would be dropped
            logger.warning("[CHAIN] sampling not applied (%s); this worker decodes greedily",
                           type(exc).__name__)

    def _reset_if_prompt(self, n: int) -> None:
        if n > 1:
            self.src.begin_session()

    async def _run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

    async def _to_downstream(self, hidden: torch.Tensor) -> Tuple[str, torch.Tensor]:
        if self._downstream is None:  # one link per session: the next stage keeps its cache
            host, _, port = self.stage.next_addr.rpartition(":")
            self._downstream = ChainClient(host or "127.0.0.1", int(port))
        return await self._downstream.exchange("H", hidden)

    async def _finish(self, kind: str, out: torch.Tensor, t0: float,
                      *, prefill: bool = False) -> Tuple[str, torch.Tensor]:
        """Finish a locally computed result, including the downstream hop."""
        stage = self.stage
        if stage.next_addr is None:
            if stage.want_head and kind != "T":
                raise RuntimeError("head stage produced hidden states with no downstream")
            if not stage.want_head and kind != "H":
                raise RuntimeError("transform stage produced tokens")
            if TRACE:
                role = "head+lm" if stage.want_head else "middle"
                _trace_frame(role, t0, local=time.perf_counter() - t0, down=0.0, payload=out)
            return kind, out
        if kind != "H":
            raise RuntimeError("stage with downstream produced tokens")
        t_local = time.perf_counter() if TRACE else 0.0
        if self.row is not None and stage.batch_link is not None:
            if prefill:
                resp_kind, resp = await stage.batch_link.prefill(self.row, out)
            else:
                resp_kind, resp = await stage.batch_link.decode(self.row, out)
        else:
            resp_kind, resp = await self._to_downstream(out)
        if stage.want_head and resp_kind == "H":
            if stage.engine is not None:
                if not stage.engine.head_only:
                    raise RuntimeError("head stage with downstream needs head_only row mode")
                tok = await stage.engine.apply_head(self.row, resp)
                resp = torch.tensor([[int(tok)]], dtype=torch.long)
            else:
                resp = await self._run(self.src.apply_head, resp)
            resp_kind = "T"
        if TRACE:
            role = "edge" if stage.want_head else "middle"
            _trace_frame(role, t0, local=t_local - t0,
                         down=time.perf_counter() - t_local, payload=out)
        return resp_kind, resp

    async def handle(self, kind: str, payload) -> Tuple[str, torch.Tensor]:
        t0 = time.perf_counter() if TRACE else 0.0
        head = self.stage.want_head
        engine = self.stage.engine

        if engine is not None:
            if kind == "H":
                if engine.token_in:
                    raise RuntimeError("token-input stage received hidden states")
                prefill = payload.shape[1] > 1
                if prefill:
                    local = await engine.prefill(self.row, payload)
                else:
                    out = await engine.step_hidden(self.row, payload)
                    local = (torch.tensor([[int(out)]], dtype=torch.long)
                             if engine.token_out else out)
                local_kind = "T" if engine.token_out else "H"
                return await self._finish(local_kind, local, t0, prefill=prefill)
            if not engine.token_in:
                raise RuntimeError("hidden-input stage received token ids")
            prefill = payload.shape[1] > 1
            if prefill:
                local = await engine.prefill(self.row, payload)
            else:
                out = await engine.step(self.row, int(payload[0, -1]))
                local = (torch.tensor([[int(out)]], dtype=torch.long)
                         if engine.token_out else out)
            local_kind = "T" if engine.token_out else "H"
            return await self._finish(local_kind, local, t0, prefill=prefill)

        if kind == "H":  # hidden states arrive: run this span's layers
            self._reset_if_prompt(payload.shape[1])
            out = await self._run(self.src.step_hidden, payload)
            if head:  # linear layout: this span ends the model
                tokens = await self._run(self.src.apply_head, out)
                _trace_frame("tail", t0, local=time.perf_counter() - t0, down=0.0, payload=payload)
                return "T", tokens
            if self.stage.next_addr is None:  # edge layout: transform stage, answer with hidden states
                _trace_frame("middle", t0, local=time.perf_counter() - t0, down=0.0, payload=payload)
                return "H", out
            resp = await self._to_downstream(out)
            _trace_frame(
                "middle", t0, local=time.perf_counter() - t0, down=time.perf_counter() - t0, payload=payload
            )
            return resp

        # 'T': token ids arrive
        self._reset_if_prompt(payload.shape[1])
        if self.stage.next_addr is None:  # single stage: embed, layers and head in one span
            out = await self._run(self.src.step_tokens, payload, True)
            _trace_frame("head+lm", t0, local=time.perf_counter() - t0, down=0.0, payload=payload)
            return "T", out

        hidden = await self._run(self.src.step_tokens, payload, False)  # embed + layers only
        t_local = time.perf_counter()
        resp_kind, resp = await self._to_downstream(hidden)
        if not head:  # linear layout: the tail stage already decided the token
            _trace_frame("head", t0, local=t_local - t0, down=time.perf_counter() - t_local, payload=payload)
            return resp_kind, resp
        # edge layout: the middle stage answered with hidden states, head runs here
        tokens = await self._run(self.src.apply_head, resp)
        _trace_frame("edge", t0, local=t_local - t0, down=time.perf_counter() - t_local, payload=payload)
        return "T", tokens


async def _serve_batch_link(reader: asyncio.StreamReader,
                            writer: asyncio.StreamWriter,
                            stage: ChainStage) -> None:
    """Serve the batched inter-stage protocol on one persistent connection.

    The upstream stage owns the row ids: it acquired them for its client
    sessions and sends the same ids with every batch. A terminal stage has no
    client sessions of its own on this link, so there is no per-connection
    admission to do here.
    """
    engine = stage.engine
    if engine is None or engine.token_in or stage.next_addr is not None:
        raise RuntimeError("this stage cannot serve a batched inter-stage link")
    decode_seq = 0
    while True:
        timing = {} if CHAIN_TIMING else None
        kind, payload = await _read_frame(reader, timing=timing)
        if kind == "C":
            row, temperature, top_p, seed = payload
            engine.set_sampling(row, temperature, top_p, seed)
            continue
        if kind != "B":
            raise RuntimeError(f"unexpected frame {kind!r} on the batched link")
        flags, row_ids, hidden = payload
        _t0 = time.perf_counter() if TRACE else 0.0
        if flags & _BATCH_PREFILL:
            if len(row_ids) != 1:
                raise RuntimeError("a prefill batch carries exactly one row")
            out = await engine.prefill(row_ids[0], hidden)
        else:
            if hidden.shape[1] != 1:
                raise RuntimeError("a decode batch must carry one token per row")
            if timing is not None:
                decode_seq += 1
                logger.info(
                    "[CHAIN_TIMING] event=rx seq=%d rows=%d raw_recv_us=%d parse_ms=%.3f",
                    decode_seq, len(row_ids), timing.get("raw_recv_us", 0),
                    timing.get("parse_ms", 0.0),
                )
            out = await engine.step_hidden_batch(row_ids, hidden)
        _t1 = time.perf_counter() if TRACE else 0.0
        if out.dtype == torch.long:
            await _write_frame(writer, "T", out.reshape(1, -1))
        else:
            await _write_frame(writer, "H", out)
        if TRACE:
            logger.info(
                "[CHAIN_LINK] rows=%d cols=%d compute=%.2f ms write=%.2f ms",
                len(row_ids), hidden.shape[1],
                (_t1 - _t0) * 1000.0, (time.perf_counter() - _t1) * 1000.0,
            )


async def serve_chain(port: int, stage: ChainStage, host: str = "0.0.0.0") -> asyncio.AbstractServer:
    async def handle(reader, writer):
        # One connection == one session: its own row or replica, downstream link
        # and last token, so several clients can drive the same stage concurrently.
        session = _StageSession(stage, writer)
        try:
            hello = _encode_hello(stage.sampling_enabled(),
                                  stage.engine.rows if stage.engine is not None else len(stage.pool),
                                  stage.max_len,
                                  batch_link=(stage.engine is not None
                                              and not stage.engine.token_in
                                              and stage.next_addr is None))
            writer.write(hello)
            await writer.drain()
            while True:
                kind, payload = await _read_frame(reader)
                if kind == "K":
                    expected = stage.engine.rows if stage.engine is not None else -1
                    if stage.engine is None or stage.engine.token_in or stage.next_addr is not None:
                        raise RuntimeError("this stage does not accept a batched link")
                    if int(payload) != expected:
                        raise RuntimeError(
                            f"batch link width {payload} does not match this stage's {expected}"
                        )
                    logger.info("[CHAIN] batched inter-stage link: %d rows", expected)
                    await _serve_batch_link(reader, writer, stage)
                    return
                if kind == "P":  # parameters only, no answer
                    if session.slot is None and session.row is None:
                        await session.open()
                    await session.apply_sampling(payload)
                    continue
                if kind == "G":  # generate k tokens without asking the client
                    if session.last is None:
                        raise RuntimeError("'G' frame without a previous token")
                    if session.slot is None and session.row is None:
                        await session.open()
                    remaining, cur = int(payload), session.last
                    while remaining > 0:
                        out_kind, out = await session.handle("T", cur)
                        if out_kind != "T":
                            raise RuntimeError("generation must end in token ids")
                        take = min(remaining, out.shape[1])
                        await _write_frame(writer, "T", out[:, :take], drain=False)
                        remaining -= take
                        cur = out[:, take - 1:take]
                        session.last = cur
                    continue
                # The greeting is sent before a row/replica is claimed: a health
                # probe or a client that disconnects without a prompt must not
                # occupy capacity in the stage's row engine.
                if session.slot is None and session.row is None:
                    await session.open()
                out_kind, out = await session.handle(kind, payload)
                if out_kind == "T":
                    session.last = out[:, -1:]
                await _write_frame(writer, out_kind, out)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except Exception:  # one bad frame must not kill the listener
            logger.exception("[CHAIN] frame failed")
        finally:
            await session.close()
            writer.close()

    return await asyncio.start_server(
        handle, host, port, limit=1 << 22, reuse_address=True
    )


async def _probe_downstream(stage: "ChainStage", attempts: int = 60, delay: float = 1.0) -> None:
    """Ask the next stage what it can do, so this stage can answer clients honestly.

    The greeting is written before a row is taken, so a probe costs the next stage
    nothing but a connection: it reads the header and disconnects.
    """
    host, _, port = stage.next_addr.rpartition(":")
    for _ in range(attempts):
        probe = ChainClient(host or "127.0.0.1", int(port))
        try:
            await probe.connect(timeout=2.0)
            stage.downstream_sampling = bool(probe.info[0])
            stage.downstream_rows = int(probe.info[1]) if len(probe.info) > 1 else 0
            stage.downstream_batch = bool(probe.info[3]) if len(probe.info) > 3 else False
            await probe.close()
            logger.info(
                "[CHAIN] downstream %s: sampling=%s batched_link=%s rows=%d",
                stage.next_addr, stage.downstream_sampling,
                stage.downstream_batch, stage.downstream_rows,
            )
            return
        except Exception:
            await asyncio.sleep(delay)
    logger.warning("[CHAIN] downstream %s did not answer; assuming greedy", stage.next_addr)


def start_chain_thread(
    port: int,
    pool: Any,
    want_embed: bool,
    want_head: bool,
    next_addr: Optional[str] = None,
    host: str = "0.0.0.0",
    engine: Optional[RowEngine] = None,
) -> threading.Thread:
    """Serve the chain from a daemon thread with its own event loop."""
    stage = ChainStage(pool, want_embed, want_head, next_addr, engine)

    def _main() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        if stage.next_addr is not None:
            loop.run_until_complete(_probe_downstream(stage))
            if stage.engine is not None and stage.downstream_batch:
                if stage.downstream_rows == stage.engine.rows:
                    next_host, _sep, next_port = stage.next_addr.rpartition(":")
                    stage.batch_link = ChainBatchLink(
                        next_host or "127.0.0.1", int(next_port), stage.engine
                    )
                    logger.info(
                        "[CHAIN] batched inter-stage link to %s (%d rows)",
                        stage.next_addr, stage.engine.rows,
                    )
                else:
                    logger.warning(
                        "[CHAIN] downstream width %d != local %d; using per-session links",
                        stage.downstream_rows, stage.engine.rows,
                    )
        server = loop.run_until_complete(serve_chain(port, stage, host))
        logger.info(
            "[CHAIN] listening on %s:%d embed=%s head=%s next=%s replicas=%d",
            host, port, want_embed, want_head, next_addr, len(pool),
        )
        try:
            loop.run_until_complete(server.serve_forever())
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass

    thread = threading.Thread(target=_main, name="decode-chain", daemon=True)
    thread.start()
    return thread


def chain_from_env(pool: Any, want_embed: bool, want_head: bool,
                   engine: Optional[RowEngine] = None) -> Optional[threading.Thread]:
    """Start the chain listener if BLOOMBEE_CHAIN_LISTEN is set (e.g. '0.0.0.0:32801')."""
    listen = os.environ.get("BLOOMBEE_CHAIN_LISTEN", "").strip()
    if not listen:
        return None
    host, _, port = listen.rpartition(":")
    next_addr = os.environ.get("BLOOMBEE_CHAIN_NEXT", "").strip() or None
    return start_chain_thread(int(port), pool, want_embed, want_head, next_addr, host or "0.0.0.0", engine)


# --------------------------------------------------------------------- client
class ChainSession:
    """Client side: send a prompt, then read tokens without touching the model."""

    def __init__(self, host: str, port: int) -> None:
        self._host, self._port = host, port
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self.sampling = False
        self.rows = 0
        self.max_len = 0
        self.batch_link = False

    async def set_sampling(self, temperature: float, top_p: float, seed: int = 0) -> None:
        """Ask this stage for temperature / top-p / seed on the session's own row."""
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_sampling(temperature, top_p, seed))
        await self._writer.drain()

    async def connect(self, timeout: float = 10.0) -> None:
        self._reader, self._writer = await asyncio.wait_for(
            asyncio.open_connection(self._host, self._port, limit=1 << 22), timeout
        )
        try:
            self._writer.get_extra_info("socket").setsockopt(6, 1, 1)
        except Exception:
            pass
        kind, *info = await _read_frame(self._reader)  # greeting: flags, rows, max_len
        if kind != "S":
            raise RuntimeError(f"unexpected greeting {kind!r}")
        self.sampling, self.rows, self.max_len, *_ = info
        self.batch_link = bool(info[3]) if len(info) > 3 else False

    async def send(self, ids: torch.Tensor) -> torch.Tensor:
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_tokens(ids))
        await self._writer.drain()
        kind, out = await _read_frame(self._reader)
        if kind != "T":
            raise RuntimeError(f"chain head answered with {kind}")
        return out

    async def generate(self, k: int):
        """Ask the pipeline for k tokens; yields token ids as they arrive."""
        if self._writer is None:
            await self.connect()
        self._writer.write(_encode_count(k))
        await self._writer.drain()
        got = 0
        while got < k:
            kind, out = await _read_frame(self._reader)
            if kind != "T":
                raise RuntimeError(f"chain head answered with {kind}")
            for token_id in out.reshape(-1).tolist():
                got += 1
                yield token_id

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
