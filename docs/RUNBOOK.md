# Running BloomBee at maximum speed

One GPU worker serves a whole model and decodes on its own; the client only sends a
prompt and reads tokens back. On a single RTX 3070/4060 Ti (8 GB) this gives **195 tok/s
for one stream, 156 with four rows in the graph, and ~440 tok/s aggregate for four
clients**, versus 8-9 tok/s for the standard BloomBee path. This file is the recipe, the
numbers to expect, and what to check when you get less.

Everything below was measured on one GPU node (RTX 3070 8 GB, Qwen3-0.6B and
Qwen3-1.7B, fp16). Sections 1-6 are the runbook, 7-9 the optional sampler, the failure
modes and the memory budget, 10 is what is deliberately *not* faster.

## 1. What "maximum speed" means here

| Mode | One stream | Aggregate | What it does |
|---|---|---|---|
| standard path (no flags) | 8.4-9.0 tok/s | - | client drives every token over libp2p, FlexGen offload, eager layers |
| fast path, client in the loop | ~200 tok/s (4.9 ms/token, in-process) | - | one CUDA graph replays the whole span; the client still drives and each session needs its own replica |
| **decode chain, width 1** | **195** | 195 | one session per replica, no batching: the client is out of the loop but sessions serialize |
| **decode chain, width 4** | **117-146** | **435-450** | one replay serves four sessions at once |
| **decode chain, width 8** | **84-125** | **612-638** | same, eight sessions |

The last three rows are what this runbook sets up (width 4 is the default recipe). Three
things make it fast:

- **packed weights, one graph.** The span's Q/K/V and gate/up projections are fused into
  single matrices, and the whole layer stack is captured once as a CUDA graph; a decode
  step is one `graph.replay()` instead of ~200 eager kernel launches.
- **the client leaves the token loop.** In the chain, the worker that holds the embedding
  feeds the token it just produced back into itself, so a token costs no network round
  trip; the client's TCP connection is idle between tokens.
- **rows.** The graph is captured for `R` KV rows, one per connection. A replay carries
  one token for each connected session, so the weights are read once for all of them.

`R` (`BLOOMBEE_CHAIN_BATCH`) is a deployment constant, not a queue depth: it is the
number of sessions that can be served in one replay. The replay is always padded to the
full width, so one client on a width-4 worker pays a little more per token than it would
on a width-1 worker - that is the price of the aggregate. Connections beyond the width are
dropped, not queued (section 8).

## 2. What you need

- the image `ghcr.io/tobusoo/bloombee:0.1.0-cu128`, started with `--gpus all`,
  `--network host` and `--ipc=host`. The commands below use `bloombee:0.1.0-cu128`, which
  is the same image either pulled from ghcr or built locally with
  `deploy/docker/build.sh cu128`;
- the model in a Hugging Face cache mounted at `/opt/hf` (weights are a runtime mount,
  never baked into the image);
- **the fast path is not on `main` yet**: it lives on the branches in section 11. Until
  they are merged, mount the source tree over the installed package, otherwise the image
  runs `main`'s code and all the variables below are silently ignored:

      -v /path/to/checkout/src/bloombee:/usr/local/lib/python3.11/site-packages/bloombee:ro

  The checkout must be at `feat/fast-only` (which contains the whole stack); after the
  merge the mount is unnecessary.
- one bootstrap process anywhere on the network (the worker needs it to announce itself;
  the chain client does not use it, it connects to the worker's TCP port directly).

## 3. Worker

Bootstrap, once per network:

```bash
docker run -d --name bootstrap --network host -v /srv/hf:/opt/hf bloombee:0.1.0-cu128 \
  python -m bloombee.cli.run_dht \
    --host_maddrs /ip4/0.0.0.0/tcp/31340 \
    --announce_maddrs /ip4/$ANNOUNCE_IP/tcp/31340 \
    --identity_path /opt/hf/bootstrap.id --no_relay --refresh_period 10
# it prints /ip4/<ip>/tcp/31340/p2p/<id> - that is $BOOTSTRAP
```

The worker (one card, whole model, four rows):

```bash
docker run -d --name bb --gpus all --network host --ipc=host \
  -e BLOOMBEE_SKIP_VERSION_CHECK=1 \
  -e BLOOMBEE_MONOLITHIC=1 \
  -e BLOOMBEE_FAST_ONLY=1 \
  -e BLOOMBEE_CHAIN_LISTEN=0.0.0.0:32801 \
  -e BLOOMBEE_CHAIN_BATCH=4 \
  -e BLOOMBEE_MONO_SESSIONS=4 \
  -e BLOOMBEE_SAMPLING=0 \
  -v /srv/hf:/opt/hf \
  -v /path/to/checkout/src/bloombee:/usr/local/lib/python3.11/site-packages/bloombee:ro \
  bloombee:0.1.0-cu128 \
  python -m bloombee.cli.run_server Qwen/Qwen3-0.6B \
    --initial_peers "$BOOTSTRAP" --dht_prefix bb \
    --block_indices 0:28 \
    --identity_path /opt/hf/node-0.id \
    --host_maddrs /ip4/0.0.0.0/tcp/31341 \
    --announce_maddrs /ip4/$ANNOUNCE_IP/tcp/31341 \
    --cache_dir /opt/hf/bloombee --torch_dtype float16 \
    --batch_size 1 --num_handlers 2 --inference_max_length 512
```

Environment:

| Variable | Value | Why |
|---|---|---|
| `BLOOMBEE_MONOLITHIC` | `1` | builds the packed span executor and captures the graphs. Without it there is no fast path at all |
| `BLOOMBEE_FAST_ONLY` | `1` (default) | the worker keeps only the packed copy of the weights (+560 MiB free on 0.6B, +1792 MiB on 1.7B) and **refuses** requests the fast path cannot serve instead of silently running them 15x slower |
| `BLOOMBEE_CHAIN_LISTEN` | `0.0.0.0:32801` | starts the chain listener; without it the client-side loop stays in the client |
| `BLOOMBEE_CHAIN_BATCH` | number of expected concurrent sessions | the replay width / number of KV rows. `1` disables the row engine (one session at a time per replica); more than you will ever connect is wasted KV |
| `BLOOMBEE_MONO_SESSIONS` | same number, or omit | how many executor replicas exist: one per RPC session, and one per chain connection when the width is 1. Default `2 * --num_handlers`; there is no fixed upper clamp, so raising it is limited only by the KV budget/VRAM. Each replica carries its own full KV cache |
| `BLOOMBEE_SAMPLING` | `0` | `0` = greedy (argmax). `1` samples temperature/top-p inside the captured graph, ~2-3% slower |
| `BLOOMBEE_CHAIN_BATCH_WINDOW_MS` | `1.0` (default) | how long a replay waits for the other connected sessions to submit their token. Only paid when several sessions are connected |
| `BLOOMBEE_CHAIN_BATCH_LINK_WINDOW_MS` | `5.0` (default) | gather window on the batched inter-stage link. It only covers local coroutine scheduling: the batch itself travels as one frame |
| `BLOOMBEE_CHAIN_HIDDEN_DTYPE` | `float16` (default) | dtype of inter-stage hidden frames. The executor computes in fp16; widening to `float32` doubles the link traffic |
| `BLOOMBEE_CHAIN_COMPRESS` | `1` (default) | lossless zstd compression of the high byte lane of large batch frames; `0` disables it |
| `BLOOMBEE_CHAIN_COMPRESS_LEVEL` | `1` (default) | zstd level for the batch link |
| `BLOOMBEE_CHAIN_COMPRESS_MIN_BYTES` | `32768` (default) | smaller frames are sent uncompressed |
| `BLOOMBEE_CHAIN_ADMISSION_TIMEOUT` | `5` (default) | seconds a connection waits for a free replica when the row engine is off |
| `BLOOMBEE_CHAIN_TRACE` | `0` | `1` logs one line per replay: which rows were batched, and how long the pump spent in the call |
| `BLOOMBEE_CHAIN_TIMING` | `0` | `1` enables per-batch stage timings (`[CHAIN_TIMING]`): GPU compute, GPU→CPU, CPU→NIC, NIC→NIC, NIC→CPU, CPU→GPU. Measurement only; it adds synchronization and should be off for throughput runs |

Flags that matter:

| Flag | Value | Why |
|---|---|---|
| `--block_indices` | `0:28` | the whole model on one card. Qwen3-0.6B and 1.7B are both 28 layers; adjust for other models |
| `--torch_dtype` | `float16` | halves the bytes read per step; the captured graph is fp16 |
| `--batch_size` | `1` | the fast path is batch-1: parallelism comes from rows, not from a bigger batch (section 10) |
| `--num_handlers` | `2` | RPC handlers for the standard path only; the chain runs in the main process. Keep it small, the default is 8 |
| `--inference_max_length` | `512` | KV length per row; KV memory grows linearly with it. The row graph attends over the **configured** width, so size it to the longest prompt plus generation (96 for a 32+64 session). Oversizing it to 512 can slow the two-node row engine by more than 2x |
| `--dht_prefix` | any short string | must match between workers of one pipeline; the chain client ignores it |
| `--device`, offload flags | leave alone | weight offloading (`--w_gpu_percent < 100`) and tensor parallel disable the fast path on purpose |

A healthy start looks like this (all four lines are what you grep for):

```
[MONOLITHIC] 4 span executor replica(s) for 2 handler(s)
[MONOLITHIC] fast-only: unpacked weight copy dropped, freed 560 MiB (308 tensors); allocated 1382 MiB, reserved 2006 MiB
[MONOLITHIC] row mode: 4 rows, one replay per step
[CHAIN] listening on 0.0.0.0:32801 embed=True head=True next=None replicas=4
```

`embed=True head=True` is the standalone case. A multi-node stage can also run a
row engine now, but only when `BLOOMBEE_CHAIN_BATCH` is set explicitly above 1 on
**every** stage of the pipeline. The first stage then logs `token_in=True`, downstream
stages `token_in=False`; an edge stage that owns the head logs `head_only=True` and
applies the head after the downstream answer. Without the explicit variable the
multi-node pipeline keeps the replica path. When both stages support the batched
inter-stage protocol the first stage sends one frame per step instead of one TCP
stream per session; the log then shows `batched inter-stage link` and the downstream
shows `batched inter-stage link: N rows`. This is the path that makes wide row engines
work over a slow link (section 12).

## 4. Client

The client needs no weights, only the tokenizer - it fits on a laptop and runs on the CPU.

### 4.1 Chat

```bash
docker run --rm -it --network host -e HF_HOME=/opt/hf \
  -v /srv/hf:/opt/hf \
  -v /path/to/checkout/src/bloombee:/usr/local/lib/python3.11/site-packages/bloombee:ro \
  bloombee:0.1.0-cu128 python -m bloombee.cli.run_chat \
    --host $WORKER_IP --port 32801 --model Qwen/Qwen3-0.6B --temperature 0
```

The client needs the same source mount as the worker: `run_chat` and `ChainSession` are on
the branches too, not on `main`. Once the stack is merged, drop both mounts.

`--temperature 0` is greedy and needs nothing from the worker; a non-zero temperature
requires `BLOOMBEE_SAMPLING=1` on the worker, on a greedy worker the client says so and
keeps decoding greedily. `/reset` forgets the conversation, `/exit` quits, `--thinking`
lets a reasoning model emit its ` thinking` block (slower, more tokens). Keep `--max-context`
at or below the worker's `--inference_max_length` (the single-node example uses 512;
a tight two-node deployment uses 96), or the older turns will be trimmed by the client
before they reach the worker.

### 4.2 N concurrent sessions - the throughput measurement

One process, `--clients` sessions, each with its own prompt:

```python
"""N concurrent chain sessions: per-client and total throughput, TTFT."""
import argparse, asyncio, time
from transformers import AutoTokenizer
from bloombee.server.decode_chain import ChainSession

PROMPTS = [
    "The quick brown fox",
    "Numbers are useful because they let us count things",
    "In the beginning",
    "Today the weather is",
    "Explain in one sentence why the sky is blue and sunsets are red",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
]

async def one(host, port, ids, steps):
    s = ChainSession(host, port)
    await s.connect()
    t0 = time.perf_counter()
    out = await s.send(ids)                      # prefill: TTFT
    ttft = (time.perf_counter() - t0) * 1000
    toks = [int(out.reshape(-1)[-1])]
    t1 = time.perf_counter()
    async for tid in s.generate(steps - 1):      # decode: one token per replay
        toks.append(int(tid))
    ms = (time.perf_counter() - t1) * 1000 / max(1, len(toks) - 1)
    await s.close()
    return ttft, ms, toks

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--clients", type=int, default=4)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="tokenizer only")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    ids = [tok(PROMPTS[i % len(PROMPTS)], return_tensors="pt").input_ids for i in range(a.clients)]
    wall0 = time.perf_counter()
    res = await asyncio.gather(*(one(a.host, a.port, ids[i], a.steps) for i in range(a.clients)))
    wall = time.perf_counter() - wall0
    for i, (ttft, ms, _) in enumerate(res):
        print(f"client {i}: ttft {ttft:.0f} ms, {ms:.2f} ms/token, {1000/ms:.1f} tok/s")
    total = sum(len(r[2]) for r in res) / wall
    print(f"{a.clients} clients: {total:.1f} tok/s total, wall {wall:.2f} s")

asyncio.run(main())
```

Run it inside the image with the model cache mounted, `--clients` equal to the worker's
`BLOOMBEE_CHAIN_BATCH`:

```bash
docker run --rm --network host -e HF_HOME=/opt/hf -v /srv/hf:/opt/hf \
  -v /path/to/checkout/src/bloombee:/usr/local/lib/python3.11/site-packages/bloombee:ro \
  -v $PWD/chain_client.py:/bbrun/chain_client.py:ro \
  --entrypoint python bloombee:0.1.0-cu128 /bbrun/chain_client.py \
    --port 32801 --clients 4 --steps 64
```

`--clients 1` first: it is the single-stream number, and it tells you the worker itself
is healthy. Then raise it to the width.

## 5. Numbers to expect

Qwen3-0.6B, one worker, `--inference_max_length 512`, 64 tokens per client (RTX 3070 8 GB;
a 4060 Ti 8 GB is in the same class):

| Clients (= width) | Per client | Aggregate, steady state | Aggregate, end to end |
|---|---|---|---|
| 1 | 156-159 tok/s | 156-159 tok/s | 144 |
| 2 | 138-149 | ~290 | 254 |
| 4 | 117-146 | ~520 | 435-450 |
| 8 (width 8) | 84-125 | ~790 | 612-638 |

Two definitions, because they differ by up to 25% on short runs:

- **steady state** = the sum of the per-client rates, i.e. what a long generation
  sustains once all rows are in every replay;
- **end to end** = all tokens divided by wall time from connecting to the last token,
  which includes the connections and the prefills. A 64-token run reports this, and so do
  the numbers in the findings report; four simultaneous prompts spend 39-154 ms in
  serialized prefill, which is a big slice of a 0.6 s run. The longer the generation, the
  closer the two numbers get.

Per-client rate falls as clients are added because the replay carries more rows per step,
not because the card throttles: the weights are read once for all rows.

The width is also what a single stream pays for the aggregate. The same single client on a
`BLOOMBEE_CHAIN_BATCH=1` worker (no row engine, one session per replica) runs at **195
tok/s** (5.13 ms/token) instead of 156. With no rows the sessions simply take turns on the
card: two clients on that worker got 106-147 each and 157-195 in total over two runs -
barely above one stream. Width 4 costs ~20% of the single-stream rate and returns 2.3x
the aggregate, which is the whole point.

Qwen3-1.7B, same shape (width 4): **79-82 / 147 / 210 / 254-255 tok/s** for 1-4 clients -
the per-stream ceiling is ~2x lower because the card reads 2.8x more weights per step.

For reference: the same 0.6B model through the standard BloomBee path is 8.4-9.0 tok/s,
the fast path with the client in the loop was measured at 4.9 ms/token (~200 tok/s) for
one stream but cannot batch sessions, and vLLM on the same card reaches 236 tok/s for one
stream - see section 10 for why our single-stream gap is small while the aggregate is the
number that scales.

## 6. How to measure, and what to read in the log

Before you measure: start the worker fresh (`docker rm -f bb` first - a leftover
container holds the port and the GPU), wait for `[CHAIN] listening`, and throw away the
first run: CUDA graph capture, tokenizer download and page cache all land in it.

- `--clients 1` gives the single-stream rate. If this is below ~150 tok/s at width 4
  (~190 at width 1) on a 0.6B worker, the problem is the worker (section 8), not the
  client.
- `--clients N` with `N` = width gives the aggregate. Compare with the table in section
  5; a large drop means the sessions are not actually coalescing.
- `BLOOMBEE_CHAIN_TRACE=1` on the worker logs one line per replay:

      [CHAIN_BATCH] rows=[0, 1, 2, 3] active=4 took=0.58 ms

  `rows` is which KV rows were in that replay: in a healthy four-client run essentially
  every line says `active=4` (measured: 62 of 64 lines). Lines with `active=1` while four
  clients are connected mean the window is too small
  (`BLOOMBEE_CHAIN_BATCH_WINDOW_MS`), or the clients are not sending steadily. The
  line-to-line spacing is the replay cadence - **6.0 ms median at width 4** - while each
  client sees 6.6-8.2 ms per token because the tokens are handed out one session at a
  time after the replay. `took` is not the replay: it is the time the pump spends in the
  call (0.4-0.6 ms), and the GPU work is asynchronous. With `BLOOMBEE_CHAIN_BATCH=1`
  there is no row engine and therefore nothing to trace.
- TTFT: 38-52 ms for a short prompt on 0.6B, ~65 ms on 1.7B, and it **grows when several
  long prompts arrive at once** - prefill is serialized on the executor, so four
  simultaneous prompts show 39 / 77 / 116 / 154 ms. Decode is what overlaps; prefill does
  not.
- Determinism: with the same prompt the same tokens come back whether the session ran
  alone or batched with three others. The width is fixed at start-up exactly for this
  reason - a different GEMM tiling can flip a token at an fp16 near-tie.

## 7. Turning sampling on (optional)

Greedy is the default and the fastest. If you need temperature/top-p, restart the worker
with `BLOOMBEE_SAMPLING=1` (and optionally `BLOOMBEE_SAMPLING_TEMPERATURE`,
`BLOOMBEE_SAMPLING_TOP_P`) and pass the values from the client
(`run_chat --temperature 0.8 --top-p 0.9 --seed 7`, or `session.set_sampling(T, top_p, seed)`
before the first frame). The sampler runs inside the captured graph: same tokens for the
same prompt and seed, ~2-3% slower, one random stream per row, so a batched run and a solo
run of one row do not produce the same sample (they do produce the same tokens in greedy
mode).

## 8. When it is slower than expected

| Symptom | Cause | Fix |
|---|---|---|
| The log has no `[MONOLITHIC]` line at all, and `[CHAIN] listening` never appears | the container runs `main`'s code: the env vars are unknown there | mount the branch's `src/bloombee` over the package (section 2), then `docker rm -f bb` and start again |
| `[MONOLITHIC] disabled: ...` | weight offloading (`--w_gpu_percent < 100`), tensor parallel across devices, or `--adapters` | run with 100% of the weights on one GPU and without adapters: the fast path needs the whole span on one device |
| Client gets `UNSUPPORTED_REQUEST: ...` and stops | the request is something the fast path cannot serve: client batch > 1, speculative decoding, pruning, tree attention, a layer range the worker does not own, or no free replica. With `BLOOMBEE_FAST_ONLY=1` (default) it is refused instead of silently running 15x slower | fix the request (batch 1, no spec-dec), raise `BLOOMBEE_CHAIN_BATCH`/`BLOOMBEE_MONO_SESSIONS`, or set `BLOOMBEE_FAST_ONLY=0` if you accept the slow path. **Do not retry**: the client does not, and neither should you |
| `Connection reset by peer` right after connecting, worker log `no free row` | more connections than rows: `--clients` > `BLOOMBEE_CHAIN_BATCH` | start as many clients as the width, or restart the worker with a larger `BLOOMBEE_CHAIN_BATCH`. Rows are not a queue, connections are dropped |
| `no free executor replica` (after `BLOOMBEE_CHAIN_ADMISSION_TIMEOUT`) | width is 1, so each connection takes one executor replica and they ran out | `BLOOMBEE_CHAIN_BATCH` > 1 enables the row engine; otherwise raise `BLOOMBEE_MONO_SESSIONS` |
| CPU is busy at ~100% while only 4 sessions run | off the fast path: the client is driving tokens over RPC (check that the client connects to the chain port, not to the DHT) | use `run_chat` / `ChainSession`, not `benchmark_inference.py` |
| Throughput far below the single-node table on two nodes | the two-node row engine is not enabled, `--inference_max_length` is much larger than the session, or the head is on the edge | set the same `BLOOMBEE_CHAIN_BATCH` on both stages, use a tight `--inference_max_length` (96 for a 32+64 session), and prefer linear layout (no `BLOOMBEE_HEAD_ON_EDGE`); see section 12 |
| No `row mode:` / `batched row engine` line at start-up | `BLOOMBEE_CHAIN_BATCH=1`, or a multi-node stage was started without setting `BLOOMBEE_CHAIN_BATCH` explicitly | standalone spans batch by default; multi-node stages need the same explicit width on every stage; with width 1 the chain still works, it just does not batch |
| Everything looks right but 4 clients give ~120 tok/s total | clients are sequential, not concurrent (a script that awaits each session) | run the sessions as one `asyncio.gather`, one connection each |

## 9. Memory, and how far one node goes

| Model | Weights on the card (packed, fast-only) | KV per row at 512 | Total with 4 rows |
|---|---|---|---|
| Qwen3-0.6B | ~1160 MiB | 56 MiB | 1382 MiB allocated |
| Qwen3-1.7B | ~3080 MiB | 56 MiB | 3527 MiB allocated |

KV per row is `2 * layers * kv_heads * head_dim * max_len * 2 bytes` (56 MiB for both
Qwen3 models at 512), so rows and `--inference_max_length` are the two knobs that move
memory: 8 rows at 512 is 448 MiB, 4 rows at 2048 is 896 MiB, and the second halves the
number of clients you can serve per card.

On 8 GB that leaves room for a model up to **~3.0B parameters** in fp16 with 4 rows. A
larger model does not fit a single card: run it as a two-node chain (section 11) and
accept ~89 tok/s, or use two cards per node. `--w_gpu_percent < 100` (offload) is not an
answer: PCIe is 10.5 GB/s against ~230 GB/s of VRAM, so even 10-20% of the weights in RAM
halves the node and disables the fast path.

## 10. What is deliberately not faster

- **`--batch_size` > 1 on the worker.** The fast path is batch-1 by construction: the
  graph buffers are one token per row, and parallel load is rows, not batch. A client
  sending batch > 1 gets `UNSUPPORTED_REQUEST`. Use `--clients` instead.
- **More `--num_handlers`.** Handlers serve the RPC path; the chain runs in the main
  process. Raising them only creates replicas (and KV memory).
- **Sampling.** ~2-3% slower, and it is the only way to get anything but argmax.
- **The RPC path for throughput.** A single stream is slightly faster when the client
  drives it (~200 tok/s against ~156 through the chain at width 4, because the chain's
  replay is padded to the configured width), but that path cannot batch: every session
  needs its own replica and the card runs one step at a time, so the aggregate does not
  grow the way rows grow it. The chain's win is the aggregate: 435-450 at width 4 against
  195 at width 1.
- **A bigger batch of rows than you serve.** Idle rows cost KV, not speed: decode is
  memory-bound on the weights, so an extra row costs far less than proportionally.
- **Two nodes for single-stream speed.** Splitting the model still costs a LAN round
  trip per token; the two-node chain measured 89 tok/s for one stream (10.8 ms per step)
  against 195 on one node. At high concurrency the batched row engine amortizes that
  hop; see section 12. Split when the model does not fit, or when you need the extra
  aggregate capacity.
- **vLLM-style continuous batching.** The aggregate is limited by the replay: the graph
  sustains ~1236 tok/s at 8 rows in-process, of which ~630 is delivered through the
  chain protocol; the remaining gap is framing and the per-token `asyncio` hop, not the
  GPU.

## 11. Where the code is, and the two-node variant

The fast path is a stack of branches, one commit each, all based on `main`:

| Branch | Adds |
|---|---|
| `feat/monolithic-executor-graph` | the packed span executor, graph capture, token/CPU paths |
| `feat/sync-decode-chain` | the decode chain: frames, row engine, edge layout |
| `feat/chat-cli` | `run_chat`, the interactive client |
| `feat/sampling` | temperature/top-p inside the captured graph |
| `feat/fast-only` | fast-only mode: the unpacked weight copy leaves the card, unsupported requests are refused |
| `feat/distributed-row-chain` | multi-node row engine with the batched inter-stage link, fp16 hidden frames and lossless transport; the branch used for the 2026-12-17 measurements |

Measurements, guard rules and the negative results are in
[`heterogeneous-findings.md`](heterogeneous-findings.md) (branch `docs/enterprise-findings`).

Two-node chain, when the model does not fit one card: the first node takes `0:14` and
owns the chain listener, the second takes `14:28` and owns `lm_head`; add
`-e BLOOMBEE_CHAIN_NEXT=<second-node-ip>:32802` on the first and
`-e BLOOMBEE_CHAIN_LISTEN=0.0.0.0:32802` on the second, and give both the same
`--dht_prefix`. Without an explicit `BLOOMBEE_CHAIN_BATCH` the width is 1 and
`BLOOMBEE_CHAIN_ADMISSION_TIMEOUT` / `BLOOMBEE_MONO_SESSIONS` decide how many clients
are admitted. Measured: 89.4 tok/s for one stream with a 0.6B model split 14/14. With
a CPU second stage, add `-e BLOOMBEE_HEAD_ON_EDGE=1` to the GPU node so the CPU never
has to stream the head matrix.

To enable the distributed row path, set the same `BLOOMBEE_CHAIN_BATCH` above 1 on
both stages (it stays explicit because both stages must agree on the width). The first
stage batches token input, the downstream stage batches hidden input, and an edge node
with `lm_head` batches the head after the downstream answer. The row engine chooses its
mode from the stage role (`row_engine_modes` in `decode_chain.py`); the server logs
`token_in/token_out/head_only`. The per-stage widths must match: rows are capacity, not
a queue. For a linear layout (head on the tail) use `BLOOMBEE_HEAD_ON_EDGE=0`; the tail
then owns `lm_head` and logs `token_in=False token_out=True`.

## 12. Two-node row engine: the batched link

The 2026-12-17 run found that the old two-node row engine was transport-bound even
though the GPUs were not. Every session had its own TCP connection and every hidden
state was widened to `float32`, so a width-64 replay serialized 64 separate frames and
waited in a 1 ms window before it could batch. The fix is in
`src/bloombee/server/decode_chain.py`:

- **One batched link per stage.** `K` is the handshake, `B` carries a whole batch of
  hidden rows (or one prompt), `C` carries per-row sampling. The reply is one `T`
  frame with the tokens for the whole batch, or one `H` frame with its hidden states.
  The old per-session links remain the fallback when the downstream does not
  advertise the batched link.
- **fp16 on the wire.** The executor already produces fp16; the old `H` frame widened
  those values to fp32. The default frame kind is now `h` (fp16), with
  `BLOOMBEE_CHAIN_HIDDEN_DTYPE=float32` as a debugging escape hatch.
- **Lossless compression.** Large batch frames compress the high byte lane with zstd
  and leave the mantissa lane raw. On real Qwen3-0.6B activations this is about
  **0.73x** the wire size at width 64 (0.75x at the head input), for roughly 0.3 ms
  of CPU per 128 KiB. It is on by default; disable with
  `BLOOMBEE_CHAIN_COMPRESS=0`.
- **Linear layout is the two-GPU default.** With `BLOOMBEE_HEAD_ON_EDGE` unset, the
  tail owns `lm_head`; only the forward hidden state crosses the link and the tiny
  token ids come back. `BLOOMBEE_HEAD_ON_EDGE=1` still works and is for a CPU-owned
  head, but it doubles the hidden traffic.
- **Do not over-size `--inference_max_length`.** At width 64 on the GTX 1660S the
  14-layer tail step was 189 ms at `max_len=512` but 87 ms at 96-128. The session is
  32+64 tokens, so 96 is enough; the graph attends over the configured span.

Measured on Qwen3-0.6B, fp16, 0:14 (RTX 3070) + 14:28 (GTX 1660S), 64 new tokens,
VPN. `Σ` is the sum of per-client decode rates; `e2e` is all generated tokens divided
by wall time, including prompt prefill. Base is `51fabd1`; the best base tuning found
added `BLOOMBEE_ENABLE_MICROBATCH_PIPELINE=1`, `BLOOMBEE_MICRO_BATCH_SIZE=64`,
`BLOOMBEE_LOSSLESS_WRAPPER=1`, server `--batch_size 256 --attn_cache_tokens 24576
--max_batch_size 24576`, client batch 190:

| Configuration | Users | Σ tok/s | e2e tok/s |
|---|---:|---:|---:|
| base `51fabd1`, tuned, microbatch 64 + lossless | 190 | 194.81 | - |
| fast, one lane, width 64, max_len 96 | 64 | 287.26 | 244.96 |
| fast, one lane, width 256, max_len 96 | 256 | 338.12 | 281.88 |
| fast, one lane, width 512, max_len 96 | **512** | 235.53 | 207.09 |
| fast, **two lanes**, width 64 each, max_len 96 | 128 | 442.80 | 369.13 |
| fast, **two lanes**, width 128 each, max_len 96 | 256 | **524.35** | **419.57** |
| fast, **two lanes**, width 192 each, max_len 96 | 384 | 463.35 | 383.90 |

The one-lane row above 256 already beats the best base configuration. The two-lane
rows are an additional scaling mode: two independent 14/28 pipelines on the same two
GPUs, each with its own chain port, row engine and KV; each lane duplicates the
weights. They fill the time the single lane spends waiting for its tail replay and the
link. The maximum sustained rate found is 524.35 tok/s at 256 users (two lanes) and
the maximum simultaneous sessions found is 512 (one lane, width 512). For a single
model copy per node, use one lane and size `BLOOMBEE_CHAIN_BATCH` / the client count
accordingly.

The 2026-12-17 experiment data, including the base microbatch sweep and the failed
larger-width runs, is in `experiments/2026-12-17-fastpath/FAST_PATH_2PC_WIN.md`.
Equivalent full-batch stage timings (N=64, prompt 32 + 64 generated, `max_len=96`,
base without micro-batching, fast one lane) are in
`experiments/2026-12-17-fastpath/STAGE_TIMING_EQUIV.md` and the two
`stage_timing_equiv*.csv` files; they use `BLOOMBEE_CHAIN_TIMING=1` on the fast
side. The fast timing client holds all prefills before decode and uses a 50 ms batch
window so every decode batch is the full 64 rows. Cross-host `T_NIC→NIC` needs a
continuous clock offset monitor (`experiments/2026-12-17-fastpath/scripts/clock_monitor.py`):
on WSL the offset drifted from about -81 ms to -472 ms during one timing run.
Correctness was re-checked on the final commit `87ee4a7` on 2 PCs at N=16 with the
compressed batched link: `match_solo` was true for all 16 sessions
(`experiments/2026-12-17-fastpath/verify_final_n16/`), and the worker logs show
`batched_link=True` and 16-row row mode. An earlier check run is
`row2_batchlink_check_n16_ml96_comp`. The ten tests in
`tests/test_distributed_row_engine.py` include a bit-exact fp16/fp32 round-trip of
compressed batch frames and the new timing metadata checks. The VPN is shared and noisy; run your own repeat before
presenting absolute numbers.
