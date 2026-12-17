# BloomBee image

Code only — weights are a runtime mount (`-v /srv/hf:/opt/hf`). One image serves
bootstrap, worker and client; a node loads only the shards behind its `--block_indices`.

## Local CPU quick start

With Docker and Docker Compose running, run from the repository root:

```bash
./deploy/docker/run.sh --cpu up
```

This pulls the CPU release image from GHCR if it is missing, prepares
`Qwen/Qwen3-0.6B` in a Docker volume, and starts a bootstrap and a worker
serving all 28 layers. Docker selects the image for `linux/amd64` or
`linux/arm64`. The script waits for the layers and prints a test response.
The first start needs network access for the image and the roughly 1.5 GB
model download. Later starts reuse the image and cached weights.

```bash
./deploy/docker/run.sh --cpu ask "Say hello in one sentence."
./deploy/docker/run.sh --cpu status
./deploy/docker/run.sh --cpu logs worker
./deploy/docker/run.sh --cpu down
```

`down` stops the services and keeps the model and bootstrap identity in their
Docker volumes. An `up` after `down` reuses both volumes.
Run `./deploy/docker/run.sh` to see the available commands.

## Local NVIDIA GPU quick start

On a Linux host with Docker Compose, an NVIDIA GPU with native BF16 support,
a CUDA 12.8-compatible driver, and the NVIDIA Container Toolkit configured for
Docker, run from the repository root:

```bash
./deploy/docker/run.sh --gpu up
```

The command pulls the `cu128` image from GHCR if needed, runs a CUDA check, and starts
the same single-host deployment. The worker serves all 28 layers on one GPU
in BF16 while the bootstrap and test client run on the CPU. On success the
command prints `CUDA ready on ...` and a test response. This deployment has its
own Compose project and model cache, which it reuses between GPU runs.

```bash
./deploy/docker/run.sh --gpu ask "Say hello in one sentence."
./deploy/docker/run.sh --gpu status
./deploy/docker/run.sh --gpu logs worker
./deploy/docker/run.sh --gpu down
```

## Image versions

Both quick starts use the published Git tag `v0.1.0-rc.1` by default. Set
`BLOOMBEE_RELEASE_TAG` for `up` and `ask` to select another published version.
For example, after publishing `v0.1.0`:

```bash
BLOOMBEE_RELEASE_TAG=v0.1.0 ./deploy/docker/run.sh --cpu up
```

## Build

For development, `--local` uses an image built from the current checkout
and builds it if it is missing. Pass `--local` when you start the deployment
and when you send a prompt to it.

```bash
./deploy/docker/run.sh --cpu --local up
```

```bash
./build.sh cpu
./build.sh cu128
DRY_RUN=1 ./build.sh cu128     # print the tag, build nothing
TAG_SHA=1 ./build.sh cu128     # add git sha to tag
```

Tag = `<__version__>-<flavor>`.

## Run

Notes:

- `$ANNOUNCE_IP` — address other peers dial you at: your LAN IP (e.g. `192.168.3.2`) or a public IP with a forwarded port;
- `$BOOTSTRAP` — the `/ip4/<ip>/tcp/31340/p2p/<id>` multiaddr printed by the bootstrap; every worker and client passes it to `--initial_peers`.

Bootstrap (no GPU; can share a host with a worker — use a different port):

```bash
docker run -d --name bootstrap --network host -v /srv/hf:/opt/hf bloombee:0.1.0-cu128 \
  python -m bloombee.cli.run_dht \
    --host_maddrs /ip4/0.0.0.0/tcp/31340 \
    --announce_maddrs /ip4/$ANNOUNCE_IP/tcp/31340 \
    --identity_path /opt/hf/bootstrap.id --no_relay --refresh_period 10
# copy the printed /ip4/<ip>/tcp/31340/p2p/<id> into $BOOTSTRAP
```

Worker:

```bash
docker run --name bb --gpus all --network host --ipc=host \
  -v /srv/hf:/opt/hf bloombee:0.1.0-cu128 \
  python -m bloombee.cli.run_server Qwen/Qwen3-0.6B \
    --initial_peers "$BOOTSTRAP" --block_indices 0:28 \
    --identity_path /opt/hf/node-0.id \
    --host_maddrs /ip4/0.0.0.0/tcp/31341 \
    --announce_maddrs /ip4/$ANNOUNCE_IP/tcp/31341 \
    --cache_dir /opt/hf/bloombee --torch_dtype bfloat16 --throughput eval \
    --batch_size 32  # max batch accepted; client batch must not exceed it
```

## Benchmark

Fixed-workload client that reports per-step latency and throughput.
See `README.logging.md` for what the numbers mean.

CPU:

```bash
docker run --rm --network host -v /srv/hf:/opt/hf bloombee:0.1.0-cu128 \
  python benchmarks/benchmark_inference.py --model Qwen/Qwen3-0.6B \
    --initial_peers "$BOOTSTRAP" --dht_prefix "Qwen/Qwen3-0-6B" \
    --torch_dtype float32 --client_device cpu --prompt_len 32 --seq_len 128 \
    --batch_size 32
```

GPU:

```bash
docker run --rm --gpus all --network host -v /srv/hf:/opt/hf bloombee:0.1.0-cu128 \
  python benchmarks/benchmark_inference.py --model Qwen/Qwen3-0.6B \
    --initial_peers "$BOOTSTRAP" --dht_prefix "Qwen/Qwen3-0-6B" \
    --torch_dtype bfloat16 --client_device cuda --prompt_len 32 --seq_len 128 \
    --batch_size 32
```

## Publish

Push a Git tag such as `v0.1.0` to run the release workflow:

```bash
git tag v0.1.0
git push origin v0.1.0
```

GitHub Actions runs the unit tests, both CPU Compose checks, and the CUDA
build check on the tagged commit before publishing. The workflow adds
`-cpu` and `-cu128` to the Git tag and publishes to the repository's GHCR
namespace. The CPU tag contains `linux/amd64` and `linux/arm64`. The
`cu128` tag contains `linux/amd64`.

GHCR creates new packages as private. Pulls require package access until a
package owner makes the package public.
[GitHub Container Registry documentation](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry#pushing-container-images)

```bash
docker pull ghcr.io/pahansan/bloombee-enterprise:v0.1.0-cpu
docker pull ghcr.io/pahansan/bloombee-enterprise:v0.1.0-cu128
```

## GPUs

```bash
docker run --rm --gpus all ghcr.io/pahansan/bloombee-enterprise:v0.1.0-cu128 python -c \
 "import torch;print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), torch.cuda.is_bf16_supported())"
```
