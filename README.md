# LLM Model Manager

Manage HuggingFace GGUF models with a single-panel UI. Downloads, pins revisions, and auto-generates llama-swap configs.

## Quick Start

```bash
export MODELS=/path/to/models HF_TOKEN=hf_...
./up.sh
```

Open `http://localhost:8000` → deploy a model → it appears at `http://localhost:8080` (llama-swap API).

## Backends

```bash
LLAMA_BACKEND=vulkan ./up.sh   # AMD Vulkan
LLAMA_BACKEND=cuda ./up.sh     # NVIDIA CUDA (default)
PAITON=1 ./up.sh up            # + Paiton (AMD RDNA4, this box's main engine)
RADIANCE=1 ./up.sh up          # + radiance (AMD RDNA4, .rad containers)
```

Four engines can serve at once, each as a llama-swap model: **llama.cpp** (GGUF, every card),
**Paiton** (prebuilt RDNA4 images — see below), **radiance** (`.rad` containers) and **Strata**
(prepared packs). The last three run as sibling containers on one card.

## How It Works

Two containers share a volume at `/models`:

| Container | Port | Role |
|---|---|---|
| `llm-model-manager` | 8000 | UI + API — downloads GGUF from HF, writes `config.yaml` |
| `llama-swap` | 8080 | llama-server proxy — reads `config.yaml`, serves models |

State is persisted in `/models/served/state.json`. Model cache lives at `/models/.cache` (HF cache).

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `MODELS` | *(required)* | Host path mounted as `/models` |
| `HF_TOKEN` | *(required)* | HuggingFace token for gated models |
| `LOG_LEVEL` | `INFO` | Python log level |
| `LLAMA_BACKEND` | `cuda` | GPU backend: `cuda`, `vulkan` |
| `LLAMA_DOCKERFILE` | `Dockerfile.llama.cuda` | llama-swap Dockerfile to use |
| `DEFAULT_BACKEND` | `paiton` | The box's main engine, shown first in the UI |
| `DEFAULT_FORM_BACKEND` | `radiance` | What the HF deploy form starts on (`llama` or `radiance`) |
| `PAITON_CACHE` | `${MODELS}/paiton` | Host folder for Paiton's weights and compile caches |
| `PAITON_IMAGE` | Qwen4-35B-A3B r2.3 | Default Paiton image |
| `PAITON_ARGS` | `--weights 4bit` | Default entrypoint options for a new Paiton config |
| `PAITON_GPU` | *(unset)* | The `GPUS` entry Paiton runs on |

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Frontend UI |
| `GET` | `/api/models` | List cached models & revisions |
| `GET` | `/api/quants?repo=...` | Available quant variants for a HF repo |
| `GET` | `/api/commits?repo=...` | Commit history with pin status |
| `POST` | `/api/setup` | Deploy a model (downloads if needed) |
| `GET` | `/api/paiton` | Paiton image catalogue, what is pulled, pull and prepare jobs |
| `POST` | `/api/paiton` | Serve a Paiton image as a llama-swap model |
| `POST` | `/api/paiton/pull` | `docker pull` an image in the background |
| `POST` | `/api/paiton/prepare` | Download an image's weight set into the cache |
| `DELETE` | `/api/configs/{name}` | Remove a config (auto-prunes cache) |
| `POST` | `/api/revisions/delete` | Delete a cached revision |
| `WS` | `/ws` | Real-time state updates |

## GPU Placement

Name your cards in `.env` with their llama.cpp device names (`llama-server --list-devices`):

```bash
GPUS=r9700:Vulkan0,card2:Vulkan1
```

The deploy form then gets a **Placement** choice per config: one card, *All GPUs*, or *CPU only*.
llama-server is started with `--device` for that card, and llama-swap's matrix router lets configs
on different cards run at the same time. A config on a card that is busy swaps out the one there;
an *All GPUs* config runs alone. Without `GPUS`, nothing changes for GPU configs: every one uses
every card, one at a time.

## Embedding & Rerank Models

The deploy form has a **Kind**: `Chat`, `Embedding` or `Rerank`. It fills in the right
llama-server flags and defaults the placement to *CPU only*, so an embedding model serves from the
CPU **next to** your GPU model instead of swapping it out.

| Kind | Endpoint | Flags the form fills in |
|---|---|---|
| Chat | `/v1/chat/completions` | the usual sampling defaults |
| Embedding | `/v1/embeddings` | `--embedding -ngl 0 -t 4 -c 2048 -b 2048 -ub 2048` |
| Rerank | `/v1/rerank` | `--reranking -ngl 0 -t 4` |

Deploy one like any other model — paste a GGUF repo (e.g. `unsloth/embeddinggemma-300m-GGUF`),
pick a quant, pick **Embedding**, deploy. It answers on the same `:8080` as everything else:

```bash
curl http://localhost:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model": "embeddinggemma-Q8_0", "input": "hello"}'
```

The `model` is the config name plus its quant, as shown on the card. Notes:

- A CPU config is started with `--device none`, so it holds no card. It loads on the first request
  and then stays resident (llama-swap never unloads by default).
- No `--pooling` is set on purpose: llama.cpp uses the GGUF's own pooling type, which is the right
  one. Overriding it silently degrades your vectors.
- Embedding models are non-causal, so `-b`/`-ub` must be **at least** `-c`. Raise all three
  together for an embedder with a longer context than 2048.
- *CPU only* is just the default. Put a large embedder on a card instead if you are indexing a
  corpus — it is far faster, and it still co-exists with your other GPU configs.
- `-t 4` is deliberately conservative so the embedding model cannot starve the CPU work your GPU
  model does. Edit it in the Parameters box if you have cores to spare.

## Paiton Backend

[Paiton](https://github.com/Eliovp-BV/paiton-vllm-plugin) is ElioVP's vLLM plugin and kernel set for
the Radeon AI PRO R9700 (RDNA4, `gfx1201`), shipped as prebuilt images on `ghcr.io`. A pinned vLLM,
ROCm, Torch and the plugin are all inside the image, so nothing is built here and the manager
downloads no weights: the first start of an image fetches **its own** weight set into `PAITON_CACHE`
and checksums it. That is why a paiton config names an image and its entrypoint options rather than
a HF repo and a quant, and why it is registered from the **Paiton** panel, not the deploy form.

```bash
PAITON_GPU=r9700 PAITON=1 ./up.sh up
# or by hand:
curl -X POST http://localhost:8000/api/paiton/pull -H 'Content-Type: application/json' \
  -d '{"image": "ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3"}'
curl -X POST http://localhost:8000/api/paiton/prepare -H 'Content-Type: application/json' \
  -d '{"image": "ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3", "args": "--weights 4bit"}'
curl -X POST http://localhost:8000/api/paiton -H 'Content-Type: application/json' \
  -d '{"name": "qwen4-35b-a3b", "args": "--weights 4bit"}'
```

Disk comes in two parts: the image (**about 42 GB** for Qwen4-35B-A3B) and its weight set
(**44.6 GB** at `--weights 4bit`, 41.2 GB at `3bit`), plus about 0.3 GB of compile caches per weight
set. **Pull the image and press "Download weights" before the first request**: `--download-only`
needs no GPU and keeps that hour out of llama-swap's health check, which is why the panel has the
button at all.

Options in a config are the *image's*, not vLLM's: `--weights 4bit|3bit`, `--kv fp8|bf16`,
`--max-model-len`, `--max-num-seqs` (1–8), `--thinking on`, `--vision`, `--fast-prefill`,
`--prefix-cache`. At 4-bit a request can use 262,144 tokens of context (499,712 at 3-bit).
The port and `--weights-dir` are set by the manager. The container also gets
`GPU_MAX_HW_QUEUES=1`, which Paiton's docs make RDNA4's fast decode path depend on.

The image's own OpenAI server answers to a fixed model id (`qwen4`), so the llama-swap entry
rewrites each request's model name with `useModelName`: clients only ever use the **config name**.

Named images and their ids live in `backend/paiton.py` (`CATALOGUE`); any other tag can be typed
into the panel, and then `PAITON_MODEL_NAME` (or the panel's last field) says what id it serves.

## radiance Backend

[radiance](https://codeberg.org/StillDeadcode/radiance) serves `.rad` containers (e.g.
`StillDeadcode/qwen3.8-27b-iq8r-dflash`) on AMD RDNA4 cards. It needs radiance 2.x; 1.x MXFP4
and block-FP8 containers are refused by 2.x. To turn it on, add
`docker-compose.radiance.yml` to `COMPOSE_FILE` (or `RADIANCE=1 ./up.sh up`) and set:

```bash
RADIANCE_GPU=r9700   # the GPUS entry radiance runs on
RENDER_GID=992       # getent group render | cut -d: -f3
VIDEO_GID=44         # getent group video | cut -d: -f3
```

The deploy form opens on radiance and the `r9700` card. Set `DEFAULT_BACKEND=llama` and/or
`DEFAULT_GPU=<GPUS name|all>` to change that; without radiance enabled it falls back to llama.cpp,
and a `DEFAULT_GPU` that isn't in `GPUS` falls back to `RADIANCE_GPU`, then to all cards.

Pick **radiance** as the backend (a repo of `.rad` files only selects it by itself), choose the
`.rad` file, and deploy. radiance 2.x takes its settings only from a YAML file, so each sync writes
`/models/served/<name>.radiance.yaml` and starts radiance with `--config` on it. Flat keys in the
params JSON go into the model's entry (`{"tp": 2, "max-model-len": 131072, "kv-cache-dtype": "i8"}`);
`server`, `memory`, `scheduler`, `defaults`, `groups` and `cards` keys go to the top level of the file
(`{"memory": {"gpu-headroom-mib": 512}}`). `server.host`/`port` and the model path are always set by
the manager. llama-swap starts each radiance config as a sibling container on the
`llm-llama-net` network and stops it on swap, so a radiance config and llama.cpp configs share its
card the same way llama.cpp configs do. The override mounts the docker socket into llama-swap,
which gives it root on the host.

### Local .rad files, 4-bit conversion and the drafter

The **radiance** panel (shown when the backend is on) serves `.rad` files from `/models/rad`
without a HF repo, and converts models into 4-bit `.rad` files there:

- **Serve a local .rad**: pick a file under `/models/rad`, name the config and deploy. Copy a file
  in by hand or convert one.
- **Convert to 4-bit**: give the bf16 release's HF repo (e.g. `Qwen/Qwen3.8-27B`) or a checkpoint
  folder under `/models`. `auto` quantises to int4 by round to nearest, which needs no calibration
  data and works for any architecture radiance supports. It first checks each candidate grid with
  `rad-convert --plan-only` against the model's kernels, then converts with the first that fits
  (CPU, an hour or more for a 27B). A stock recipe from the image can be picked instead: those are
  model-specific and often better. Recipes that need calibration are not offered. The source is
  kept under `/models/rad/src/`; delete it when done.
- **Drafter**: radiance uses the MTP / DFlash2 head built into a `.rad`. The form's *Drafter*
  choice sets `auto` (the file's own setting), `adaptive` (drafts follow each request's acceptance)
  or `off` (frees the head's VRAM). A file without a head ignores it.

New radiance configs start from radiance's own one-card R9700 settings: `tp: 1`,
`max-num-seqs: 8`, `max-model-len: 200000`, `kv-cache-dtype: i8`,
`memory.gpu-headroom-mib: 160` and `scheduler.load-timeout: 600s`.

## Strata Backend

[Strata](https://github.com/Niko1221/Strata) runs Qwen3.8-Flash-Next packs on AMD cards (HIP). Strata downloads and
prepares its own model, so prepare a preset first (`/etc/komodo/stacks/strata/prepare.sh`), then add
`docker-compose.strata.yml` to `COMPOSE_FILE` and register the preset:

```bash
STRATA_GPU=r9700   # the GPUS entry Strata runs on (data dir: STRATA_DATA, default ${MODELS}/strata)
curl -X POST http://localhost:8000/api/strata -H 'Content-Type: application/json' \
  -d '{"name": "Qwen3.8-Flash-Next-IQ3_XXS-Strata", "preset": "llm", "label": "IQ3_XXS"}'
```

The **Strata Settings** panel shows each preset's choices (context, parallel requests, pictures, KV format, drafter,
tuning, advanced engine settings) and applies changes: it stops the model, saves the preset and starts it once to check.

llama-swap starts it as a sibling container on `llm-llama-net` (the override mounts the docker socket into llama-swap,
which gives it root on the host) and stops it on swap.

## MTP (Multi-Token Prediction)

llama-server is built with MTP speculative decoding. The llama.cpp version is pinned
via `LLAMA_CPP_REF` (single source of truth in `docker-compose.yml`, overridable in
`.env`) — bump it to rebuild against a newer commit; changing it busts the cached
git-clone layer. llama-server's own embedded chat app is not built (CMake's
`LLAMA_BUILD_UI` stays at its default `OFF`); this stack serves `src/frontend/` plus
llama-swap's UI.

MTP is **model-specific** — it only works with MTP-prepared GGUFs (e.g. `Qwen3.6-MTP`),
not arbitrary models. Two distribution patterns:

- **Grafted GGUFs** (MTP layers baked into the quant file, e.g. `unsloth/Qwen3.6-27B-MTP-GGUF`):
  tick *Enable MTP* in the deploy form, or add `"spec-type": "draft-mtp"` (and optionally
  `"spec-draft-n-max": N`) to the parameters JSON. Works out of the box. Verified ~1.7×
  speedup on Qwen3.6-27B at `spec-draft-n-max: 4` (see `scripts/bench_mtp_nmax.sh`).
- **Separate-head repos** (purpose-built draft module shipped alongside the main model,
  e.g. gemma-4's `gemma4-assistant` head `mtp-gemma-4-31B-it.gguf` in
  `unsloth/gemma-4-31B-it-qat-GGUF`): additionally set
  `"model-draft": "/models/.../<head>.gguf"` in the parameters. Verified loading +
  drafting on gemma-4-31B. ⚠️ Not every `*-MTP.gguf` works this way — some "head-only"
  repos are **graft sources** for a `convert.py` step (incomplete hparams, declare the
  full base arch) and fail to load as a runtime draft; those must be grafted into the
  base GGUF first.

The *Enable MTP* checkbox only wires the flags; it does not validate that the model
actually carries MTP heads.

> **Pin note:** `LLAMA_CPP_REF` is now `bd9a15f6` (2026-12-04), bumped from `d2462f8f`
> (2026-06-09) to pick up Qwen4 / Engram support. The old pin was held because the commit
> right after it (`e95dae18`, #24086) regressed loading of dense non-MTP `qwen35` models
> (e.g. plain `Qwen3.6-27B`). Upstream has carried a maintained Qwen3.6-27B test snapshot
> since `a8f8294c` (#32845, 2026-11-23), so that regression is believed fixed — but it has
> **not** been re-verified on this hardware. After any rebuild, load a dense non-MTP
> `qwen35` model before trusting the stack.

## Qwen4 / Engram (n-gram memory)

Qwen4 keeps a large per-layer-embedding ("Engram") n-gram table in the GGUF as the tensor
`per_layer_token_embd.weight`. llama.cpp marks it for on-demand reading, so it stays in the
file on disk and only the rows a batch needs are read:

```
-lzm, --lazy-mode {on|auto|off}   (env: LLAMA_ARG_LAZY_MODE, default: auto)
```

`auto` already reads it from disk when the tensor is larger than 4 GiB, so a ~11 GB Engram
table needs no flag at all. Pass `lazy-mode: on` in a config's parameters JSON to force it
regardless of size. Notes:

- It requires mmap, which you get even with `--load-mode none`; don't use `-lm mlock` /
  `mmap+mlock` (mlock deliberately skips lazy tensors anyway).
- The table is always gathered on the host CPU, so `ngl`, `ot` and `ncmoe` never move it
  into VRAM. Put the GGUF on NVMe and leave RAM free for page cache — access is a random
  row gather per token, so it is IOPS-bound, not bandwidth-bound.
- Use the long flag name in the parameters JSON (`"lazy-mode": "on"`). `lzm` is not in
  `LLAMA_SHORT_FLAGS`, so `{"lzm": ...}` would render an invalid `--lzm`.
- Needs `LLAMA_CPP_REF` at `74e7f44` (2026-12-03, PR #33626) or later.

## CSS (no Node.js)

```bash
./tailwindcss-linux-x64 -i ./input.css -o ./static/output.css --minify
```

## Development

Modular Python backend (`src/backend/`) with vanilla HTML/CSS/JS frontend (`src/frontend/`).

### Development Server

```bash
./dev.sh dev     # Start with source mounts + auto-reload
./dev.sh dev-down # Stop dev server
```

Source files are selectively mounted via `docker-compose.dev.yml` (preserves compiled CSS).

### Tests

127 tests across 9 test files. Run locally without Docker:

```bash
./dev.sh test
```

Covers: backend (config, models, state, cache, hf_hub, sync, websocket, api) + frontend (HTML structure, form elements, API routes, styling, layout, WebSocket).

### Frontend Structure

The frontend SPA has been modularized from a single ~700-line inline script into 9 separate JS modules:

| Module | Purpose |
|---|---|
| `state.js` | Shared application state |
| `utils.js` | DOM helpers, debounce, JSON validation |
| `api.js` | API communication functions |
| `filter.js` | Client-side search/filter |
| `localmodels.js` | Disk storage data fetching |
| `render.js` | UI rendering (cards, progress bars) |
| `ws.js` | WebSocket connection management |
| `form.js` | Form handling and validation |
| `app.js` | Main entry point, wires modules together |

### Source Structure

| File | Purpose |
|---|---|
| `src/backend/app.py` | FastAPI setup, lifespan, route definitions |
| `src/backend/api.py` | All route handlers |
| `src/backend/config.py` | Constants, paths, regex patterns |
| `src/backend/models.py` | Pydantic request/response models |
| `src/backend/state.py` | State file read/write |
| `src/backend/cache.py` | HF cache scanning and pruning |
| `src/backend/hf_hub.py` | HuggingFace API calls |
| `src/backend/sync.py` | llama-swap config sync |
| `src/backend/download.py` | PTY-based model downloads |
| `src/backend/websocket.py` | WebSocket connection manager |
| `src/frontend/index.html` | SPA HTML (forms, layout, styling) |
| `src/frontend/js/*.js` | 9 modular JavaScript files |
