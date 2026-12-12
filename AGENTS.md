# LLM Model Manager — Agent Notes

## Architecture
- **Modular app**: `src/backend/` (FastAPI) + `src/frontend/` (vanilla HTML/CSS/JS). No lint/typecheck config.
- **Test suite**: 337 tests — 305 backend + 32 frontend E2E. Run with `./dev.sh test` (no Docker).
  The frontend tests need `src/frontend/static/output.css` to exist, so they error out in a
  fresh clone until the Tailwind CSS is built; the backend tests stand alone.
- **Two-container deployment**: `llm-model-manager` (API/UI) + `llama-swap` (llama-server proxy).
- **State**: `/models/served/state.json` + `config.yaml`. **Cache**: `/models/.cache` (HF cache).
- **Frontend CSS**: compiled from `input.css` → `static/output.css` via Tailwind standalone CLI (no Node.js). Rebuild: `./tailwindcss-linux-x64 -i ./input.css -o ./static/output.css --minify`.
- **Source layout**:
  - `src/backend/app.py` — FastAPI setup, lifespan, route definitions
  - `src/backend/api.py` — all route handlers (quants, commits, models, revisions, setup, configs)
  - `src/backend/config.py` — constants, paths, QUANT_REGEX, LLAMA_SHORT_FLAGS
  - `src/backend/models.py` — Pydantic models (ModelSetup, RevisionDeleteReq, LocalRadSetup, RadConvertReq, PaitonSetup, PaitonImageReq, StrataSetup, StrataApply, PowerLimitReq)
  - `src/backend/state.py` — load_state, save_state, iter_configs, format_bytes
  - `src/backend/cache.py` — scan_cache, in_use_revisions, prune_unreferenced_revisions
  - `src/backend/hf_hub.py` — resolve_sha, get_commits, pre_flight_size
  - `src/backend/sync.py` — sync_system, restart_llama_swap
  - `src/backend/download.py` — process_model (PTY download worker)
  - `src/backend/websocket.py` — ConnectionManager, manager singleton
  - `src/backend/radconvert.py` — local .rad files and the 4-bit `rad-convert` job
  - `src/backend/paiton.py` — the Paiton image catalogue, `docker pull` and the weight-download job
  - `src/backend/strata.py` — Strata presets and the apply/prepare run
  - `src/backend/tests/` — 305 pytest tests
  - `src/frontend/index.html` — SPA HTML (forms, layout, styling)
  - `src/frontend/js/*.js` — 13 modular JS files (state, utils, api, filter, localmodels, render, ws, form, power, paiton, strata, radiance, app)
  - `src/frontend/tests/` — 32 pytest E2E tests (HTML structure, form, API, styling, layout)

## Running
```bash
export MODELS=/path/to/models HF_TOKEN=hf_...
# Default backend is CUDA
./up.sh
# Or pick a backend explicitly
LLAMA_BACKEND=vulkan ./up.sh
```

- `up.sh` uses `LLAMA_BACKEND` env var to pick the compose override: `cuda`, `vulkan`.
- Default compose file: `docker-compose.yml` + chosen override. llama-swap Dockerfile is set via `LLAMA_DOCKERFILE` env var (default: `Dockerfile.llama.cuda`).
- **Do not** run `docker compose up` directly — always use `up.sh` so the backend flag is applied consistently.
- **Tests**: `./dev.sh test` runs pytest locally (no Docker). 274 tests: 242 backend (api, app_telemetry, cache, config, download, gpu_radiance, hf_hub, models, power, radconvert, state, strata, strata_settings, sync, ui_assets, websocket) + 32 frontend E2E (HTML structure, form elements, API routes, styling, layout, WebSocket). Run just the backend with `.venv/bin/python -m pytest src/backend/tests -q` when the compiled CSS is absent.
- **Dev mode**: `./dev.sh dev` starts the container with selective source mounts via `docker-compose.dev.yml` (preserves compiled CSS, adds `--reload`). Backend path fixed: `COPY src/backend/ ./backend` (was overwriting `/app/`).

## Key paths & env
| Variable | Purpose |
|---|---|
| `MODELS` | Host volume mounted as `/models` inside containers |
| `HF_TOKEN` | HuggingFace token for gated models |
| `LOG_LEVEL` | Python log level (default: INFO) |
| `LLAMA_BACKEND` | GPU backend: `cuda`, `vulkan` |
| `LLAMA_DOCKERFILE` | llama-swap Dockerfile path (default: `Dockerfile.llama.cuda`) |
| `LLAMA_SWAP_CONTAINER` | llama-swap container name (default: `llama-swap`) |
| `DEFAULT_BACKEND` | The box's main engine, first in the UI (default: `paiton`) |
| `DEFAULT_FORM_BACKEND` | What the HF deploy form starts on (default: `radiance`) |
| `PAITON_CACHE_HOST` | Host path of a Paiton image's `/models/cache`; unset turns the backend off |
| `PAITON_IMAGE` / `PAITON_ARGS` / `PAITON_MODEL_NAME` | Defaults for a new Paiton config |
| `PAITON_GPU` / `PAITON_GROUPS` / `PAITON_WEIGHTS_HOST` | Card, host render/video GIDs, optional read-only weights mount |

## Gotchas
- **Model downloads use PTY** (`pty.openpty()`) to capture `tqdm` progress. Don't change the subprocess env.
- **Revision pinning**: state stores resolved commit SHAs, not branches. Upstream `main` advances don't break pinned models. After a download completes, `refs/main` is updated to point to the downloaded SHA so `scan_cache_dir` can find it.
- **Auto-prune**: on startup and after config deletion, unreferenced cache revisions are deleted automatically.
- **No RPC mode**: the `/api/rpc_mode` toggle was removed; every config is synced. An `"rpc": "host:port"` param still becomes llama-server's `--rpc`.
- **Form defaults**: `DEFAULT_FORM_BACKEND` (default `radiance`) and `DEFAULT_GPU` (default `r9700`) set the deploy form's starting placement via `GET /api/gpus` → `defaults`; radiance off → llama, unknown GPU → `RADIANCE_GPU` → all. `DEFAULT_BACKEND` is a different thing: the box's **engine** (default `paiton`), reported as `defaults.engine`, which may name a backend that form cannot make (`PANEL_BACKENDS`).
- **llama-swap restarts** happen asynchronously after every config change (in a background thread).
- **llama.cpp pin**: `LLAMA_CPP_REF` in `docker-compose.yml` is the single source of truth
  (now `bd9a15f6`, 2026-12-04, for Qwen4/Engram). It sat at `d2462f8f` (2026-06-09) for months
  because `e95dae18` (#24086) regressed dense non-MTP `qwen35` loading; that is believed fixed
  upstream but unverified here, so load a plain `Qwen3.6-27B` after any image rebuild.
- **No web UI stage**: the Dockerfiles do not build llama-server's embedded chat app
  (`LLAMA_BUILD_UI` defaults OFF). Upstream moved its source from `tools/ui` to a top-level
  `ui/apps/chat` monorepo, so the old Node pre-build stage was removed from
  `Dockerfile.llama.vulkan`; don't reintroduce a `tools/ui` build when bumping the pin.
- **Qwen4 Engram**: the n-gram table (`per_layer_token_embd.weight`) is read from disk on
  demand via `-lzm/--lazy-mode` (default `auto` = lazy above 4 GiB). Always host-gathered, so
  `ngl`/`ot`/`ncmoe` can't move it to VRAM. In params JSON use `"lazy-mode"`, not `"lzm"`
  (not in `LLAMA_SHORT_FLAGS`).
- **FastAPI telemetry is switched off** in `app.py` (`telemetry={"tracing": False, "metrics":
  False, "logs": False}`). It is enabled by default, and fastapi 0.165.1 calls
  `opentelemetry._logs.get_logger()` with three positional arguments that
  opentelemetry-api 1.46.0 made keyword-only — a TypeError inside the middleware, before
  routing, so **every** request and websocket upgrade returns 500, 404s included. Don't
  drop that kwarg; `tests/test_app_telemetry.py` guards it.
- **`src/backend/requirements.txt` is pinned** (`==`). It used to be unpinned, so each image
  rebuild silently re-resolved it — that is how the telemetry break arrived. Bump versions
  on purpose, one at a time, and rebuild. The `opentelemetry-api<1.46.0` bound is a backstop
  for the bug above.
- **Quant regex** (`QUANT_REGEX`) drives file matching for GGUF variants and mmproj files. Changing it requires cache re-scan.
- **Tests mock module-level imports**: fixtures patch `backend.state`, `backend.cache`, `backend.sync`, `backend.config` attributes. API tests patch `backend.api.HfApi` (where it's imported in-function) and `backend.api.sync_system` (to avoid deep `os.path` mocking).
- **Sync tests** create mock cache objects matching `scan_cache_dir` return structure: `repos` → `repo_id`, `revisions` → `commit_hash`, `files` → `file_name`/`file_path`/`size_on_disk`.
- **Frontend tests** use httpx + BeautifulSoup (no browser required). A test server fixture starts an isolated backend with patched paths.

## Config kinds (chat / embedding / rerank)
- A config's `kind` (config.py `KINDS`) picks what the deploy form suggests and the endpoint it answers on: `chat` → `/v1/chat/completions`, `embedding` → `/v1/embeddings` (`--embedding`), `rerank` → `/v1/rerank` (`--reranking`). It is **metadata only**: `sync.py` never reads it, so the params box stays the single source of truth for flags. Old state entries without a `kind` render as chat.
- `--reranking` sets embedding mode *and* `LLAMA_POOLING_TYPE_RANK` itself, and `--pooling` defaults to "use model default if unspecified", so neither preset sets `pooling`. Don't add it: the GGUF's own pooling type is the correct one, and overriding it silently degrades the vectors.
- An embedding model is non-causal, so `-b`/`-ub` must be **≥** `-c`. The preset ships `c=b=ub=2048` (EmbeddingGemma's trained context); raise all three together for a longer-context embedder.
- `kind` only *defaults* the placement (`CPU_DEFAULT_KINDS` → `cpu`, reported per-kind by `GET /api/gpus`). An embedding config on a card is legal and much faster for bulk indexing. radiance has no embedding endpoint, so `validate_placement` forces `kind: chat` there.
- Presets live in `src/frontend/js/state.js` (`getEmbeddingDefaultParams`, `getRerankDefaultParams`); `form.js` swaps them only while the params box still holds a known preset (`isUntouched`), so an edited box is never clobbered.

## GPU placement & radiance
- `GPUS=name:VulkanN,...` (config.py `parse_gpus`) enables per-config placement. `sync.py` adds `--device` and a llama-swap **matrix** routing section (one model per card, `all` configs alone). llama-swap v250 has no `capacity` router, so matrix it is.
- **`gpu: cpu`** (`GPU_CPU`) is a placement for CPU-only configs: `sync.py` emits `--device none` (llama.cpp's own don't-offload value, so no per-backend env var is needed) and never a card. It is valid with `GPUS` unset, and `gpu_placement` must **not** degrade it to `all` the way an unknown card name is degraded — that would put the model on a GPU.
- **CPU configs and the matrix router.** Per llama-swap's `docs/config.example.yaml`: *"A model that appears in no set can only run on its own"* and *"a set [a, b, c] also permits any subset of itself"*. So `matrix_routing` ANDs every cpu model into each set (`(m0) & (m1) & m2`), which permits each alone or together. Two consequences to keep in mind when editing it:
  - `all` configs are deliberately left **out** of the sets — being in none is what keeps them exclusive. But once a cpu config exists they must get a set of their own (`all_gpus: "(m1 | m2) & m0"`), or they would evict the cpu model on every request. The `|` keeps the `all` configs exclusive of *each other*.
  - Routing is no longer gated on `cfg.GPUS`: with `GPUS` unset every other config is `all`, and a cpu config still needs a set. `matrix_routing` returns `None` only when fewer than two GPUs have models *and* nothing is on the CPU.
- Nothing sets `ttl`: llama-swap's `globalTTL` already defaults to `0` ("never automatically unload"), so a cpu config loads on first request and then stays resident.
- `backend: radiance` configs serve a `.rad` file (the "quant" is its filename) through `docker run` from llama-swap (`radiance_entry`). Needs `MODELS_HOST` (host path of /models) from `docker-compose.radiance.yml`; without it the backend is off.
- radiance 2.x rejects the pre-2.0 CLI flags and reads only `--config FILE`. `sync_system` writes `/models/served/<name>.radiance.yaml` (`radiance_config`): flat params → `models.<name>`, `server`/`memory`/`scheduler`/`defaults`/`groups`/`cards` → top level; host/port/model are forced. The model id is the config name, which llama-swap's requests carry. The `docker run` line goes into a single-quoted `sh -c`, so `SAFE_ARG` limits it (radiance config names included).
- `restart_llama_swap` stops containers labelled `llm-model-manager.radiance=1` first: they are siblings, not children.
- Tests: `src/backend/tests/test_gpu_radiance.py`.
- **Local .rad files** (`radconvert.py`, `js/radiance.js`): a config with `"source": "local"` serves a file under `/models/rad` (`RADIANCE_LOCAL_DIR`); its `quant` is the path relative to `/models`, `repo`/`revision` are empty, and sync marks it missing when the file is gone. Register with `POST /api/radiance/local` (`{name, path, parameters, original_name}`); the HF form doesn't take it. `GET /api/radiance/local` lists files and the convert job.
- **4-bit convert job**: `POST /api/radiance/convert` (`{source, name, method}`) downloads a HF bf16 repo to `/models/rad/src/` (or uses a folder under `/models`), then tries recipes with `rad-convert --plan-only` (declare + kernel check, writes nothing) and converts with the first that plans, in a container named `radiance-convert`, to `NAME.converting.rad`, renamed to `NAME.rad` on exit 0. `auto` = generic round-to-nearest int4 (`i4 group=128 scale=f16 rule=search` on attention/MLP, `i4 scale=bf16` on routed experts), then the same with `--set quantization_config.quant_method=compressed-tensors`, then (MoE only) experts alone. Stock recipes from the image can be picked; ones that read `$CALIB` are refused. One job at a time; state in `/models/rad/.convert-job.json`; `recover()` in the lifespan hook.
- **Radiance drafter**: the form's drafter select (radiance only; the MTP checkbox is llama.cpp's) maps auto / adaptive / off to `num-speculative-tokens` and `draft-window` (`Utils.applyDrafter`).

## Paiton backend
- `backend: paiton` configs run [Paiton](https://github.com/Eliovp-BV/paiton-vllm-plugin) — ElioVP's vLLM plugin and `gfx1201` kernels for the R9700 — as a sibling container from llama-swap (`paiton_entry` in `sync.py`), like radiance and Strata. This box's **default engine** (`DEFAULT_BACKEND=paiton`).
- The images are prebuilt on `ghcr.io/eliovp/paiton-vllm-plugin:TAG` and hold a pinned vLLM + ROCm + Torch + the plugin. **Nothing is built and no weights are downloaded by the manager**: the image's own first start fetches its weight set into `PAITON_CACHE_HOST` and checksums it. So a paiton config's params are `{image, args, model}` — not a HF repo and quant — and `repo`/`revision` are empty.
- Register with `POST /api/paiton` (`{name, image, args, model, label, original_name}`); the HF form (`/api/setup`, `BACKENDS`) does not take it, and `PANEL_BACKENDS` is what that distinction is called. UI cards show Edit (back into the panel) and Delete.
- Needs `docker-compose.paiton.yml` in `COMPOSE_FILE` (or `PAITON=1 ./up.sh up`). Unset `PAITON_CACHE_HOST` turns the backend off.
- **`useModelName`**: the image's OpenAI server answers to a fixed id (`qwen4` for Qwen4-35B-A3B), not to the config name llama-swap routes by, so the entry rewrites the request's model name. Clients only ever use the config name. New tag → set its id in `CATALOGUE` or in the panel's last field.
- **`CATALOGUE`** in `paiton.py` holds the known tags with their served id, suggested args, sizes and (for MiniCPM5) a non-default container port. Any other tag can be typed in; `image_port`/`image_model_name` then fall back to `PAITON_PORT` / `PAITON_MODEL_NAME`.
- **Two long jobs, both pollable**: `POST /api/paiton/pull` (`docker pull`, 12–42 GB, in a thread, progress in `paiton.status()["job"]`) and `POST /api/paiton/prepare` (runs the image with `--download-only` in a container named `paiton-prepare`, so the 44.6 GB weight download happens **outside** the serving path; needs no GPU). `GET /api/paiton` returns the catalogue, both jobs and free space under `/models`.
- `healthCheckTimeout` is 1800 when any paiton config exists (900 otherwise): enough for a prepared image that recompiles for changed settings, not for a cold weight download — that is what Prepare is for.
- Container flags (`paiton_entry`): `--ipc host` (vLLM's workers need the shared memory), `-e GPU_MAX_HW_QUEUES=1` (RDNA4's fast decode path, per Paiton's docs), `--device /dev/kfd --device /dev/dri`, `--group-add` per `PAITON_GROUPS`, `seccomp=unconfined`, `memlock=-1:-1`, cache at `/models/cache`, optional `PAITON_WEIGHTS_HOST` read-only at `/weights` (adds `--weights-dir /weights`).
- **Options are the image's, not vLLM's**: `--weights 4bit|3bit`, `--kv fp8|bf16`, `--max-model-len`, `--max-num-seqs` (1–8), `--thinking on`, `--vision`, `--fast-prefill`, `--prefix-cache`. `validate_args` allows plain flags and values only (they end up in a `sh -c` string) and refuses what the entry sets itself (`--weights-dir`, `--port`, `--host`, `--listen`).
- `restart_llama_swap` stops `llm-model-manager.paiton=1` containers too (`docker stop -t 120`).
- Tests: `src/backend/tests/test_paiton.py` (39).

## Strata backend
- `backend: strata` configs run [Strata](https://github.com/Niko1221/Strata) (AMD HIP) as a sibling container from llama-swap (`strata_entry` in `sync.py`), like radiance. Strata downloads and prepares its own model, so a strata config names a saved Strata **preset**, not a HF repo: no snapshot lookup, no download, `repo`/`revision` empty.
- Register one with `POST /api/strata` (`{"name", "preset", "label"}`); the HF form (`/api/setup`, `BACKENDS`) does not take it. UI cards show Delete only.
- Needs `docker-compose.strata.yml` in `COMPOSE_FILE`: `STRATA_DATA_HOST` (host path of Strata's `/data`, default `${MODELS}/strata`), `STRATA_IMAGE`, `STRATA_GPU`, `STRATA_GROUPS`. Unset `STRATA_DATA_HOST` turns the backend off.
- The preset is made once by `/etc/komodo/stacks/strata/prepare.sh` (keyless: llama-swap can't add an Authorization header; `STRATA_ALLOWED_HOSTS=*` because llama-swap passes the client's Host through). The container publishes no port.
- `restart_llama_swap` stops `llm-model-manager.strata=1` containers too (`docker stop -t 120`: the engine drains on SIGTERM).
- **Strata Settings panel** (`src/backend/strata.py`, `src/frontend/js/strata.js`): `GET /api/strata/presets` reads the presets with a one-off `strata launch --list-presets` container (api_key is never returned); `POST /api/strata/apply` stops the served Strata model and starts `strata launch --preset P ... --save-preset P` in a container named `strata-prepare` (the same name prepare.sh uses, so one run at a time); `GET /api/strata/job` gives its state and log tail. The llama-swap entry waits while `strata-prepare` runs. Advanced settings go through `--set KEY=VALUE` (merged into the preset's `extra`; `off` removes a flag).
- Tests: `src/backend/tests/test_strata.py`, `test_strata_settings.py`.

## GPU power limits
- `src/backend/power.py` + `src/frontend/js/power.js`: the "GPU Power Limit" panel sets each card's hwmon `power1_cap` (microwatts) via `GET/POST /api/power` (`{"gpu": "r9700", "watts": 210}`; `watts: null` resets to `power1_cap_default`).
- Wired up by `docker-compose.yml` itself: host `/sys` rw at `/host/sys` (`POWER_SYSFS`) plus `GPU_PCI`. Cards are found by PCI address, not `cardN`. Set `GPU_PCI` or the panel lists no cards. (`docker-compose.power.yml` is a leftover no-op, kept for `COMPOSE_FILE` lists that still name it.)
- Only cards that report `power1_cap_min`/`max` are writable (amdgpu R9700: 210-300 W); a card with `power1_cap` alone shows read-only.
- Caps reset on reboot; chosen values live in `/models/served/power.json` and are re-applied in the lifespan hook.
- Tests: `src/backend/tests/test_power.py` (fake sysfs tree).

## Frontend Module Structure
The inline JS has been modularized into 13 files loaded via `<script>` tags:
- `state.js` — Shared application state (configs, models, expanded sets, GPU info)
- `utils.js` — DOM helpers, debounce, JSON validation, status display
- `api.js` — API communication (fetchGpus, fetchQuants, fetchCommits, setupConfig, deleteConfig, deleteRevision)
- `filter.js` — Client-side search/filter for configs and storage
- `localmodels.js` — Local models / disk storage data fetching
- `render.js` — UI rendering (config cards, storage cards, progress bars, quant badges)
- `ws.js` — WebSocket connection with auto-reconnect
- `form.js` — Form handling, JSON validation, mmproj symlink path updates
- `power.js` — GPU power-limit panel
- `paiton.js` — Paiton panel: image catalogue, pull, weight download, the config form
- `strata.js` — Strata settings panel
- `radiance.js` — local `.rad` files and the 4-bit convert job
- `app.js` — Main entry point, wires all modules, exposes functions for inline HTML handlers

## llama-swap backends
- `Dockerfile.llama.cuda` — NVIDIA CUDA (default)
- `Dockerfile.llama.vulkan` — Vulkan

Each backend has a matching `docker-compose.<backend>.yml` override for GPU device reservations.
