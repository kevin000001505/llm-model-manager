import os
import re

# --- Paths ---
CACHE_DIR = "/models/.cache"
SERVED_DIR = "/models/served"
CONFIG_PATH = os.path.join(SERVED_DIR, "config.yaml")
STATE_FILE = os.path.join(SERVED_DIR, "state.json")
LLAMA_SWAP_CONTAINER = os.environ.get("LLAMA_SWAP_CONTAINER", "llama-swap")


# --- GPUs ---
def parse_gpus(spec: str) -> dict:
    """'r9700:Vulkan0,card2:Vulkan1' -> {'r9700': 'Vulkan0', 'card2': 'Vulkan1'}, in order.
    The value is the llama.cpp device name (`llama-server --list-devices`)."""
    gpus = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, device = item.partition(":")
        name, device = name.strip(), device.strip()
        if not name or not device or name in (GPU_ALL, GPU_CPU):
            raise ValueError(f"GPUS entry {item!r} must be name:device, e.g. r9700:Vulkan0")
        gpus[name] = device
    return gpus


# A config placed on GPU_ALL spans every card and runs alone. With GPUS unset, every config is
# GPU_ALL and llama-swap keeps its default of one model at a time.
GPU_ALL = "all"
# A config placed on GPU_CPU holds no card: it is started with `--device none` ("none = don't
# offload", llama.cpp's own value, so this works on every backend) and the matrix router lets it
# run beside anything. Available whether or not GPUS is set.
GPU_CPU = "cpu"
GPUS = parse_gpus(os.environ.get("GPUS", ""))

# --- Kinds ---
# A config's kind picks the llama-server flags the deploy form suggests, the placement it defaults
# to, and the endpoint it answers on. It does not change how the model is downloaded, and sync
# reads only the placement: the params box stays the one source of truth for flags.
KIND_CHAT = "chat"            # /v1/chat/completions
KIND_EMBEDDING = "embedding"  # /v1/embeddings  (--embedding)
KIND_RERANK = "rerank"        # /v1/rerank      (--reranking, which sets pooling to RANK itself)
KINDS = (KIND_CHAT, KIND_EMBEDDING, KIND_RERANK)
# These are small enough to serve from the CPU, so that is where the form puts them by default.
# It stays a default: a bigger embedder is much faster indexing a corpus on a card.
CPU_DEFAULT_KINDS = (KIND_EMBEDDING, KIND_RERANK)

# --- Backends ---
BACKEND_LLAMA = "llama"
BACKEND_RADIANCE = "radiance"
BACKEND_STRATA = "strata"
BACKEND_PAITON = "paiton"
BACKENDS = (BACKEND_LLAMA, BACKEND_RADIANCE)  # what /api/setup (the HF download form) accepts
# Paiton and Strata serve what their own image holds, so neither is in BACKENDS: the HF download
# form cannot make one. They are registered from their own panel (/api/paiton, /api/strata).
PANEL_BACKENDS = (BACKEND_PAITON, BACKEND_STRATA)
# The box's main engine, shown first in the UI. It may be a PANEL_BACKENDS one, which the deploy
# form cannot start: DEFAULT_FORM_BACKEND is what that form falls back to.
DEFAULT_BACKEND = os.environ.get("DEFAULT_BACKEND", BACKEND_PAITON)
# What the deploy form starts on. radiance falls back to llama.cpp while it is off (MODELS_HOST
# unset), and a DEFAULT_GPU that isn't a GPUS name falls back to RADIANCE_GPU, then to all cards.
DEFAULT_FORM_BACKEND = os.environ.get("DEFAULT_FORM_BACKEND", BACKEND_RADIANCE)
DEFAULT_GPU = os.environ.get("DEFAULT_GPU", "r9700")

# radiance runs as a sibling container that llama-swap starts through the docker socket, so its
# volume must name the HOST path of /models. Leaving MODELS_HOST unset turns the backend off.
MODELS_HOST = os.environ.get("MODELS_HOST", "")
RADIANCE_IMAGE = os.environ.get("RADIANCE_IMAGE", "stilldeadcode/radiance:latest")
RADIANCE_GPU = os.environ.get("RADIANCE_GPU", "")  # the GPUS entry radiance runs on
RADIANCE_GROUPS = [g.strip() for g in os.environ.get("RADIANCE_GROUPS", "").split(",") if g.strip()]  # host render/video GIDs
RADIANCE_PORT = 8000
RADIANCE_LABEL = "llm-model-manager.radiance"
LLAMA_NET = os.environ.get("LLAMA_NET", "llm-llama-net")
RADIANCE_EXT = ".rad"
RADIANCE_CONFIG_EXT = ".radiance.yaml"  # radiance 2.x reads its settings from this file only
# Local .rad files (made by the convert job, or copied in by hand) live here; a config with
# "source": "local" serves one of them instead of a file from a HF repo. Its "quant" is the path
# relative to MODELS_ROOT, which is the same in every container that mounts /models.
MODELS_ROOT = "/models"
RADIANCE_LOCAL_DIR = os.path.join(MODELS_ROOT, "rad")
RADIANCE_CONVERT_NAME = "radiance-convert"  # the container of the running rad-convert job
SOURCE_LOCAL = "local"

# Strata (https://github.com/Niko1221/Strata) also runs as a sibling container. Strata downloads and
# prepares its own model into STRATA_DATA_HOST (the host folder of its /data, see stacks/strata/
# prepare.sh), so a strata config names a saved Strata preset, not a HF repo. Unset: backend off.
STRATA_DATA_HOST = os.environ.get("STRATA_DATA_HOST", "")
STRATA_IMAGE = os.environ.get("STRATA_IMAGE", "ghcr.io/niko1221/strata:0.2.13-rocm-gfx120x")
STRATA_GPU = os.environ.get("STRATA_GPU", "")  # the GPUS entry Strata runs on (it needs the card to itself)
STRATA_GROUPS = [g.strip() for g in os.environ.get("STRATA_GROUPS", "").split(",") if g.strip()]  # host render/video GIDs
STRATA_PORT = 8080
STRATA_LABEL = "llm-model-manager.strata"

# Paiton (https://github.com/Eliovp-BV/paiton-vllm-plugin, AMD RDNA4 gfx1201) is a third sibling
# container, and the one this box serves chat models with. Its images are prebuilt and published
# on ghcr.io: the engine (a pinned vLLM + ROCm + the Paiton plugin and kernels) is baked in, and
# the first start downloads that image's weight set into PAITON_CACHE_HOST, checksums it, and
# keeps the compile caches beside it. So a paiton config names an IMAGE, not a HF repo, and the
# manager downloads nothing itself. Unset PAITON_CACHE_HOST: backend off.
PAITON_CACHE_HOST = os.environ.get("PAITON_CACHE_HOST", "")
PAITON_IMAGE = os.environ.get(
    "PAITON_IMAGE",
    "ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3",
)
# The model id the image's own OpenAI server answers to ("qwen4" for the Qwen4-35B-A3B image).
# llama-swap's id is the config name, so its entry rewrites the name with useModelName.
PAITON_MODEL_NAME = os.environ.get("PAITON_MODEL_NAME", "qwen4")
# Default entrypoint options for a new config. 4-bit weights (44.6 GB, 262144 tokens of context)
# rather than the image's own 3-bit default.
# An empty PAITON_ARGS from compose still means this default, not "no options".
PAITON_ARGS = os.environ.get("PAITON_ARGS") or "--weights 4bit"
PAITON_GPU = os.environ.get("PAITON_GPU", "")  # the GPUS entry Paiton runs on (it needs the card)
PAITON_GROUPS = [g.strip() for g in os.environ.get("PAITON_GROUPS", "").split(",") if g.strip()]
# Optional: a host folder of already-downloaded Paiton weights, mounted read-only at /weights.
PAITON_WEIGHTS_HOST = os.environ.get("PAITON_WEIGHTS_HOST", "")
# The prepare run downloads from the Hub, and anonymous downloads are rate-limited: pass the
# manager's own token to it. Serving needs no token (the weights are in the cache by then), which
# is just as well -- a serving command is written into llama-swap's config.yaml on disk.
PAITON_HF_TOKEN = os.environ.get("HF_TOKEN", "")
PAITON_PORT = 8000
PAITON_LABEL = "llm-model-manager.paiton"

# --- Patterns ---
QUANT_REGEX = r'[-._]((?:UD-)?[A-Za-z]*Q[0-9][A-Za-z0-9_]*|BF16|F16|F32|MXFP4_MOE)(?:-\d{5}-of-\d{5})?\.gguf$'
SHA_RE = re.compile(r'/snapshots/([a-f0-9]{40})/')

# llama-server short flags (single dash) — everything else uses double dash
LLAMA_SHORT_FLAGS = {
    "a", "b", "bs", "c", "cb", "cd", "cl", "cmoe", "cmoed", "cpent", "cram",
    "ctk", "ctkd", "ctv", "ctvd", "ctxcp", "dev", "devd", "dio", "dr", "dt",
    "e", "fa", "fit", "fitc", "fitt", "h", "hf", "hfd", "hff", "hffv", "hft",
    "hfv", "j", "jf", "kvo", "kvu", "l", "lcd", "lcs", "lv", "m", "md", "mg",
    "mm", "mmu", "mu", "mv", "n", "ncmoe", "ngl", "ngld", "np", "ot", "otd",
    "r", "rea", "s", "sm", "sp", "sps", "t", "tb", "tbd", "td", "to", "ts",
    "ub", "v",
}
