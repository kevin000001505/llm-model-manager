"""Paiton images: the catalogue, what is pulled already, and the pull job.

A paiton config serves one of ElioVP's prebuilt images (ghcr.io/eliovp/paiton-vllm-plugin:TAG,
https://github.com/Eliovp-BV/paiton-vllm-plugin). Everything the engine needs is inside the
image -- a pinned vLLM, ROCm, Torch and the Paiton plugin with its gfx1201 kernels -- so there is
nothing here to build and no HF snapshot to manage. The first start of an image downloads its own
weight set into PAITON_CACHE_HOST (mounted at /models/cache) and checks every file against its
checksum; later starts reuse it, together with the compile caches kept beside it.

The one thing worth doing from the UI is the pull: these images are tens of gigabytes, so a
`docker pull` started from the deploy form would sit there for an hour with nothing to look at.
pull() runs it in a thread and keeps the layer progress for the panel to poll.
"""
import logging
import re
import shutil
import threading

import docker as docker_sdk

from backend import config as cfg

log = logging.getLogger(__name__)

# The images this stack knows about, newest first. "args" is what the deploy panel suggests, and
# "model" the id the image's own OpenAI server answers to (llama-swap rewrites requests to it).
# Sizes are the published figures: the image itself, then the weight set its first start fetches.
CATALOGUE = [
    {
        "tag": "qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3",
        "label": "Qwen4-35B-A3B (4-bit, W4A8)",
        "model": "qwen4",
        "args": "--weights 4bit",
        "image_gb": 42,
        "weights_gb": 44.6,
        "notes": "262,144 tokens of context per request. --weights 3bit is 41.2 GB and reaches 499,712.",
    },
    {
        "tag": "minicpm5-2b-w4a16-rdna4-v1.0.0",
        "label": "MiniCPM5-2B (AWQ W4A16)",
        "model": "minicpm5-2b",
        "args": "",
        "image_gb": 12,
        "weights_gb": 0,
        "notes": "Small: the quickest way to check the backend end to end. Serves on 8036, not 8000.",
        "port": 8036,
    },
]

IMAGE_RE = re.compile(r"^[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9._-]+)?(?:@sha256:[a-f0-9]{64})?$")
# Entrypoint options are tokens of a `sh -c` string in llama-swap's config: keep them boring.
FLAG_RE = re.compile(r"^--?[A-Za-z0-9][A-Za-z0-9-]*$")
VALUE_RE = re.compile(r"^[A-Za-z0-9_./:=,+@-]+$")
# These the entry sets itself; a config that passed them too would fight it.
RESERVED_FLAGS = {"--weights-dir", "--port", "--host", "--listen"}

_job = {"running": False, "image": None, "status": "", "layers": {}, "error": None, "done": False}
_lock = threading.Lock()


def enabled() -> bool:
    return bool(cfg.PAITON_CACHE_HOST)


def _client():
    return docker_sdk.from_env()


def catalogue_entry(image: str) -> dict:
    """The CATALOGUE entry an image reference matches, or {} for one typed in by hand."""
    tag = image.rsplit(":", 1)[-1]
    return next((e for e in CATALOGUE if e["tag"] == tag), {})


def image_port(image: str) -> int:
    """The port the image's server listens on inside its container."""
    return int(catalogue_entry(image).get("port") or cfg.PAITON_PORT)


def image_model_name(image: str) -> str:
    """The model id the image's OpenAI server answers to."""
    return catalogue_entry(image).get("model") or cfg.PAITON_MODEL_NAME


def validate_image(image: str) -> str:
    image = (image or "").strip() or cfg.PAITON_IMAGE
    if not IMAGE_RE.match(image):
        raise ValueError(f"'{image}' is not an image reference this stack will run.")
    return image


def validate_args(args: str) -> list:
    """Split the entrypoint options and refuse anything that is not a plain flag or value."""
    tokens = (args or "").split()
    out = []
    for token in tokens:
        if token.startswith("-"):
            if not FLAG_RE.match(token):
                raise ValueError(f"'{token}' is not an option name Paiton would take.")
            if token in RESERVED_FLAGS:
                raise ValueError(f"{token} is set by the manager; leave it out.")
        elif not VALUE_RE.match(token):
            raise ValueError(f"'{token}': option values may only use letters, digits and _./:=,+@-")
        out.append(token)
    return out


def local_images() -> set:
    """The paiton image references already pulled on this host."""
    try:
        tags = set()
        for image in _client().images.list():
            for tag in image.tags:
                if "paiton" in tag:
                    tags.add(tag)
        return tags
    except Exception as e:
        log.error(f"Listing local Paiton images failed: {e}")
        return set()


def catalogue() -> list:
    """CATALOGUE with each entry's full reference and whether it is pulled already."""
    repo = cfg.PAITON_IMAGE.split(":")[0]
    here = local_images()
    out = []
    for entry in CATALOGUE:
        ref = f"{repo}:{entry['tag']}"
        out.append({**entry, "image": ref, "pulled": ref in here})
    return out


def free_bytes() -> int:
    try:
        return shutil.disk_usage(cfg.MODELS_ROOT).free
    except Exception:
        return 0


def status() -> dict:
    with _lock:
        job = dict(_job)
    job["layers"] = len(job.get("layers") or {})
    return {
        "enabled": enabled(),
        "cache": cfg.PAITON_CACHE_HOST,
        "default_image": cfg.PAITON_IMAGE,
        "default_args": cfg.PAITON_ARGS,
        "gpu": cfg.PAITON_GPU,
        "free_bytes": free_bytes(),
        "images": catalogue(),
        "job": job,
        "prepare": prepare_status(),
    }


def _pull(image: str) -> None:
    repo, _, tag = image.partition(":")
    try:
        for line in _client().api.pull(repo, tag=tag or "latest", stream=True, decode=True):
            if line.get("error"):
                raise RuntimeError(line["error"])
            layer, text = line.get("id"), line.get("status", "")
            with _lock:
                if layer:
                    _job["layers"][layer] = text
                _job["status"] = f"{text}{f' [{layer}]' if layer else ''}"
        with _lock:
            _job.update(running=False, done=True, status=f"Pulled {image}.")
        log.info(f"Pulled Paiton image {image}.")
    except Exception as e:
        log.error(f"Pulling {image} failed: {e}")
        with _lock:
            _job.update(running=False, done=True, error=str(e), status=f"Pull failed: {e}")


PREPARE_NAME = "paiton-prepare"


def prepare_container(client):
    try:
        return client.containers.get(PREPARE_NAME)
    except docker_sdk.errors.NotFound:
        return None


def prepare_status(tail: int = 40) -> dict:
    """The last (or running) prepare run: state, exit code and the end of its log."""
    try:
        box = prepare_container(_client())
    except Exception as e:
        return {"exists": False, "running": False, "error": str(e)}
    if box is None:
        return {"exists": False, "running": False}
    state = box.attrs.get("State", {})
    return {
        "exists": True,
        "running": state.get("Running", False),
        "exit_code": None if state.get("Running") else state.get("ExitCode"),
        "started_at": state.get("StartedAt"),
        "finished_at": None if state.get("Running") else state.get("FinishedAt"),
        "log": box.logs(tail=tail).decode(errors="replace").splitlines(),
    }


def prepare(image: str, args: str = "") -> dict:
    """Download and checksum an image's weight set into the cache, without serving it.

    The images fetch their weights on first start -- 44.6 GB for Qwen4-35B-A3B at 4-bit -- and a
    llama-swap health check should not have to sit through that. `--download-only` does the
    download and the checksums and exits, so the first real request starts an engine that only
    has to load. It needs no GPU, so it can run while another model holds the card.
   
    It is given the manager's HF token: the weights come from the Hub, and anonymous downloads
    are rate-limited.
    """
    image = validate_image(image)
    tokens = validate_args(args)
    client = _client()
    old = prepare_container(client)
    if old is not None:
        old.reload()
        if old.status == "running":
            raise RuntimeError("A Paiton prepare run is still going; wait for it to finish.")
        old.remove()
    volumes = {cfg.PAITON_CACHE_HOST: {"bind": "/models/cache", "mode": "rw"}}
    if cfg.PAITON_WEIGHTS_HOST:
        volumes[cfg.PAITON_WEIGHTS_HOST] = {"bind": "/weights", "mode": "ro"}
        tokens = ["--weights-dir", "/weights"] + tokens
    client.containers.run(
        image, [*tokens, "--download-only"], name=PREPARE_NAME, detach=True, volumes=volumes,
        # Anonymous Hub downloads are rate-limited, and this one is ~180 files. The token is
        # handed to the container's environment, never into a command written to disk.
        environment={"HF_TOKEN": cfg.PAITON_HF_TOKEN} if cfg.PAITON_HF_TOKEN else None,
    )
    log.info(f"Preparing {image} ({' '.join(tokens)}): downloading its weights into the cache.")
    return {"status": f"Downloading the weights of {image} into the cache.", "image": image}


def pull(image: str) -> dict:
    """Start `docker pull` in the background. One at a time: these are 12 to 42 GB."""
    image = validate_image(image)
    with _lock:
        if _job["running"]:
            raise RuntimeError(f"A pull of {_job['image']} is still running.")
        _job.update(running=True, image=image, status="starting", layers={}, error=None, done=False)
    threading.Thread(target=_pull, args=(image,), daemon=True).start()
    return {"status": f"Pulling {image} in the background.", "image": image}
