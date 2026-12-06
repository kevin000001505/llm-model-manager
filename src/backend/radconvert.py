"""Local .rad files, and the job that converts a checkpoint into a 4-bit one.

A local .rad lives under RADIANCE_LOCAL_DIR (/models/rad) and is served by a radiance config with
"source": "local" (sync.py). The convert job makes one with `rad-convert` from the radiance image,
run as a one-off sibling container (like strata.py's apply run), with /models mounted read-write:

  1. fetch the source: a HF repo id is downloaded (safetensors, configs, tokenizer) to
     RADIANCE_LOCAL_DIR/src/<owner>--<name>; a folder under /models is used as it is;
  2. plan: `rad-convert --plan-only` with each candidate recipe in turn. That runs the architecture
     plugin's declare and checks every planned weight encoding against the kernels the image
     ships, writing nothing, so a form this model's plugin can't serve is refused in seconds
     instead of after an hour of quantising;
  3. convert with the first recipe that planned, in a container named RADIANCE_CONVERT_NAME, to
     <name>.converting.rad, renamed to <name>.rad when rad-convert exits 0.

"auto" (the default) is round-to-nearest 4-bit with no calibration data, which works from any
bf16 checkpoint of an architecture radiance supports. The candidates, in order:

  - w4a8: int4 codes with an f16 scale per 128 columns on the attention and MLP linears, the grid
    the w4a8 kernels read (radiance's qwen3vl, gemma3/4 and museglimmer W4A8 recipes), and int4
    with a bf16 scale per 128 on MoE routed experts (its hy-memory, flint, ling and qwen4exp
    recipes). Norms, routers, embeddings and the lm_head match no rule and stay as shipped;
  - the same with quantization_config.quant_method=compressed-tensors, which selects the plugin
    that serves this grid in some families (gemma4, museglimmer);
  - MoE only: the routed experts at int4 and everything else as shipped, for families whose trunk
    kernels take no int4 (most of a MoE's bytes are its experts).

A stock recipe from the image can be picked instead (model-specific, often better: IQR-V4 etc.);
ones that need calibration Grams ($CALIB) are refused, since this job records none.
"""
import json
import logging
import os
import re
import shutil
import threading
import time

import docker as docker_sdk

from backend import config as cfg
from backend.state import format_bytes

log = logging.getLogger(__name__)

IMAGE_RECIPES = "/opt/radiance/share/radiance/recipes"
# What a conversion reads from a Hub repo (rad-export's list); .bin/.gguf/.pth copies are skipped.
HUB_FILES = ["*.json", "*.safetensors", "*.jinja", "*.model", "*.tiktoken", "*.txt"]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+@-]{0,127}$")
REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
RECIPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*\.recipe$")
SET_RE = re.compile(r"--set\s+(\S+=\S+)")
PART = ".converting.rad"
ACTIVE = ("starting", "downloading", "planning", "converting")
LOG_LINES = 300

# The linears of a decoder block, by radiance's logical names (rad-convert maps checkpoint names
# to these). A model that has some of them only matches those; rank-1 tensors are declined.
DENSE_LINEARS = ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_qg", "attn_gate", "attn_o",
                 "attn_output", "ffn_gate_up", "ffn_gate", "ffn_up", "ffn_down")
MOE_KEYS = ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts")
CT_SET = ["--set", "quantization_config.quant_method=compressed-tensors"]

_lock = threading.Lock()
_thread = None
_cancel = threading.Event()
_recipes_cache = None


def enabled() -> bool:
    return bool(cfg.MODELS_HOST)


def _client():
    return docker_sdk.from_env()


def _volumes() -> dict:
    return {cfg.MODELS_HOST: {"bind": cfg.MODELS_ROOT, "mode": "rw"}}


def _job_file() -> str:
    return os.path.join(cfg.RADIANCE_LOCAL_DIR, ".convert-job.json")


def _rel(path: str) -> str:
    return os.path.relpath(path, cfg.MODELS_ROOT)


# --- Local .rad files ---
def list_local() -> list:
    """Every .rad under RADIANCE_LOCAL_DIR (not the downloaded sources, not a file being written)."""
    out = []
    root = cfg.RADIANCE_LOCAL_DIR
    if not os.path.isdir(root):
        return out
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath == root:
            dirnames[:] = [d for d in dirnames if d != "src"]
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for f in filenames:
            if not f.endswith(cfg.RADIANCE_EXT) or f.endswith(PART) or f.startswith("."):
                continue
            full = os.path.join(dirpath, f)
            size = os.path.getsize(full)
            out.append({"path": _rel(full), "name": f, "size_str": format_bytes(size), "raw": size})
    return sorted(out, key=lambda x: x["path"])


def resolve_local(path: str) -> str:
    """The absolute path of a .rad under RADIANCE_LOCAL_DIR named by `path` (relative to /models, or
    absolute). Raises ValueError for anything else."""
    path = (path or "").strip()
    full = os.path.normpath(path if os.path.isabs(path) else os.path.join(cfg.MODELS_ROOT, path))
    root = os.path.normpath(cfg.RADIANCE_LOCAL_DIR)
    if not full.startswith(root + os.sep) or not full.endswith(cfg.RADIANCE_EXT) or full.endswith(PART):
        raise ValueError(f"pick a .rad file under {root}")
    if not os.path.isfile(full):
        raise ValueError(f"{full} does not exist")
    return full


# --- Recipes ---
def generic_recipe(dense: bool, experts: bool) -> str:
    lines = ["# Generic 4-bit (round to nearest), written by llm-model-manager (radconvert.py)."]
    if experts:
        lines.append("blk.*.ffn_*_exps.*.weight  rtn  codes=i4 group=128 scale=bf16")
    if dense:
        lines += [f"blk.*.{n}.weight  rtn  codes=i4 group=128 scale=f16 rule=search" for n in DENSE_LINEARS]
    return "\n".join(lines) + "\n"


def is_moe(src: str) -> bool:
    """Whether a checkpoint folder's config.json names routed experts (also under text_config)."""
    try:
        with open(os.path.join(src, "config.json")) as f:
            conf = json.load(f)
    except (OSError, ValueError):
        return False
    for c in (conf, conf.get("text_config") or {}, conf.get("language_config") or {}):
        if any(isinstance(c.get(k), int) and c.get(k) > 1 for k in MOE_KEYS):
            return True
    return False


def auto_candidates(src: str) -> list:
    """(label, recipe text, extra rad-convert args), tried in order by the plan step."""
    full = generic_recipe(dense=True, experts=True)
    cands = [("w4a8: int4 attention/MLP and experts", full, []),
             ("w4a8 (compressed-tensors plugin)", full, CT_SET)]
    if is_moe(src):
        cands.append(("int4 experts, rest as shipped", generic_recipe(dense=False, experts=True), []))
    return cands


def list_recipes() -> list:
    """The stock recipes in the radiance image, and whether each needs calibration Grams."""
    global _recipes_cache
    if _recipes_cache is None:
        script = ('cd ' + IMAGE_RECIPES + ' && for f in *.recipe; do c=0; '
                  'grep -q CALIB "$f" && c=1; echo "$f $c"; done')
        out = _client().containers.run(cfg.RADIANCE_IMAGE, ["-c", script], entrypoint="sh",
                                       remove=True, stdout=True, stderr=False)
        rows = []
        for line in (out.decode() if isinstance(out, bytes) else out).splitlines():
            parts = line.split()
            if len(parts) == 2 and RECIPE_RE.match(parts[0]):
                rows.append({"name": parts[0], "calibration": parts[1] == "1"})
        _recipes_cache = rows
    return _recipes_cache


def stock_candidate(recipe: str) -> tuple:
    """The plan candidate for a stock recipe: its --set keys come from its usage comment."""
    if not RECIPE_RE.match(recipe):
        raise ValueError(f"unknown recipe {recipe!r}")
    text = _client().containers.run(cfg.RADIANCE_IMAGE, [f"{IMAGE_RECIPES}/{recipe}"], entrypoint="cat",
                                    remove=True, stdout=True, stderr=False)
    text = text.decode() if isinstance(text, bytes) else text
    if "CALIB" in text:
        raise ValueError(f"{recipe} reads calibration Grams ($CALIB); this job records none")
    extra = []
    for kv in SET_RE.findall("\n".join(l for l in text.splitlines() if l.startswith("#"))):
        extra += ["--set", kv]
    return (recipe, None, extra)


# --- The job ---
def _load() -> dict:
    try:
        with open(_job_file()) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save(job: dict) -> None:
    os.makedirs(cfg.RADIANCE_LOCAL_DIR, exist_ok=True)
    job["log"] = job.get("log", [])[-LOG_LINES:]
    tmp = _job_file() + ".tmp"
    with open(tmp, "w") as f:
        json.dump(job, f)
    os.replace(tmp, _job_file())


def _say(job: dict, msg: str) -> None:
    log.info(f"[convert {job.get('name')}] {msg}")
    job.setdefault("log", []).extend(msg.splitlines() or [""])
    _save(job)


def _set_phase(job: dict, phase: str, msg: str = "") -> None:
    job["phase"] = phase
    if phase not in ACTIVE:
        job["finished_at"] = time.time()
    if msg:
        _say(job, msg)
    else:
        _save(job)


def out_paths(name: str) -> tuple:
    final = os.path.join(cfg.RADIANCE_LOCAL_DIR, f"{name}{cfg.RADIANCE_EXT}")
    return final, os.path.join(cfg.RADIANCE_LOCAL_DIR, f"{name}{PART}")


def start(source: str, name: str, method: str = "auto", background: bool = True) -> dict:
    """Validate and start a convert job. Raises ValueError (bad input) or RuntimeError (busy)."""
    global _thread
    source, name, method = (source or "").strip(), (name or "").strip(), (method or "auto").strip()
    if name.endswith(cfg.RADIANCE_EXT):
        name = name[: -len(cfg.RADIANCE_EXT)]
    if not NAME_RE.match(name):
        raise ValueError("output names may only use letters, digits and _.+@-")
    if method != "auto" and not RECIPE_RE.match(method):
        raise ValueError(f"method must be auto or a stock recipe file name, not {method!r}")
    if source.startswith("/"):
        src = os.path.normpath(source)
        if not src.startswith(cfg.MODELS_ROOT + os.sep) or not os.path.isdir(src):
            raise ValueError(f"{source} is not a checkpoint folder under {cfg.MODELS_ROOT}")
    else:
        from backend.hf_hub import normalize_repo
        source = normalize_repo(source)  # a pasted https://huggingface.co/owner/name link
    if not source.startswith("/") and not REPO_RE.match(source):
        raise ValueError("source must be a HF repo id (owner/name) or a folder under /models")
    final, _ = out_paths(name)
    if os.path.exists(final):
        raise ValueError(f"{_rel(final)} exists already: pick another name or delete it")
    with _lock:
        if _load().get("phase") in ACTIVE:
            raise RuntimeError("A convert job is still running; wait for it or cancel it.")
        _cancel.clear()
        job = {"name": name, "source": source, "method": method, "phase": "starting", "log": [],
               "started_at": time.time(), "finished_at": None, "output": _rel(final), "recipe": None}
        _save(job)
        if background:
            _thread = threading.Thread(target=run, args=(job,), daemon=True)
            _thread.start()
    return job


def run(job: dict) -> None:
    try:
        src = fetch_source(job)
        if _cancelled(job):
            return
        cand = plan(job, src)
        if _cancelled(job):
            return
        convert(job, src, cand)
    except Exception as e:
        log.exception("convert job failed")
        job["error"] = str(e)
        _set_phase(job, "error", f"error: {e}")


def _cancelled(job: dict) -> bool:
    if _cancel.is_set():
        _set_phase(job, "cancelled", "cancelled.")
        return True
    return False


def fetch_source(job: dict) -> str:
    source = job["source"]
    if source.startswith("/"):
        _say(job, f"source: the checkpoint folder {source}")
        return source
    from huggingface_hub import HfApi, snapshot_download
    token = os.environ.get("HF_TOKEN") or None
    dest = os.path.join(cfg.RADIANCE_LOCAL_DIR, "src", source.replace("/", "--"))
    _set_phase(job, "downloading", f"downloading {source} to {dest} ...")
    info = HfApi(token=token).model_info(source, files_metadata=True)
    names = [s.rfilename for s in info.siblings]
    if not any(n.endswith(".safetensors") for n in names):
        raise RuntimeError(f"{source} has no .safetensors weights: point it at the bf16 release")
    need = sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors"))
    os.makedirs(dest, exist_ok=True)
    free = shutil.disk_usage(dest).free
    # The source, plus a 4-bit output of about a third of it, plus room to spare.
    if need * 1.4 > free:
        raise RuntimeError(f"needs about {format_bytes(int(need * 1.4))} free for the bf16 source and the "
                           f"output, {format_bytes(free)} is free")
    snapshot_download(source, local_dir=dest, allow_patterns=HUB_FILES, token=token)
    _say(job, f"downloaded {format_bytes(need)} of weights.")
    return dest


def _run_tool(args: list) -> tuple:
    """rad-convert in a one-off container: (ok, output)."""
    try:
        out = _client().containers.run(cfg.RADIANCE_IMAGE, args, entrypoint="rad-convert",
                                       volumes=_volumes(), remove=True, stdout=True, stderr=True)
        return True, out.decode(errors="replace") if isinstance(out, bytes) else str(out)
    except docker_sdk.errors.ContainerError as e:
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else str(e.stderr or e)
        return False, err


def _tail(text: str, n: int = 15) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


def plan(job: dict, src: str) -> tuple:
    """The first candidate `rad-convert --plan-only` accepts: (label, recipe path, extra args)."""
    _set_phase(job, "planning", "checking which 4-bit form this model's kernels serve (--plan-only) ...")
    _, part = out_paths(job["name"])
    if job["method"] == "auto":
        cands = auto_candidates(src)
    else:
        cands = [stock_candidate(job["method"])]
    recipe_dir = os.path.join(cfg.RADIANCE_LOCAL_DIR, ".recipes")
    os.makedirs(recipe_dir, exist_ok=True)
    for i, (label, text, extra) in enumerate(cands):
        if text is None:
            path = f"{IMAGE_RECIPES}/{label}"
        else:
            path = os.path.join(recipe_dir, f"{job['name']}-{i}.recipe")
            with open(path, "w") as f:
                f.write(text)
        ok, out = _run_tool([src, "-o", part, "--recipe", path, *extra, "--plan-only"])
        if ok:
            _say(job, f"plan ok: {label}")
            job["recipe"] = label
            _save(job)
            return label, path, extra
        _say(job, f"plan refused: {label}\n{_tail(out)}")
        if _cancel.is_set():
            break
    raise RuntimeError("no 4-bit form planned for this model: its architecture's kernels refuse "
                       "the generic grids. Pick a stock recipe for its family, or check the plan "
                       "errors above (an unsupported architecture can't be converted at all).")


def convert(job: dict, src: str, cand: tuple) -> None:
    label, path, extra = cand
    _, part = out_paths(job["name"])
    client = _client()
    try:
        old = client.containers.get(cfg.RADIANCE_CONVERT_NAME)
        old.remove(force=True)
    except docker_sdk.errors.NotFound:
        pass
    _set_phase(job, "converting", f"converting with {label} (CPU, can take an hour or more) ...")
    box = client.containers.run(
        cfg.RADIANCE_IMAGE, [src, "-o", part, "--recipe", path, *extra], entrypoint="rad-convert",
        name=cfg.RADIANCE_CONVERT_NAME, detach=True, volumes=_volumes(),
    )
    code = box.wait().get("StatusCode", 1)
    finish(job, code, box.logs(tail=40).decode(errors="replace"))


def finish(job: dict, code: int, logs: str) -> None:
    final, part = out_paths(job["name"])
    if logs:
        job.setdefault("log", []).extend(logs.strip().splitlines())
    if code == 0 and os.path.isfile(part):
        os.replace(part, final)
        _set_phase(job, "done", f"done: {_rel(final)} ({format_bytes(os.path.getsize(final))}).")
        return
    for f in (part, part + ".journal"):
        if os.path.exists(f):
            os.remove(f)
    if _cancel.is_set():
        _set_phase(job, "cancelled", "cancelled.")
    else:
        job["error"] = f"rad-convert exited {code}"
        _set_phase(job, "error", f"error: rad-convert exited {code}.")


def _container():
    try:
        return _client().containers.get(cfg.RADIANCE_CONVERT_NAME)
    except docker_sdk.errors.NotFound:
        return None


def status(tail: int = 40) -> dict:
    """The job, with the running rad-convert's newest lines while it converts."""
    job = _load()
    if not job:
        return {"exists": False, "phase": None, "log": []}
    out = dict(job, exists=True)
    out["log"] = list(job.get("log", []))[-tail:]
    if job.get("phase") == "converting":
        box = _container()
        if box is not None:
            out["log"] = (out["log"] + box.logs(tail=tail).decode(errors="replace").splitlines())[-tail:]
    return out


def cancel() -> dict:
    job = _load()
    if job.get("phase") not in ACTIVE:
        raise RuntimeError("No convert job is running.")
    _cancel.set()
    box = _container()
    if box is not None and job.get("phase") == "converting":
        box.stop(timeout=10)
    elif _thread is None or not _thread.is_alive():
        _set_phase(job, "cancelled", "cancelled.")
    return {"status": "Cancelling the convert job."}


def recover() -> None:
    """At startup: a job the restart cut short is failed, or followed again if it was converting."""
    global _thread
    job = _load()
    phase = job.get("phase")
    if phase not in ACTIVE:
        return
    if phase != "converting":
        job["error"] = "interrupted by a manager restart"
        _set_phase(job, "error", "error: interrupted by a manager restart; start it again.")
        return
    box = _container()
    if box is None:
        job["error"] = "the convert container is gone"
        _set_phase(job, "error", "error: the convert container is gone; start it again.")
        return

    def wait():
        code = box.wait().get("StatusCode", 1)
        finish(job, code, box.logs(tail=40).decode(errors="replace"))

    _thread = threading.Thread(target=wait, daemon=True)
    _thread.start()
