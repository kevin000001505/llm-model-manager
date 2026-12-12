import asyncio
import json
import logging
import os
import re
import shutil

from fastapi import BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect

from backend import config as cfg
from backend.cache import scan_cache, prune_unreferenced_revisions
from backend.config import (
    BACKEND_LLAMA, BACKEND_PAITON, BACKEND_RADIANCE, BACKEND_STRATA, BACKENDS, CPU_DEFAULT_KINDS,
    GPU_ALL, GPU_CPU, KIND_CHAT, KINDS, QUANT_REGEX, RADIANCE_EXT, SOURCE_LOCAL,
)
from backend.hf_hub import get_branches, get_commits, normalize_repo, pre_flight_size, resolve_sha
from backend.models import (
    LocalRadSetup, ModelSetup, PaitonImageReq, PaitonSetup, PowerLimitReq, RadConvertReq,
    RevisionDeleteReq, StrataApply, StrataSetup,
)
from backend.state import format_bytes, iter_configs, load_state, save_state
from backend.sync import SAFE_ARG, radiance_config, sync_system
from backend.websocket import manager

log = logging.getLogger(__name__)


# --- WebSocket ---
async def websocket_endpoint(websocket: WebSocket) -> None:
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket)


# --- API: Quants ---
async def get_quants(repo: str):
    from huggingface_hub import HfApi
    try:
        api = HfApi(token=None)
        log.info(f"Scanning repo '{repo}' for quant files...")
        info = api.model_info(repo, files_metadata=True)
        quants_dict = {}
        mmproj_dict = {}
        rads = []

        for f in info.siblings:
            if f.rfilename.endswith(RADIANCE_EXT):
                rads.append({"name": f.rfilename, "size_str": format_bytes(f.size or 0), "raw": f.size or 0})
                continue
            if not f.rfilename.endswith(".gguf"):
                continue
            match = re.search(QUANT_REGEX, f.rfilename, re.IGNORECASE)
            if not match:
                continue
            q_name = match.group(1).upper()
            q_size = f.size or 0
            if "mmproj" in f.rfilename.lower():
                mmproj_dict[q_name] = mmproj_dict.get(q_name, 0) + q_size
            else:
                quants_dict[q_name] = quants_dict.get(q_name, 0) + q_size

        quants_list = [{"name": q, "size_str": format_bytes(s), "raw": s} for q, s in quants_dict.items()]
        quants_list.sort(key=lambda x: x["raw"], reverse=True)
        mmproj_list = [{"name": q, "size_str": format_bytes(s), "raw": s} for q, s in mmproj_dict.items()]
        mmproj_list.sort(key=lambda x: x["raw"], reverse=True)

        rads.sort(key=lambda x: x["raw"], reverse=True)

        repo_name = repo.rsplit("/", 1)[-1] if "/" in repo else repo
        return {"quants": quants_list, "mmprojs": mmproj_list, "rads": rads, "repoName": repo_name}
    except Exception as e:
        log.error(f"Failed to fetch quants for {repo}: {e}")
        raise HTTPException(status_code=400, detail=str(e))


# --- API: Commits ---
async def api_get_commits(repo: str, revision: str = "main"):
    log.info(f"Fetching commits for repo: {repo}, revision: {revision}")
    try:
        state = load_state()
        pinned_shas = {
            d["revision"]
            for _, d in iter_configs(state)
            if d.get("repo") == repo and d.get("revision")
        }
        commits = get_commits(repo, revision=revision)
        for c in commits:
            c["pinned"] = c["sha"] in pinned_shas
        log.info(f"Got {len(commits)} commits for {repo}")
        return {"commits": commits}
    except Exception as e:
        log.error(f"Failed to fetch commits for {repo}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))


# --- API: Branches ---
async def api_get_branches(repo: str):
    log.info(f"Fetching branches for repo: {repo}")
    try:
        branches = get_branches(repo)
        log.info(f"Got {len(branches)} branches for {repo}")
        return {"branches": branches}
    except Exception as e:
        log.error(f"Failed to fetch branches for {repo}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))


# --- API: Local Models ---
async def get_local_models():
    cache = scan_cache()
    if cache is None:
        return {"models": []}

    state = load_state()
    used_by = {}
    for name, data in iter_configs(state):
        key = (data.get("repo"), data.get("revision"))
        if None in key:
            continue
        used_by.setdefault(key, []).append(name)

    models = []
    for repo in sorted(cache.repos, key=lambda r: r.repo_id):
        revisions = []
        for rev in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True):
            files = []
            for cf in sorted(rev.files, key=lambda f: f.file_name):
                is_rad = cf.file_name.endswith(RADIANCE_EXT)
                if not is_rad and not cf.file_name.endswith(".gguf"):
                    continue
                match = None if is_rad else re.search(QUANT_REGEX, cf.file_name, re.IGNORECASE)
                files.append({
                    "name": cf.file_name,
                    "size_str": format_bytes(cf.size_on_disk),
                    "quant": "RAD" if is_rad else (match.group(1).upper() if match else None),
                    "is_mmproj": "mmproj" in cf.file_name.lower(),
                })
            if not files:
                continue
            revisions.append({
                "sha": rev.commit_hash,
                "short_sha": rev.commit_hash[:12],
                "size_str": format_bytes(rev.size_on_disk),
                "last_modified": rev.last_modified,
                "refs": sorted(rev.refs),
                "files": files,
                "used_by": used_by.get((repo.repo_id, rev.commit_hash), []),
            })
        if not revisions:
            continue
        models.append({
            "repo": repo.repo_id,
            "size_str": format_bytes(repo.size_on_disk),
            "revisions": revisions,
        })
    return {"models": models}


# --- API: GPUs ---
async def get_gpus():
    """The GPUs a config can be placed on, the kinds it can be, which backends are available, and
    the backend and GPU the deploy form starts on.

    "engine" is the box's main backend (DEFAULT_BACKEND), which may be one the deploy form cannot
    make -- paiton and strata configs come from their own panels -- so "defaults.backend" stays
    whatever that form can actually start."""
    radiance_on = bool(cfg.MODELS_HOST)
    backend = cfg.DEFAULT_FORM_BACKEND if cfg.DEFAULT_FORM_BACKEND in BACKENDS else BACKEND_LLAMA
    if backend == BACKEND_RADIANCE and not radiance_on:
        backend = BACKEND_LLAMA
    gpu = next((g for g in (cfg.DEFAULT_GPU, cfg.RADIANCE_GPU) if g in cfg.GPUS), GPU_ALL)
    return {
        "defaults": {"backend": backend, "gpu": gpu, "engine": cfg.DEFAULT_BACKEND},
        "gpus": [{"name": name, "device": device} for name, device in cfg.GPUS.items()],
        "cpu": GPU_CPU,
        # The placement each kind defaults to. The form applies it; the user can still change it.
        "kinds": [{"name": k, "gpu": GPU_CPU if k in CPU_DEFAULT_KINDS else GPU_ALL} for k in KINDS],
        "radiance": {
            "enabled": bool(cfg.MODELS_HOST),
            "gpu": cfg.RADIANCE_GPU if cfg.RADIANCE_GPU in cfg.GPUS else GPU_ALL,
        },
        "strata": {
            "enabled": bool(cfg.STRATA_DATA_HOST),
            "gpu": cfg.STRATA_GPU if cfg.STRATA_GPU in cfg.GPUS else GPU_ALL,
        },
        "paiton": {
            "enabled": bool(cfg.PAITON_CACHE_HOST),
            "gpu": cfg.PAITON_GPU if cfg.PAITON_GPU in cfg.GPUS else GPU_ALL,
        },
    }


# --- API: Paiton ---
def _paiton_on():
    from backend import paiton
    if not paiton.enabled():
        raise HTTPException(
            status_code=400,
            detail="paiton backend is off: set PAITON_CACHE_HOST (add docker-compose.paiton.yml).",
        )
    return paiton


async def paiton_status():
    """The image catalogue with what is pulled, the running pull, and the last prepare run."""
    from backend import paiton
    if not paiton.enabled():
        return {"enabled": False, "images": [], "job": {"running": False},
                "prepare": {"exists": False, "running": False}}
    return await asyncio.to_thread(paiton.status)


async def paiton_pull(req: PaitonImageReq):
    paiton = _paiton_on()
    try:
        return await asyncio.to_thread(paiton.pull, req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


async def paiton_prepare(req: PaitonImageReq):
    """Download an image's weight set into the cache now, so serving it later only has to load."""
    paiton = _paiton_on()
    try:
        return await asyncio.to_thread(paiton.prepare, req.image, req.args)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        log.error(f"Starting the Paiton prepare run failed: {e}")
        raise HTTPException(status_code=500, detail=f"Starting the prepare run failed: {e}")


async def setup_paiton(req: PaitonSetup):
    """Register a Paiton image as a llama-swap model. Nothing is downloaded here: the image holds
    the engine, and its own first start (or the Prepare button) fetches the weights."""
    paiton = _paiton_on()
    name = req.name.strip()
    if not name or not SAFE_ARG.match(name):
        raise HTTPException(status_code=400, detail="paiton config names may only use letters, digits and _./:=,+@-.")
    try:
        image = paiton.validate_image(req.image)
        paiton.validate_args(req.args)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    served = req.model.strip() or paiton.image_model_name(image)
    if not SAFE_ARG.match(served):
        raise HTTPException(status_code=400, detail="the image's model id may only use letters, digits and _./:=,+@-.")
    state = load_state()
    original = req.original_name.strip()
    existing = state.get(name)
    if existing and existing.get("backend") != BACKEND_PAITON:
        raise HTTPException(status_code=409, detail=f"A {existing.get('backend') or 'llama'} config named '{name}' exists already.")
    if original and original != name and original in state:
        del state[original]
    params = {"image": image, "args": req.args.strip(), "model": served}
    try:
        from backend.sync import paiton_entry
        paiton_entry(name, params)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    state[name] = {
        "repo": "", "revision": "", "mmproj": "",
        "quant": req.label.strip() or paiton.catalogue_entry(image).get("label") or image.rsplit(":", 1)[-1],
        "params": params, "status": "ready", "backend": BACKEND_PAITON, "kind": KIND_CHAT,
        "gpu": cfg.PAITON_GPU if cfg.PAITON_GPU in cfg.GPUS else GPU_ALL,
    }
    save_state(state)
    sync_system(state)
    pulled = any(e["image"] == image and e["pulled"] for e in paiton.catalogue())
    hint = "" if pulled else " The image is not pulled yet: pull it before the first request."
    return {"status": f"Serving {image} as '{name}'.{hint}"}


# --- API: Strata ---
async def setup_strata(req: StrataSetup):
    """Register a Strata preset as a llama-swap model. Strata downloads and prepares its model
    itself (stacks/strata/prepare.sh), so nothing is downloaded here."""
    if not cfg.STRATA_DATA_HOST:
        raise HTTPException(status_code=400, detail="strata backend is off: set STRATA_DATA_HOST (add docker-compose.strata.yml).")
    name, preset = req.name.strip(), req.preset.strip()
    if not SAFE_ARG.match(name) or not SAFE_ARG.match(preset):
        raise HTTPException(status_code=400, detail="strata names and presets may only use letters, digits and _./:=,+@-.")
    state = load_state()
    existing = state.get(name)
    if existing and existing.get("backend") != BACKEND_STRATA:
        raise HTTPException(status_code=409, detail=f"A {existing.get('backend') or 'llama'} config named '{name}' exists already.")
    state[name] = {
        "repo": "", "quant": req.label.strip() or preset, "mmproj": "", "revision": "",
        "params": {"preset": preset}, "status": "ready", "backend": BACKEND_STRATA,
        "gpu": cfg.STRATA_GPU if cfg.STRATA_GPU in cfg.GPUS else GPU_ALL,
    }
    save_state(state)
    sync_system(state)
    return {"status": f"Strata preset '{preset}' served as '{name}'."}


async def strata_presets():
    """The saved Strata presets and their choices, plus the last apply / prepare run."""
    from backend import strata
    if not strata.enabled():
        return {"enabled": False, "presets": [], "job": {"exists": False, "running": False}}
    try:
        presets = await asyncio.to_thread(strata.list_presets)
        job = await asyncio.to_thread(strata.job_status)
    except Exception as e:
        log.error(f"Reading Strata presets failed: {e}")
        raise HTTPException(status_code=500, detail=f"Reading Strata presets failed: {e}")
    return {"enabled": True, "presets": presets, "job": job}


async def strata_job():
    from backend import strata
    if not strata.enabled():
        return {"exists": False, "running": False}
    return await asyncio.to_thread(strata.job_status)


async def strata_apply(req: StrataApply):
    from backend import strata
    if not strata.enabled():
        raise HTTPException(status_code=400, detail="strata backend is off: set STRATA_DATA_HOST (add docker-compose.strata.yml).")
    settings = req.model_dump(exclude={"preset"})
    try:
        strata.launch_args(req.preset, settings)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        return await asyncio.to_thread(strata.apply, req.preset, settings)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        log.error(f"Starting the Strata apply run failed: {e}")
        raise HTTPException(status_code=500, detail=f"Starting the Strata apply run failed: {e}")


# --- API: local .rad files and the 4-bit convert job ---
def _radiance_on():
    from backend import radconvert
    if not radconvert.enabled():
        raise HTTPException(status_code=400, detail="radiance backend is off: set MODELS_HOST (the host path of /models).")
    return radconvert


async def radiance_local():
    """The .rad files under /models/rad and the convert job."""
    from backend import radconvert
    if not radconvert.enabled():
        return {"enabled": False, "dir": cfg.RADIANCE_LOCAL_DIR, "files": [], "job": {"exists": False}}
    files = await asyncio.to_thread(radconvert.list_local)
    job = await asyncio.to_thread(radconvert.status)
    return {"enabled": True, "dir": cfg.RADIANCE_LOCAL_DIR, "files": files, "job": job}


async def setup_local_rad(req: LocalRadSetup):
    """Serve a local .rad file with the radiance backend (no download)."""
    radconvert = _radiance_on()
    name = req.name.strip()
    if not name or not SAFE_ARG.match(name):
        raise HTTPException(status_code=400, detail="radiance config names may only use letters, digits and _./:=,+@-.")
    try:
        path = radconvert.resolve_local(req.path)
        params = json.loads(req.parameters) if req.parameters.strip() else {}
        radiance_config(name, params)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    state = load_state()
    existing = state.get(name)
    original = req.original_name.strip()
    if existing and original != name and not (existing.get("backend") == BACKEND_RADIANCE and existing.get("source") == SOURCE_LOCAL):
        raise HTTPException(status_code=409, detail=f"A config named '{name}' exists already.")
    if original and original != name and original in state:
        del state[original]
    state[name] = {
        "repo": "", "revision": "", "quant": os.path.relpath(path, cfg.MODELS_ROOT), "mmproj": "",
        "params": params, "status": "ready", "backend": BACKEND_RADIANCE, "source": SOURCE_LOCAL,
        "gpu": cfg.RADIANCE_GPU if cfg.RADIANCE_GPU in cfg.GPUS else GPU_ALL,
    }
    save_state(state)
    prune_unreferenced_revisions(state)
    sync_system(state)
    return {"status": f"Serving {state[name]['quant']} as '{name}'."}


async def radiance_recipes():
    radconvert = _radiance_on()
    try:
        recipes = await asyncio.to_thread(radconvert.list_recipes)
    except Exception as e:
        log.error(f"Listing radiance recipes failed: {e}")
        raise HTTPException(status_code=500, detail=f"Listing the image's recipes failed: {e}")
    return {"recipes": recipes}


async def start_convert(req: RadConvertReq):
    radconvert = _radiance_on()
    try:
        job = await asyncio.to_thread(radconvert.start, req.source, req.name, req.method)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return {"status": f"Converting {job['source']} to {job['output']}.", "job": job}


async def convert_job():
    radconvert = _radiance_on()
    return await asyncio.to_thread(radconvert.status)


async def cancel_convert():
    radconvert = _radiance_on()
    try:
        return await asyncio.to_thread(radconvert.cancel)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


# --- API: GPU power limits ---
async def get_power():
    from backend import power
    return power.status()


async def set_power(req: PowerLimitReq):
    from backend import power
    try:
        gpu = power.set_limit(req.gpu, req.watts)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except OSError as e:
        log.error(f"Writing power limit for {req.gpu} failed: {e}")
        raise HTTPException(status_code=500, detail=f"sysfs write failed: {e}")
    return {"status": f"{req.gpu} power limit set to {gpu['cap_w']} W", "gpu": gpu}


def validate_placement(req: ModelSetup) -> None:
    """Normalise req.backend/req.gpu/req.kind, raising 400 on a combination that can't be served."""
    if req.backend not in BACKENDS:
        raise HTTPException(status_code=400, detail=f"Unknown backend '{req.backend}' (expected one of {', '.join(BACKENDS)}).")
    if req.kind not in KINDS:
        raise HTTPException(status_code=400, detail=f"Unknown kind '{req.kind}' (expected one of {', '.join(KINDS)}).")
    if req.backend == BACKEND_RADIANCE:
        if not cfg.MODELS_HOST:
            raise HTTPException(status_code=400, detail="radiance backend is off: set MODELS_HOST (the host path of /models).")
        if not req.quant.endswith(RADIANCE_EXT):
            raise HTTPException(status_code=400, detail=f"radiance serves {RADIANCE_EXT} containers; '{req.quant}' is not one.")
        if not SAFE_ARG.match(req.symlink_name):
            raise HTTPException(status_code=400, detail="radiance config names may only use letters, digits and _./:=,+@-.")
        req.mmproj = ""
        # radiance serves chat models on its own card; it has no embedding or rerank endpoint.
        req.kind = KIND_CHAT
        req.gpu = cfg.RADIANCE_GPU if cfg.RADIANCE_GPU in cfg.GPUS else GPU_ALL
        return
    if req.quant.endswith(RADIANCE_EXT):
        raise HTTPException(status_code=400, detail=f"llama.cpp serves GGUF files; pick the radiance backend for {RADIANCE_EXT}.")
    # GPU_CPU needs no card, so it is valid even with GPUS unset.
    if req.gpu not in (GPU_ALL, GPU_CPU) and req.gpu not in cfg.GPUS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown GPU '{req.gpu}' (configured: {', '.join(cfg.GPUS) or 'none'}; '{GPU_CPU}' and '{GPU_ALL}' are always available).",
        )


# --- API: Delete Revision ---
async def delete_revision(req: RevisionDeleteReq):
    state = load_state()
    blockers = [
        name for name, data in iter_configs(state)
        if data.get("repo") == req.repo and data.get("revision") == req.revision
    ]
    if blockers:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Revision is pinned by existing configs. Delete them first.",
                "used_by": blockers,
                "repo": req.repo,
                "revision": req.revision,
            },
        )

    cache = scan_cache()
    if cache is None:
        raise HTTPException(status_code=404, detail="Cache is empty.")

    known = any(
        rev.commit_hash == req.revision
        for repo in cache.repos for rev in repo.revisions
        if repo.repo_id == req.repo
    )
    if not known:
        raise HTTPException(status_code=404, detail="Revision not found in cache.")

    try:
        cache.delete_revisions(req.revision).execute()
    except Exception as e:
        log.error(f"delete_revisions failed: {e}")
        raise HTTPException(status_code=500, detail=f"Deletion failed: {e}")

    sync_system(state)
    return {"status": "Deleted"}


# --- API: Setup Model ---
async def setup_model(req: ModelSetup, background_tasks: BackgroundTasks):
    from backend.download import process_model

    req.hf_repo = normalize_repo(req.hf_repo)
    req.symlink_name = req.symlink_name.strip().replace("/", "-")
    req.quant = req.quant.strip()
    # An empty quant downloads every GGUF in the repo, and an empty name makes a config that
    # DELETE /api/configs/{name} can't reach, which pins its revision for good.
    if not req.symlink_name:
        raise HTTPException(status_code=400, detail="Config name (symlink name) is required.")
    if not req.quant:
        raise HTTPException(status_code=400, detail="Pick a quant (or .rad file) to download.")
    if req.original_name:
        req.original_name = req.original_name.replace("/", "-")
    log.info(f"Setup {req.symlink_name} ({req.quant}, rev={req.revision[:12] if req.revision != 'latest' else 'latest'})")

    try:
        params_dict = json.loads(req.parameters) if req.parameters.strip() else {}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")

    validate_placement(req)
    if req.backend == BACKEND_RADIANCE:
        try:
            radiance_config(req.symlink_name, params_dict)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

    try:
        ref = "main" if req.revision == "latest" else req.revision
        resolved_sha = resolve_sha(req.hf_repo, ref)
    except Exception as e:
        log.error(f"Could not resolve revision '{req.revision}' for {req.hf_repo}: {e}")
        raise HTTPException(status_code=400, detail=f"Invalid repo/revision: {e}")
    req.revision = resolved_sha

    state = load_state()
    if req.original_name and req.original_name != req.symlink_name and req.original_name in state:
        del state[req.original_name]

    existing = state.get(req.symlink_name) or {}
    needs_download = (
        not existing
        or existing.get("repo") != req.hf_repo
        or existing.get("quant") != req.quant
        or existing.get("mmproj", "") != req.mmproj
        or existing.get("revision") != resolved_sha
        or existing.get("status") == "missing"
    )

    warning_msg = ""
    if needs_download:
        os.makedirs("/models/.cache", exist_ok=True)
        try:
            model_size = pre_flight_size(req.hf_repo, resolved_sha, req.quant, req.mmproj)
        except Exception as e:
            log.error(f"Pre-flight API check failed: {e}")
            raise HTTPException(status_code=400, detail=f"API Error: {e}")

        total, used, free = shutil.disk_usage("/models/.cache")
        if model_size > free:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient Storage. Model requires {format_bytes(model_size)}, but only {format_bytes(free)} is available.",
            )
        if (used + model_size) / total > 0.8:
            warning_msg = " (Warning: This will push disk usage above 80%)"

    state[req.symlink_name] = {
        "repo": req.hf_repo,
        "quant": req.quant,
        "mmproj": req.mmproj,
        "params": params_dict,
        "status": "downloading" if needs_download else "ready",
        "revision": resolved_sha,
        "backend": req.backend,
        "gpu": req.gpu,
        "kind": req.kind,
    }
    save_state(state)

    if needs_download:
        background_tasks.add_task(process_model, req)
        return {"status": f"Provisioning started.{warning_msg}"}
    else:
        sync_system(state)
        return {"status": "Config updated!"}


# --- API: Delete Config ---
async def delete_config(symlink_name: str):
    log.info(f"Deleting config {symlink_name}")
    state = load_state()
    if symlink_name in state:
        del state[symlink_name]
        save_state(state)
        prune_unreferenced_revisions(state)
        sync_system(state)
    return {"status": "Config deleted!"}
