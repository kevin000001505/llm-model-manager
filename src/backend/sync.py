import glob
import json
import logging
import os
import re
import threading

import yaml

import docker as docker_sdk

from backend import config as cfg
from backend.config import (
    BACKEND_LLAMA, BACKEND_PAITON, BACKEND_RADIANCE, BACKEND_STRATA, CACHE_DIR, CONFIG_PATH,
    GPU_ALL, GPU_CPU, LLAMA_SHORT_FLAGS, LLAMA_SWAP_CONTAINER, PAITON_LABEL, QUANT_REGEX,
    RADIANCE_CONFIG_EXT, RADIANCE_EXT, RADIANCE_LABEL, RADIANCE_PORT, SERVED_DIR, SOURCE_LOCAL,
    STRATA_LABEL, STRATA_PORT,
)
from backend.state import iter_configs, load_state, save_state

log = logging.getLogger(__name__)

# llama-swap runs radiance and Strata through a single-quoted `sh -c` string, so only plain tokens
# are allowed in their commands.
SAFE_ARG = re.compile(r"^[A-Za-z0-9_./:=,+@-]+$")


def stop_sibling_containers(client) -> None:
    """radiance, Strata and Paiton containers are llama-swap's siblings, not its children: a
    llama-swap restart would leave them running and holding the card, so stop them first."""
    for label, timeout in ((RADIANCE_LABEL, 60), (STRATA_LABEL, 120), (PAITON_LABEL, 120)):
        for container in client.containers.list(filters={"label": f"{label}=1"}):
            try:
                container.stop(timeout=timeout)
                log.info(f"Stopped sibling container {container.name}.")
            except Exception as e:
                log.error(f"Failed to stop sibling container {container.name}: {e}")


def restart_llama_swap() -> None:
    try:
        client = docker_sdk.from_env()
        stop_sibling_containers(client)
        container = client.containers.get(LLAMA_SWAP_CONTAINER)
        container.restart()
        log.info(f"Restarted {LLAMA_SWAP_CONTAINER} to apply new config.")
    except Exception as e:
        log.error(f"Failed to restart {LLAMA_SWAP_CONTAINER}: {e}")


def gpu_placement(data: dict) -> str:
    """The GPUS name a config runs on, GPU_ALL, or GPU_CPU. Each sibling-container backend always
    runs on its own card (RADIANCE_GPU, STRATA_GPU, PAITON_GPU);
    a name that has since left GPUS falls back to GPU_ALL. GPU_CPU needs no card, so it survives
    whatever GPUS says."""
    if data.get("backend") == BACKEND_RADIANCE:
        gpu = cfg.RADIANCE_GPU or GPU_ALL
    elif data.get("backend") == BACKEND_STRATA:
        gpu = cfg.STRATA_GPU or GPU_ALL
    elif data.get("backend") == BACKEND_PAITON:
        gpu = cfg.PAITON_GPU or GPU_ALL
    else:
        gpu = data.get("gpu") or GPU_ALL
    if gpu not in (GPU_ALL, GPU_CPU) and gpu not in cfg.GPUS:
        log.warning(f"GPU '{gpu}' is not in GPUS {list(cfg.GPUS)}; using all GPUs.")
        return GPU_ALL
    return gpu


def radiance_container_name(name: str) -> str:
    return "radiance-" + re.sub(r"[^A-Za-z0-9_.-]", "-", name)


# radiance.yaml sections that sit at the top level; every other param is a key of the model's entry.
RADIANCE_SECTIONS = ("server", "cards", "memory", "scheduler", "defaults", "groups")
# Params radiance doesn't take: llama-server's RPC server list, and what sync sets for every config.
RADIANCE_RESERVED = ("rpc", "model", "host", "port")


def radiance_config(name: str, params: dict) -> dict:
    """The radiance.yaml (2.x) for a config. radiance 2.x takes no flags but `--config FILE`: it
    rejects the pre-2.0 ones. Flat params become keys of models.<name> (the id llama-swap's requests
    carry); `server`, `memory`, `scheduler`, `defaults`, `groups` and `cards` go to the top level."""
    if not isinstance(params, dict):
        raise ValueError("radiance parameters must be a JSON object")
    doc = {}
    model = {}
    for k, v in params.items():
        if k in RADIANCE_SECTIONS:
            if k != "cards" and not isinstance(v, dict):
                raise ValueError(f"radiance '{k}' must be a JSON object of its keys")
            doc[k] = dict(v) if isinstance(v, dict) else v
        elif k not in RADIANCE_RESERVED:
            model[k] = v
    server = doc.setdefault("server", {})
    for k in ("host", "port"):
        server.pop(k, None)
    server.update({"host": "0.0.0.0", "port": RADIANCE_PORT})
    model["model"] = f"/models/served/{name}{RADIANCE_EXT}"
    doc["models"] = {name: model}
    return doc


def radiance_config_path(name: str) -> str:
    return os.path.join(SERVED_DIR, f"{name}{RADIANCE_CONFIG_EXT}")


def local_rad_path(rel: str) -> str:
    """The absolute path of a local .rad config's file ("quant" is relative to MODELS_ROOT)."""
    return os.path.join(cfg.MODELS_ROOT, rel)


def serve_radiance(name: str, params: dict, rad_path: str):
    """Write the config's radiance.yaml and .rad link and return its llama-swap entry, or None when
    it can't be served (MODELS_HOST unset, or params radiance would not take)."""
    if not cfg.MODELS_HOST:
        log.warning(f"Skipping radiance config {name}: MODELS_HOST is not set.")
        return None
    try:
        entry = radiance_entry(name)
        rad_yaml = radiance_config(name, params)
    except ValueError as e:
        log.error(f"Skipping radiance config {name}: {e}")
        return None
    with open(radiance_config_path(name), "w") as f:
        yaml.safe_dump(rad_yaml, f, sort_keys=False)
    try:
        os.symlink(rad_path, os.path.join(SERVED_DIR, f"{name}{RADIANCE_EXT}"))
    except FileExistsError:
        pass
    return entry


def radiance_entry(name: str) -> dict:
    """llama-swap model entry that runs radiance in its own container on the llama-swap network.
    llama-swap reaches it by container name, and stops it with cmdStop."""
    container = radiance_container_name(name)
    run = [
        "docker", "run", "--rm", "--init", "--name", container,
        "--label", f"{RADIANCE_LABEL}=1", "--network", cfg.LLAMA_NET,
        "--device", "/dev/kfd", "--device", "/dev/dri",
    ]
    for gid in cfg.RADIANCE_GROUPS:
        run.extend(["--group-add", gid])
    run.extend([
        # Docker's default seccomp profile refuses io_uring and the NUMA calls the ROCm runtime makes.
        "--security-opt", "seccomp=unconfined", "--ulimit", "memlock=-1:-1",
        "-v", f"{cfg.MODELS_HOST}:/models:ro", cfg.RADIANCE_IMAGE,
        # sync_system writes this file from params (radiance_config) next to the .rad symlink.
        "--config", f"/models/served/{name}{RADIANCE_CONFIG_EXT}",
    ])
    bad = [a for a in run if not SAFE_ARG.match(a)]
    if bad:
        raise ValueError(f"unsafe characters in radiance command: {bad}")
    inner = " ".join(run)
    return {
        # A container left over from a llama-swap crash would block the name; remove it first.
        "cmd": f"sh -c 'docker rm -f {container} >/dev/null 2>&1; exec {inner} >/proc/1/fd/1 2>&1'",
        "cmdStop": f"docker stop -t 60 {container}",
        "proxy": f"http://{container}:{RADIANCE_PORT}",
        "unloadTimeout": 70,
    }


def strata_container_name(name: str) -> str:
    return "strata-" + re.sub(r"[^A-Za-z0-9_.-]", "-", name)


def strata_entry(name: str, params: dict) -> dict:
    """llama-swap model entry that runs a prepared Strata preset in its own container on the
    llama-swap network. The image's entrypoint starts `strata launch --preset PRESET` and stops the
    engine cleanly on SIGTERM. The preset was saved keyless by prepare.sh (llama-swap cannot add an
    Authorization header); the container publishes no port, so only llama-swap's network reaches it.
    STRATA_ALLOWED_HOSTS=* because llama-swap passes the client's Host header through."""
    preset = str(params.get("preset") or "")
    if not preset:
        raise ValueError("a strata config needs a \"preset\" (the name prepare.sh saved)")
    container = strata_container_name(name)
    run = [
        "docker", "run", "--rm", "--name", container,
        "--label", f"{STRATA_LABEL}=1", "--network", cfg.LLAMA_NET,
        "--device", "/dev/kfd", "--device", "/dev/dri",
    ]
    for gid in cfg.STRATA_GROUPS:
        run.extend(["--group-add", gid])
    run.extend([
        "--security-opt", "seccomp=unconfined", "--ulimit", "memlock=-1:-1", "--shm-size", "2g",
        "-e", f"PRESET={preset}", "-v", f"{cfg.STRATA_DATA_HOST}:/data",
    ])
    bad = [a for a in run + [cfg.STRATA_IMAGE] if not SAFE_ARG.match(a)]
    if bad:
        raise ValueError(f"unsafe characters in strata command: {bad}")
    # The one token SAFE_ARG can't pass: quoted, so the sh -c below doesn't glob it.
    inner = " ".join(run + ['-e "STRATA_ALLOWED_HOSTS=*"', cfg.STRATA_IMAGE])
    # A settings change (strata.apply / prepare.sh) runs the engine in strata-prepare: wait for it
    # rather than fight it for the card.
    wait = 'while [ -n "$(docker ps -q -f name=^strata-prepare$)" ]; do sleep 5; done'
    return {
        # A container left over from a llama-swap crash would block the name; remove it first.
        "cmd": f"sh -c '{wait}; docker rm -f {container} >/dev/null 2>&1; exec {inner} >/proc/1/fd/1 2>&1'",
        # The engine drains and frees the card on SIGTERM; a big model needs more than Docker's 10 s.
        "cmdStop": f"docker stop -t 120 {container}",
        "proxy": f"http://{container}:{STRATA_PORT}",
        "unloadTimeout": 130,
    }


def paiton_container_name(name: str) -> str:
    return "paiton-" + re.sub(r"[^A-Za-z0-9_.-]", "-", name)


def paiton_entry(name: str, params: dict) -> dict:
    """llama-swap model entry that runs a Paiton image in its own container on the llama-swap
    network. The image holds the engine and its gfx1201 kernels; its first start downloads that
    weight set into PAITON_CACHE_HOST (/models/cache) and checksums it, which on a 45 GB set is
    an hour or more, so healthCheckTimeout below has to cover it.

    The image's OpenAI server answers to its own model id ("qwen4"), not to the config name
    llama-swap's requests carry, so the entry rewrites it with useModelName rather than making
    the user name every config after the image.
    """
    from backend import paiton

    image = paiton.validate_image(params.get("image") or cfg.PAITON_IMAGE)
    args = paiton.validate_args(params.get("args") or "")
    port = paiton.image_port(image)
    served = str(params.get("model") or paiton.image_model_name(image))
    container = paiton_container_name(name)
    run = [
        "docker", "run", "--rm", "--init", "--name", container,
        "--label", f"{PAITON_LABEL}=1", "--network", cfg.LLAMA_NET,
        "--device", "/dev/kfd", "--device", "/dev/dri",
    ]
    for gid in cfg.PAITON_GROUPS:
        run.extend(["--group-add", gid])
    run.extend([
        # ElioVP's own launcher runs the image with --ipc host; vLLM's workers need the shared
        # memory, and Docker's default seccomp profile refuses calls the ROCm runtime makes.
        "--ipc", "host", "--security-opt", "seccomp=unconfined", "--ulimit", "memlock=-1:-1",
        # RDNA4: one hardware queue keeps decode in its fast path (about 4x), per Paiton's docs.
        "-e", "GPU_MAX_HW_QUEUES=1",
        "-v", f"{cfg.PAITON_CACHE_HOST}:/models/cache",
    ])
    if cfg.PAITON_WEIGHTS_HOST:
        run.extend(["-v", f"{cfg.PAITON_WEIGHTS_HOST}:/weights:ro"])
        args = ["--weights-dir", "/weights"] + args
    run.append(image)
    run.extend(args)
    bad = [a for a in run if not SAFE_ARG.match(a)]
    if bad:
        raise ValueError(f"unsafe characters in paiton command: {bad}")
    inner = " ".join(run)
    return {
        # A container left over from a llama-swap crash would block the name; remove it first.
        "cmd": f"sh -c 'docker rm -f {container} >/dev/null 2>&1; exec {inner} >/proc/1/fd/1 2>&1'",
        # vLLM drains its workers on SIGTERM; a 35B on one card needs more than Docker's 10 s.
        "cmdStop": f"docker stop -t 120 {container}",
        "proxy": f"http://{container}:{port}",
        "useModelName": served,
        "unloadTimeout": 130,
    }


def matrix_routing(placements: dict):
    """llama-swap matrix routing for placement: models on different GPUs run together, a new model
    on a busy GPU swaps out the one there, and a GPU_ALL model runs alone among the cards.

    A GPU_CPU model holds no card, so it is ANDed into every set and runs beside anything. Set
    membership is what makes that work: "A model that appears in no set can only run on its own"
    (llama-swap docs/config.example.yaml), and "a set [a, b, c] also permits any subset of itself",
    so `(chat) & embed` allows chat alone, embed alone, or both. That subset rule is also why
    GPU_ALL models are normally left OUT of the sets -- being in none is what keeps them
    exclusive -- and why they have to be named in a set of their own once a CPU config exists,
    or they would swap it out on every request.

    None when there is nothing to express: fewer than two GPUs have models and no config is on the
    CPU. llama-swap's default of one model at a time is the same thing then."""
    names = {}

    def var_for(model_id: str) -> str:
        var = f"m{len(names)}"  # model IDs may hold characters the set expressions don't take
        names[var] = model_id
        return var

    clauses = []
    for gpu in cfg.GPUS:
        members = [model_id for model_id, g in placements.items() if g == gpu]
        if members:
            clauses.append("(" + " | ".join(var_for(model_id) for model_id in members) + ")")
    cpu_refs = [var_for(model_id) for model_id, g in placements.items() if g == GPU_CPU]

    if len(clauses) < 2 and not cpu_refs:
        return None

    sets = {}
    if clauses:
        sets["gpus"] = " & ".join(clauses + cpu_refs)
    if cpu_refs:
        all_members = [model_id for model_id, g in placements.items() if g == GPU_ALL]
        if all_members:
            alternatives = " | ".join(var_for(model_id) for model_id in all_members)
            sets["all_gpus"] = " & ".join([f"({alternatives})"] + cpu_refs)
        if not sets:
            sets["cpu"] = " & ".join(cpu_refs)
    return {"router": {"use": "matrix", "settings": {"matrix": {"vars": names, "sets": sets}}}}


def sync_system(state: dict, restart: bool = True) -> None:
    """Rebuild served-dir symlinks and llama-swap config.yaml from state."""
    log.info("Syncing served dir and llama-swap config from state...")
    os.makedirs(SERVED_DIR, exist_ok=True)
    stale = [os.path.join(SERVED_DIR, f"*{ext}") for ext in (".gguf", RADIANCE_EXT, RADIANCE_CONFIG_EXT)]
    for f in [f for pattern in stale for f in glob.glob(pattern)]:
        try:
            os.unlink(f)
        except Exception:
            pass

    from huggingface_hub import scan_cache_dir

    cache = scan_cache_dir(CACHE_DIR) if os.path.isdir(CACHE_DIR) else None
    rev_lookup = {}
    if cache is not None:
        for repo in cache.repos:
            for rev in repo.revisions:
                rev_lookup[(repo.repo_id, rev.commit_hash)] = rev

    swap_models = {}
    placements = {}
    has_sibling = False  # radiance, Strata or Paiton: all load for minutes before /health answers
    has_paiton = False
    state_changed = False

    for name, data in iter_configs(state):
        if data.get("status") in ("downloading", "error"):
            continue

        repo = data.get("repo")
        sha = data.get("revision")
        quant = data.get("quant", "")
        mmproj = data.get("mmproj", "")
        params = data.get("params", {})
        backend = data.get("backend") or BACKEND_LLAMA

        if backend == BACKEND_PAITON:
            # The image holds the engine and fetches its own weights: no HF snapshot to check.
            if not cfg.PAITON_CACHE_HOST:
                log.warning(f"Skipping paiton config {name}: PAITON_CACHE_HOST is not set.")
                continue
            try:
                swap_models[name] = paiton_entry(name, params)
            except ValueError as e:
                log.error(f"Skipping paiton config {name}: {e}")
                continue
            placements[name] = gpu_placement(data)
            has_sibling = has_paiton = True
            continue

        if backend == BACKEND_STRATA:
            # Strata keeps its own model files (STRATA_DATA_HOST), so there is no HF snapshot to check.
            if not cfg.STRATA_DATA_HOST:
                log.warning(f"Skipping strata config {name}: STRATA_DATA_HOST is not set.")
                continue
            try:
                swap_models[name] = strata_entry(name, params)
            except ValueError as e:
                log.error(f"Skipping strata config {name}: {e}")
                continue
            placements[name] = gpu_placement(data)
            has_sibling = True
            continue

        if backend == BACKEND_RADIANCE and data.get("source") == SOURCE_LOCAL:
            # A .rad under RADIANCE_LOCAL_DIR (a convert job's output): no HF snapshot to check.
            rad_path = local_rad_path(quant)
            status = "ready" if os.path.isfile(rad_path) else "missing"
            if data.get("status") != status:
                if status == "missing":
                    log.warning(f"{rad_path} is gone: marking {name} missing.")
                data["status"] = status
                state_changed = True
            if status == "missing":
                continue
            entry = serve_radiance(name, params, rad_path)
            if entry is None:
                continue
            swap_models[name] = entry
            placements[name] = gpu_placement(data)
            has_sibling = True
            continue

        rev = rev_lookup.get((repo, sha)) if repo and sha else None
        if rev is None:
            log.warning(f"Snapshot missing for {name} (repo={repo}, sha={(sha or '')[:12]}). Marking missing.")
            if data.get("status") != "missing":
                data["status"] = "missing"
                state_changed = True
            continue

        if backend == BACKEND_RADIANCE:
            rad_file = next((cf for cf in rev.files if cf.file_name == quant), None)
            if rad_file is None:
                log.warning(f"{quant} missing in snapshot for {name}. Marking missing.")
                if data.get("status") != "missing":
                    data["status"] = "missing"
                    state_changed = True
                continue
            if data.get("status") == "missing":
                data["status"] = "ready"
                state_changed = True
            entry = serve_radiance(name, params, str(rad_file.file_path))
            if entry is None:
                continue
            swap_models[name] = entry
            placements[name] = gpu_placement(data)
            has_sibling = True
            continue

        quant_files = []
        mmproj_file = None
        for cf in rev.files:
            fname = cf.file_name
            match = re.search(QUANT_REGEX, fname, re.IGNORECASE)
            if not match:
                continue
            matched_q = match.group(1).upper()
            is_mmproj_file = "mmproj" in fname.lower()
            if is_mmproj_file:
                if mmproj and matched_q == mmproj.upper():
                    mmproj_file = cf
            elif matched_q == quant.upper():
                quant_files.append(cf)

        if not quant_files or (mmproj and mmproj_file is None):
            log.warning(f"Required files missing in snapshot for {name}. Marking missing.")
            if data.get("status") != "missing":
                data["status"] = "missing"
                state_changed = True
            continue

        if data.get("status") == "missing":
            data["status"] = "ready"
            state_changed = True

        quant_files.sort(key=lambda cf: cf.file_name)
        first_shard = None
        for cf in quant_files:
            shard_match = re.search(r'(-\d{5}-of-\d{5}\.gguf)$', cf.file_name, re.IGNORECASE)
            if shard_match:
                symlink_filename = f"{name}-{quant}{shard_match.group(1)}"
                if "-00001-of-" in shard_match.group(1):
                    first_shard = os.path.join(SERVED_DIR, symlink_filename)
            else:
                symlink_filename = f"{name}-{quant}.gguf"
                if first_shard is None:
                    first_shard = os.path.join(SERVED_DIR, symlink_filename)
            symlink_path = os.path.join(SERVED_DIR, symlink_filename)
            try:
                os.symlink(str(cf.file_path), symlink_path)
            except FileExistsError:
                pass

        model_path = first_shard

        cmd_args = ["llama-server", "--model", model_path, "--host", "0.0.0.0", "--port", "${PORT}"]

        if mmproj_file is not None:
            mmproj_path = os.path.join(SERVED_DIR, f"{name}-mmproj-{mmproj.upper()}.gguf")
            try:
                os.symlink(str(mmproj_file.file_path), mmproj_path)
            except FileExistsError:
                pass
            cmd_args.extend(["--mmproj", mmproj_path])

        gpu = gpu_placement(data)
        # Pin the config to its card(s), unless the params already pick devices themselves.
        if not ({"dev", "device"} & params.keys()):
            if gpu == GPU_CPU:
                # llama.cpp's own value for don't-offload, so this needs no per-backend env var
                # and holds no VRAM beyond whatever the backend registers for itself.
                cmd_args.extend(["--device", "none"])
            elif cfg.GPUS:
                devices = list(cfg.GPUS.values()) if gpu == GPU_ALL else [cfg.GPUS[gpu]]
                cmd_args.extend(["--device", ",".join(devices)])
        # Token counters on /metrics for the exporter (docker-compose.metrics.yml).
        if "metrics" not in params:
            cmd_args.append("--metrics")

        for k, v in params.items():
            if k in ("host", "port", "model", "mmproj"):
                continue
            flag = f"-{k}" if k in LLAMA_SHORT_FLAGS else f"--{k}"
            if v is None or (isinstance(v, bool) and v):
                cmd_args.append(flag)
            elif isinstance(v, bool) and not v:
                continue
            elif isinstance(v, (dict, list)):
                json_str = json.dumps(v, separators=(',', ':'))
                escaped = json_str.replace('\\', '\\\\').replace('"', '\\"')
                cmd_args.extend([flag, f'"{escaped}"'])
            else:
                cmd_args.extend([flag, str(v)])

        model_id = f"{name}-{quant}"
        inner_cmd = " ".join(cmd_args)
        wrapped_cmd = f"sh -c 'exec {inner_cmd} >/proc/1/fd/1 2>&1'"
        swap_models[model_id] = {
            "cmd": wrapped_cmd,
            "proxy": "http://127.0.0.1:${PORT}",
        }
        placements[model_id] = gpu

    if state_changed:
        save_state(state)

    swap_config = {}
    if has_sibling:
        # radiance, Strata and Paiton load, plan and warm up before /health answers 200. A Paiton
        # image whose weight set is not in the cache yet downloads and checksums 45 GB first,
        # which no health check should have to sit through: the panel's Prepare button
        # (paiton.prepare) does that once, out of the serving path. 30 minutes covers a prepared
        # image that has to compile for changed settings, not a cold download.
        swap_config["healthCheckTimeout"] = 1800 if has_paiton else 900
    swap_config["models"] = swap_models
    # Not gated on GPUS any more: a CPU config needs routing to keep its place even on a box with
    # no GPUS set, where every other config is GPU_ALL. matrix_routing returns None when the
    # placements say nothing llama-swap's default does not already do.
    routing = matrix_routing(placements)
    if routing:
        swap_config["routing"] = routing

    with open(CONFIG_PATH, 'w') as f:
        yaml.dump(swap_config, f, default_flow_style=False, sort_keys=False)
    log.info("llama-swap config.yaml rewritten.")

    if restart:
        threading.Thread(target=restart_llama_swap, daemon=True).start()
