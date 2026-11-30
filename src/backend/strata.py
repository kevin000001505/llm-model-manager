"""Strata presets: read their settings and change them from the UI.

A strata config serves a saved Strata preset (see /etc/komodo/stacks/strata/prepare.sh). The preset
holds the run choices (context, parallel requests, pictures, KV format, drafter, tuning and the
Advanced engine settings, `extra`). Changing one is a `strata launch --preset P ... --save-preset P`
run in a one-off container of the Strata image, the same run prepare.sh makes: it may download a
missing part, re-tunes when asked, starts the engine once to check it and stops it again. That
container is named like prepare.sh's (`strata-prepare`), so only one of them runs at a time, and the
llama-swap entry waits for it before starting the model (sync.strata_entry).
"""
import json
import logging
import re

import docker as docker_sdk

from backend import config as cfg

log = logging.getLogger(__name__)

PREPARE_NAME = "strata-prepare"
STRATA_BIN = "/opt/strata/terminal/bin/strata"

# The choices `strata launch` takes (its --help), None meaning "Strata's own default".
VISION = ("off", "on", "gpu", "cpu")
KV = ("int8", "q4_0", "k8v4", "fp16")
DRAFTING = ("auto", "mtp", "dflash2", "off")
TUNE = ("quick", "thorough", "skip")
CONTEXT_RE = re.compile(r"^(?:\d{4,7}|\d{1,4}[kK])$")
# Advanced settings: an engine flag (prefill, --ple-io) or a STRATA_* variable, as `launch --set`.
EXTRA_KEY_RE = re.compile(r"^(?:--)?[a-z0-9][a-z0-9-]*$|^STRATA_[A-Z0-9_]+$")
EXTRA_VALUE_RE = re.compile(r"^[A-Za-z0-9_./:=,+@-]*$")
PRESET_RE = re.compile(r"^[A-Za-z0-9_.+@-]{1,64}$")

# What prepare.sh's container does around the launch: the pinned llama.cpp seed link, the run,
# then stop the test start again. "$1" is the preset, the rest are `strata` arguments.
SCRIPT = r'''
S=/opt/strata/terminal/bin/strata
P="$1"; shift
mkdir -p /data/state /data/home /data/install/third_party /data/Strata-data
[ -e /data/install/third_party/llama.cpp ] || ln -s /opt/strata/seed/third_party/llama.cpp /data/install/third_party/llama.cpp
echo "[apply] strata $*"
"$S" "$@" || exit $?
echo "[apply] the preset is saved and served once; stopping it again."
"$S" launch --stop --preset "$P"
echo "[apply] done: preset $P is ready for llama-swap."
'''


def enabled() -> bool:
    return bool(cfg.STRATA_DATA_HOST)


def _client():
    return docker_sdk.from_env()


def _volumes() -> dict:
    return {cfg.STRATA_DATA_HOST: {"bind": "/data", "mode": "rw"}}


def list_presets() -> list:
    """Every saved preset with its choices, read by the image's own Terminal (a few seconds)."""
    out = _client().containers.run(
        cfg.STRATA_IMAGE, ["launch", "--list-presets", "--output", "json"], entrypoint=STRATA_BIN,
        volumes=_volumes(), remove=True, stdout=True, stderr=False,
    )
    data = json.loads(out.decode() if isinstance(out, bytes) else out)
    keep = ("name", "family", "model", "context", "parallel", "vision", "kv", "drafting", "mtp",
            "tune", "tuned_at", "last_used", "no_key", "extra")
    return [{k: p.get(k) for k in keep} for p in data.get("presets", [])]


def launch_args(preset: str, s: dict) -> list:
    """`strata launch` arguments that change preset `preset` to the choices in s (keys left out or
    None keep what the preset has). Raises ValueError on anything launch would not take."""
    if not PRESET_RE.match(preset or ""):
        raise ValueError("preset names may only use letters, digits and _.+@-")
    args = ["launch", "--no-tui", "--yes", "--preset", preset, "--save-preset", preset,
            # The llama-swap entry needs the keyless LAN preset prepare.sh made; say it again so
            # an older preset can't come back with a key.
            "--access", "lan", "--no-api-key", "--port", str(cfg.STRATA_PORT), "--data-dir", "/data/Strata-data"]
    context = s.get("context")
    if context not in (None, ""):
        context = str(context)
        if not CONTEXT_RE.match(context):
            raise ValueError(f"context {context!r}: a number of tokens or e.g. 128k")
        args += ["--context", context.lower()]
    parallel = s.get("parallel")
    if parallel not in (None, ""):
        if not str(parallel).isdigit() or not 1 <= int(parallel) <= 8:
            raise ValueError("parallel requests: 1 to 8")
        args += ["--parallel", str(int(parallel))]
    for key, allowed in (("vision", VISION), ("kv", KV), ("drafting", DRAFTING), ("tune", TUNE)):
        value = s.get(key)
        if value in (None, ""):
            continue
        if value not in allowed:
            raise ValueError(f"{key} must be one of {', '.join(allowed)}")
        args += [f"--{key}", value]
    if s.get("retune"):
        args.append("--retune")
    for key, value in (s.get("extra") or {}).items():
        key, value = str(key).strip(), str(value).strip()
        if not EXTRA_KEY_RE.match(key) or not EXTRA_VALUE_RE.match(value):
            raise ValueError(f"advanced setting {key}={value}: letters, digits and _./:=,+@- only")
        args += ["--set", f"{key}={value}"]
    return args


def _prepare_container(client):
    try:
        return client.containers.get(PREPARE_NAME)
    except docker_sdk.errors.NotFound:
        return None


def job_status(tail: int = 40) -> dict:
    """The last (or current) apply / prepare.sh run: state, exit code and the end of its log."""
    box = _prepare_container(_client())
    if box is None:
        return {"exists": False, "running": False}
    state = box.attrs.get("State", {})
    logs = box.logs(tail=tail).decode(errors="replace").splitlines()
    return {
        "exists": True,
        "running": state.get("Running", False),
        "exit_code": None if state.get("Running") else state.get("ExitCode"),
        "started_at": state.get("StartedAt"),
        "finished_at": None if state.get("Running") else state.get("FinishedAt"),
        "log": logs,
    }


def apply(preset: str, settings: dict) -> dict:
    """Start the run that saves the new choices into the preset. The served model is stopped
    first: the run starts the engine once to check it, and both can't hold the card."""
    args = launch_args(preset, settings)
    client = _client()
    old = _prepare_container(client)
    if old is not None:
        old.reload()
        if old.status == "running":
            raise RuntimeError("A Strata prepare/apply run is still going; wait for it to finish.")
        old.remove()
    for box in client.containers.list(filters={"label": f"{cfg.STRATA_LABEL}=1"}):
        log.info(f"Stopping {box.name} to apply Strata settings.")
        box.stop(timeout=120)
    client.containers.run(
        # The image's entrypoint (tini + entrypoint.sh) runs a command that isn't "run" as given.
        cfg.STRATA_IMAGE, ["sh", "-c", SCRIPT, "apply", preset, *args],
        name=PREPARE_NAME, detach=True, volumes=_volumes(),
        devices=["/dev/kfd:/dev/kfd", "/dev/dri:/dev/dri"],
        group_add=["video", *cfg.STRATA_GROUPS], security_opt=["seccomp=unconfined"],
        ulimits=[docker_sdk.types.Ulimit(name="memlock", soft=-1, hard=-1)], shm_size="2g",
    )
    log.info(f"Applying Strata settings to preset {preset}: {' '.join(args)}")
    return {"status": f"Applying the settings to preset '{preset}'.", "args": args}
