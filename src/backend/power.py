"""GPU power limits through hwmon sysfs (amdgpu's power1_cap, in microwatts).

The host's /sys is bind-mounted read-write at POWER_SYSFS (docker-compose.yml), and each
card is found by its PCI address from GPU_PCI, so card renumbering across reboots doesn't matter.
A card is controllable when its hwmon exposes power1_cap plus power1_cap_min/max (amdgpu does);
a card that exposes power1_cap alone is shown read-only.

sysfs caps reset on reboot: the chosen limits are saved in SERVED_DIR/power.json and applied
again when the app starts.
"""
import glob
import json
import logging
import os

from backend import config as cfg

log = logging.getLogger(__name__)

UW = 1_000_000  # sysfs power values are microwatts
POWER_FILE_NAME = "power.json"


def parse_gpu_pci(spec: str) -> dict:
    """'r9700:0000:01:00.0,card2:0000:02:00.0' -> {'r9700': '0000:01:00.0', ...}."""
    out = {}
    for item in spec.split(","):
        name, _, pci = item.strip().partition(":")
        if name.strip() and pci.strip():
            out[name.strip()] = pci.strip()
    return out


def sysfs_root() -> str:
    return os.environ.get("POWER_SYSFS", "/host/sys")


def gpu_pci() -> dict:
    return parse_gpu_pci(os.environ.get("GPU_PCI", ""))


def _power_file() -> str:
    return os.path.join(cfg.SERVED_DIR, POWER_FILE_NAME)


def _read_int(path: str):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _watts(uw):
    return None if uw is None else round(uw / UW)


def hwmon_dir(pci: str):
    """The hwmon directory with a power1_cap for this PCI device, or None."""
    for d in sorted(glob.glob(os.path.join(sysfs_root(), "bus", "pci", "devices", pci, "hwmon", "hwmon*"))):
        if os.path.exists(os.path.join(d, "power1_cap")):
            return d
    return None


def read_gpu(name: str, pci: str) -> dict:
    d = hwmon_dir(pci)
    info = {"name": name, "pci": pci, "available": d is not None, "controllable": False}
    if d is None:
        return info
    vals = {k: _read_int(os.path.join(d, k)) for k in (
        "power1_cap", "power1_cap_min", "power1_cap_max", "power1_cap_default",
        "power1_average", "power1_input",
    )}
    try:
        with open(os.path.join(d, "name")) as f:
            driver = f.read().strip()
    except OSError:
        driver = ""
    draw = vals["power1_average"] if vals["power1_average"] is not None else vals["power1_input"]
    info.update({
        "driver": driver,
        "cap_w": _watts(vals["power1_cap"]),
        "min_w": _watts(vals["power1_cap_min"]),
        "max_w": _watts(vals["power1_cap_max"]),
        "default_w": _watts(vals["power1_cap_default"]),
        "draw_w": _watts(draw),
        "controllable": vals["power1_cap_min"] is not None and vals["power1_cap_max"] is not None,
    })
    return info


def load_saved() -> dict:
    try:
        with open(_power_file()) as f:
            data = json.load(f)
        return {k: int(v) for k, v in data.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _save(saved: dict) -> None:
    os.makedirs(cfg.SERVED_DIR, exist_ok=True)
    with open(_power_file(), "w") as f:
        json.dump(saved, f, indent=2)


def status() -> dict:
    saved = load_saved()
    gpus = []
    for name, pci in gpu_pci().items():
        g = read_gpu(name, pci)
        g["saved_w"] = saved.get(name)
        gpus.append(g)
    return {"enabled": os.path.isdir(sysfs_root()), "gpus": gpus}


def _write_cap(d: str, watts: int) -> None:
    with open(os.path.join(d, "power1_cap"), "w") as f:
        f.write(str(int(watts) * UW))


def set_limit(name: str, watts) -> dict:
    """Set name's cap to watts (None = factory default) and remember it. Raises ValueError /
    LookupError on bad input and OSError when sysfs refuses the write."""
    pci = gpu_pci().get(name)
    if pci is None:
        raise LookupError(f"Unknown GPU '{name}' (GPU_PCI has: {', '.join(gpu_pci()) or 'none'}).")
    g = read_gpu(name, pci)
    if not g["available"]:
        raise LookupError(f"No hwmon power1_cap for {name} at {pci} under {sysfs_root()}; is the host's /sys mounted there and is {pci} the right address?")
    if not g["controllable"]:
        raise ValueError(f"{name} ({g.get('driver') or 'unknown driver'}) does not report a power cap range; refusing to write.")

    if watts is None:
        target = g["default_w"] if g["default_w"] is not None else g["max_w"]
    else:
        target = int(watts)
        if not g["min_w"] <= target <= g["max_w"]:
            raise ValueError(f"{name} power limit must be {g['min_w']}-{g['max_w']} W, got {target} W.")

    _write_cap(hwmon_dir(pci), target)
    saved = load_saved()
    if watts is None:
        saved.pop(name, None)
    else:
        saved[name] = target
    _save(saved)
    log.info(f"Power limit for {name} set to {target} W" + (" (default)" if watts is None else ""))
    return read_gpu(name, pci) | {"saved_w": saved.get(name)}


def apply_saved() -> None:
    """Re-apply saved caps (sysfs forgets them on reboot). Never raises: startup must go on."""
    for name, watts in load_saved().items():
        try:
            set_limit(name, watts)
        except Exception as e:  # noqa: BLE001
            log.warning(f"Could not re-apply power limit {watts} W for {name}: {e}")
