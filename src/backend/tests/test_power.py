import json
import os

import pytest
from fastapi import HTTPException

from backend import power
from backend.api import get_power, set_power
from backend.models import PowerLimitReq

R9700 = "0000:01:00.0"
CARD2 = "0000:02:00.0"


def write(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{value}\n")


@pytest.fixture()
def fake_sysfs(tmp_state_dir, monkeypatch):
    """A /sys with an amdgpu R9700 (210-300 W) and a second card that has only power1_cap."""
    root = tmp_state_dir / "sys"
    amd = root / "bus/pci/devices" / R9700 / "hwmon/hwmon1"
    for k, v in {"name": "amdgpu", "power1_cap": 300_000_000, "power1_cap_min": 210_000_000,
                 "power1_cap_max": 300_000_000, "power1_cap_default": 300_000_000,
                 "power1_average": 16_000_000}.items():
        write(str(amd / k), v)
    ro = root / "bus/pci/devices" / CARD2 / "hwmon/hwmon0"
    write(str(ro / "name"), "other")
    write(str(ro / "power1_cap"), 70_000_000)
    monkeypatch.setenv("POWER_SYSFS", str(root))
    monkeypatch.setenv("GPU_PCI", f"r9700:{R9700},card2:{CARD2}")
    return {"root": root, "amd": amd, "ro": ro, "served": tmp_state_dir}


def cap_uw(d):
    return int(open(d / "power1_cap").read())


def test_parse_gpu_pci_keeps_colons_in_address():
    assert power.parse_gpu_pci(f"r9700:{R9700}, card2:{CARD2},") == {"r9700": R9700, "card2": CARD2}


def test_status_reports_watts_and_controllability(fake_sysfs):
    s = power.status()
    assert s["enabled"] is True
    r9700, card2 = s["gpus"]
    assert r9700["name"] == "r9700"
    assert (r9700["cap_w"], r9700["min_w"], r9700["max_w"], r9700["default_w"], r9700["draw_w"]) == (300, 210, 300, 300, 16)
    assert r9700["controllable"] is True and r9700["driver"] == "amdgpu"
    assert card2["controllable"] is False and card2["cap_w"] == 70


def test_status_disabled_without_sysfs_mount(tmp_state_dir, monkeypatch):
    monkeypatch.setenv("POWER_SYSFS", str(tmp_state_dir / "nope"))
    monkeypatch.setenv("GPU_PCI", f"r9700:{R9700}")
    s = power.status()
    assert s["enabled"] is False
    assert s["gpus"][0]["available"] is False


def test_set_limit_writes_microwatts_and_saves(fake_sysfs):
    g = power.set_limit("r9700", 210)
    assert cap_uw(fake_sysfs["amd"]) == 210_000_000
    assert g["cap_w"] == 210 and g["saved_w"] == 210
    assert json.load(open(fake_sysfs["served"] / "power.json")) == {"r9700": 210}


def test_reset_writes_default_and_forgets(fake_sysfs):
    power.set_limit("r9700", 250)
    power.set_limit("r9700", None)
    assert cap_uw(fake_sysfs["amd"]) == 300_000_000
    assert power.load_saved() == {}


@pytest.mark.parametrize("watts", [209, 301, 0, -5])
def test_set_limit_rejects_out_of_range(fake_sysfs, watts):
    with pytest.raises(ValueError):
        power.set_limit("r9700", watts)
    assert cap_uw(fake_sysfs["amd"]) == 300_000_000


def test_set_limit_refuses_card_without_range(fake_sysfs):
    with pytest.raises(ValueError):
        power.set_limit("card2", 60)
    assert cap_uw(fake_sysfs["ro"]) == 70_000_000


def test_set_limit_unknown_gpu(fake_sysfs):
    with pytest.raises(LookupError):
        power.set_limit("rtx5090", 250)


def test_apply_saved_restores_after_reboot(fake_sysfs):
    power.set_limit("r9700", 220)
    write(str(fake_sysfs["amd"] / "power1_cap"), 300_000_000)  # reboot resets sysfs
    power.apply_saved()
    assert cap_uw(fake_sysfs["amd"]) == 220_000_000


def test_apply_saved_never_raises(fake_sysfs):
    json.dump({"r9700": 999, "gone": 100}, open(fake_sysfs["served"] / "power.json", "w"))
    power.apply_saved()  # out of range + unknown GPU: logged, not raised
    assert cap_uw(fake_sysfs["amd"]) == 300_000_000


@pytest.mark.asyncio
async def test_api_maps_errors_to_http(fake_sysfs):
    assert (await get_power())["gpus"][0]["name"] == "r9700"
    ok = await set_power(PowerLimitReq(gpu="r9700", watts=240))
    assert ok["gpu"]["cap_w"] == 240
    with pytest.raises(HTTPException) as e:
        await set_power(PowerLimitReq(gpu="r9700", watts=500))
    assert e.value.status_code == 400
    with pytest.raises(HTTPException) as e:
        await set_power(PowerLimitReq(gpu="nope", watts=250))
    assert e.value.status_code == 404
