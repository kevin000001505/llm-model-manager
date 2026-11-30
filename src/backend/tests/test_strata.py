from unittest.mock import patch

import pytest
from fastapi import HTTPException

from backend.api import get_gpus, setup_strata
from backend.models import StrataSetup
from backend.state import load_state
from backend.tests.test_gpu_radiance import GPUS, gguf, run_sync

DATA = "/opt/models/strata"


def strata(name, preset="llm"):
    return name, {
        "repo": "", "quant": "IQ3_XXS", "mmproj": "", "params": {"preset": preset},
        "status": "ready", "revision": "", "backend": "strata", "gpu": "r9700",
    }


@pytest.fixture()
def strata_on():
    with patch("backend.config.STRATA_DATA_HOST", DATA), \
            patch("backend.config.STRATA_GPU", "r9700"), \
            patch("backend.config.STRATA_GROUPS", ["992", "44"]), \
            patch("backend.config.STRATA_IMAGE", "ghcr.io/niko1221/strata:0.2.13-rocm-gfx120x"):
        yield


class TestStrataSync:
    def test_writes_container_entry(self, tmp_state_dir, strata_on):
        cfg, state = run_sync(tmp_state_dir, [strata("qwen-flash")])
        entry = cfg["models"]["qwen-flash"]
        cmd = entry["cmd"]
        assert cmd.startswith("sh -c 'while [ -n \"$(docker ps -q -f name=^strata-prepare$)\" ]; do sleep 5; done; "
                              "docker rm -f strata-qwen-flash >/dev/null 2>&1; exec docker run --rm ")
        for part in ("--name strata-qwen-flash", "--label llm-model-manager.strata=1", "--network llm-llama-net",
                     "--device /dev/kfd --device /dev/dri", "--group-add 992 --group-add 44",
                     "--ulimit memlock=-1:-1", "--shm-size 2g", "-e PRESET=llm", f"-v {DATA}:/data",
                     '-e "STRATA_ALLOWED_HOSTS=*" ghcr.io/niko1221/strata:0.2.13-rocm-gfx120x >/proc/1/fd/1'):
            assert part in cmd
        assert entry["cmdStop"] == "docker stop -t 120 strata-qwen-flash"
        assert entry["proxy"] == "http://strata-qwen-flash:8080"
        assert cfg["healthCheckTimeout"] == 900
        assert state["qwen-flash"]["status"] == "ready"  # no HF snapshot needed

    def test_shares_r9700_with_llama_configs(self, tmp_state_dir, strata_on):
        cfg, _ = run_sync(tmp_state_dir, [strata("qwen-flash"), gguf("small", gpu="card2")])
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert matrix["vars"] == {"m0": "qwen-flash", "m1": "small-Q4_K_M"}
        assert matrix["sets"] == {"gpus": "(m0) & (m1)"}

    def test_skipped_when_backend_off(self, tmp_state_dir):
        with patch("backend.config.STRATA_DATA_HOST", ""):
            cfg, _ = run_sync(tmp_state_dir, [strata("qwen-flash")])
        assert cfg["models"] == {}

    @pytest.mark.parametrize("preset", ["", "llm; rm -rf /"])
    def test_bad_preset_is_skipped(self, tmp_state_dir, strata_on, preset):
        cfg, _ = run_sync(tmp_state_dir, [strata("qwen-flash", preset=preset)])
        assert cfg["models"] == {}


class TestStrataApi:
    @pytest.mark.asyncio
    async def test_registers_preset(self, empty_state, strata_on):
        with patch("backend.api.sync_system") as sync, patch("backend.config.GPUS", GPUS):
            await setup_strata(StrataSetup(name="qwen-flash", preset="llm", label="IQ3_XXS"))
        conf = load_state()["qwen-flash"]
        assert conf["backend"] == "strata" and conf["params"] == {"preset": "llm"}
        assert conf["gpu"] == "r9700" and conf["quant"] == "IQ3_XXS" and conf["status"] == "ready"
        sync.assert_called_once()

    @pytest.mark.asyncio
    async def test_off_without_data_host(self, empty_state):
        with patch("backend.config.STRATA_DATA_HOST", ""), pytest.raises(HTTPException) as e:
            await setup_strata(StrataSetup(name="qwen-flash", preset="llm"))
        assert e.value.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kw", [{"name": "a b", "preset": "llm"}, {"name": "ok", "preset": "x'y"}])
    async def test_rejects_unsafe_names(self, empty_state, strata_on, kw):
        with pytest.raises(HTTPException) as e:
            await setup_strata(StrataSetup(**kw))
        assert e.value.status_code == 400

    @pytest.mark.asyncio
    async def test_does_not_replace_a_gguf_config(self, sample_state, strata_on):
        name = next(iter(sample_state))
        with pytest.raises(HTTPException) as e:
            await setup_strata(StrataSetup(name=name, preset="llm"))
        assert e.value.status_code == 409

    @pytest.mark.asyncio
    async def test_get_gpus_reports_strata(self, strata_on):
        with patch("backend.config.GPUS", GPUS):
            assert (await get_gpus())["strata"] == {"enabled": True, "gpu": "r9700"}
