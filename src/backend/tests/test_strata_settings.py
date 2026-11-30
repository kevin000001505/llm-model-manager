import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from backend import strata
from backend.api import strata_apply, strata_presets
from backend.models import StrataApply

DATA = "/opt/models/strata"
BASE = ["launch", "--no-tui", "--yes", "--preset", "llm", "--save-preset", "llm",
        "--access", "lan", "--no-api-key", "--port", "8080", "--data-dir", "/data/Strata-data"]


@pytest.fixture()
def strata_on():
    with patch("backend.config.STRATA_DATA_HOST", DATA), \
            patch("backend.config.STRATA_GROUPS", ["992", "44"]), \
            patch("backend.config.STRATA_IMAGE", "img:1"):
        yield


@pytest.fixture()
def client(strata_on):
    with patch("backend.strata.docker_sdk") as sdk:
        sdk.errors.NotFound = type("NotFound", (Exception,), {})
        c = MagicMock()
        sdk.from_env.return_value = c
        yield sdk, c


class TestLaunchArgs:
    def test_nothing_set_keeps_the_preset(self):
        assert strata.launch_args("llm", {}) == BASE

    def test_every_choice(self):
        args = strata.launch_args("llm", {
            "context": "256K", "parallel": 1, "vision": "off", "kv": "q4_0", "drafting": "mtp",
            "tune": "quick", "retune": True, "extra": {"ple-io": "ram", "STRATA_PLE_AUTO_RAM": "0"},
        })
        assert args[len(BASE):] == [
            "--context", "256k", "--parallel", "1", "--vision", "off", "--kv", "q4_0", "--drafting", "mtp",
            "--tune", "quick", "--retune", "--set", "ple-io=ram", "--set", "STRATA_PLE_AUTO_RAM=0",
        ]

    def test_token_count_context(self):
        assert strata.launch_args("llm", {"context": 131072})[-2:] == ["--context", "131072"]

    @pytest.mark.parametrize("bad", [
        {"context": "huge"}, {"parallel": 0}, {"parallel": 9}, {"vision": "maybe"}, {"kv": "q8"},
        {"drafting": "eagle"}, {"tune": "fast"}, {"extra": {"ple-io": "ram; rm -rf /"}},
        {"extra": {"$(id)": "1"}},
    ])
    def test_rejects(self, bad):
        with pytest.raises(ValueError):
            strata.launch_args("llm", bad)

    def test_rejects_bad_preset_name(self):
        with pytest.raises(ValueError):
            strata.launch_args("a b", {})


class TestApply:
    def test_starts_the_run_after_stopping_the_model(self, client):
        sdk, c = client
        c.containers.get.side_effect = sdk.errors.NotFound()
        served = MagicMock()
        c.containers.list.return_value = [served]
        strata.apply("llm", {"parallel": 1})
        c.containers.list.assert_called_once_with(filters={"label": "llm-model-manager.strata=1"})
        served.stop.assert_called_once_with(timeout=120)
        (image, command), kw = c.containers.run.call_args
        assert image == "img:1"
        assert command[:5] == ["sh", "-c", strata.SCRIPT, "apply", "llm"]
        assert command[5:] == BASE + ["--parallel", "1"]
        assert kw["name"] == "strata-prepare" and kw["detach"] is True
        assert kw["volumes"] == {DATA: {"bind": "/data", "mode": "rw"}}
        assert kw["devices"] == ["/dev/kfd:/dev/kfd", "/dev/dri:/dev/dri"]
        assert kw["group_add"] == ["video", "992", "44"] and kw["shm_size"] == "2g"

    def test_refuses_while_a_run_is_going(self, client):
        _, c = client
        c.containers.get.return_value = MagicMock(status="running")
        with pytest.raises(RuntimeError):
            strata.apply("llm", {})
        c.containers.run.assert_not_called()

    def test_removes_a_finished_run_first(self, client):
        _, c = client
        old = MagicMock(status="exited")
        c.containers.get.return_value = old
        c.containers.list.return_value = []
        strata.apply("llm", {})
        old.remove.assert_called_once()
        c.containers.run.assert_called_once()


class TestStatus:
    def test_no_run_yet(self, client):
        sdk, c = client
        c.containers.get.side_effect = sdk.errors.NotFound()
        assert strata.job_status() == {"exists": False, "running": False}

    def test_finished_run(self, client):
        _, c = client
        box = MagicMock(attrs={"State": {"Running": False, "ExitCode": 0, "StartedAt": "a", "FinishedAt": "b"}})
        box.logs.return_value = b"one\n[apply] done\n"
        c.containers.get.return_value = box
        st = strata.job_status()
        assert st["exit_code"] == 0 and st["running"] is False and st["log"] == ["one", "[apply] done"]

    def test_list_presets(self, client):
        _, c = client
        c.containers.run.return_value = json.dumps({"presets": [
            {"name": "llm", "model": "IQ3_XXS", "context": 131072, "parallel": 1, "api_key": "secret", "extra": {}},
        ]}).encode()
        presets = strata.list_presets()
        assert presets[0]["name"] == "llm" and presets[0]["parallel"] == 1
        assert "api_key" not in presets[0]  # never sent to the browser
        _, kw = c.containers.run.call_args
        assert kw["entrypoint"] == strata.STRATA_BIN and kw["remove"] is True


class TestApi:
    @pytest.mark.asyncio
    async def test_presets_off_without_data_host(self):
        with patch("backend.config.STRATA_DATA_HOST", ""):
            assert (await strata_presets())["enabled"] is False

    @pytest.mark.asyncio
    async def test_apply_rejects_bad_settings_before_docker(self, strata_on):
        with patch("backend.strata.apply") as run, pytest.raises(HTTPException) as e:
            await strata_apply(StrataApply(preset="llm", parallel=12))
        assert e.value.status_code == 400
        run.assert_not_called()

    @pytest.mark.asyncio
    async def test_apply_busy_is_409(self, strata_on):
        with patch("backend.strata.apply", side_effect=RuntimeError("busy")), pytest.raises(HTTPException) as e:
            await strata_apply(StrataApply(preset="llm"))
        assert e.value.status_code == 409

    @pytest.mark.asyncio
    async def test_apply_passes_the_choices(self, strata_on):
        with patch("backend.strata.apply", return_value={"status": "ok"}) as run:
            await strata_apply(StrataApply(preset="llm", context="64k", extra={"ple-io": "ram"}))
        preset, settings = run.call_args.args
        assert preset == "llm" and settings["context"] == "64k" and settings["extra"] == {"ple-io": "ram"}
