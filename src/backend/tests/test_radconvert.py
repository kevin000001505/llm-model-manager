import json
import os
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi import HTTPException

from backend import radconvert
from backend.api import setup_local_rad
from backend.models import LocalRadSetup
from backend.state import load_state, save_state
from backend.sync import sync_system


@pytest.fixture()
def rad_env(tmp_state_dir):
    """/models is tmp_state_dir (also the served dir), .rad files under its rad/."""
    rad_dir = tmp_state_dir / "rad"
    rad_dir.mkdir()
    os.makedirs(tmp_state_dir / ".cache", exist_ok=True)
    with patch("backend.config.MODELS_ROOT", str(tmp_state_dir)), \
            patch("backend.config.RADIANCE_LOCAL_DIR", str(rad_dir)), \
            patch("backend.config.MODELS_HOST", "/host/models"), \
            patch("backend.config.RADIANCE_GPU", ""), \
            patch("backend.sync.restart_llama_swap"):
        yield tmp_state_dir


def write(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def local_conf(quant="rad/m.rad", params=None):
    return {"repo": "", "revision": "", "quant": quant, "mmproj": "", "params": params or {},
            "status": "ready", "backend": "radiance", "source": "local", "gpu": "all"}


class TestLocalFiles:
    def test_lists_rads_but_not_sources_or_partial_files(self, rad_env):
        write(rad_env / "rad" / "a.rad", b"12345")
        write(rad_env / "rad" / "sub" / "b.rad")
        write(rad_env / "rad" / "src" / "org--m" / "x.rad")
        write(rad_env / "rad" / "c.converting.rad")
        write(rad_env / "rad" / ".hidden" / "d.rad")
        write(rad_env / "rad" / "notes.txt")
        files = radconvert.list_local()
        assert [f["path"] for f in files] == ["rad/a.rad", "rad/sub/b.rad"]
        assert files[0]["raw"] == 5

    def test_resolve_local(self, rad_env):
        write(rad_env / "rad" / "a.rad")
        assert radconvert.resolve_local("rad/a.rad") == str(rad_env / "rad" / "a.rad")
        assert radconvert.resolve_local(str(rad_env / "rad" / "a.rad")) == str(rad_env / "rad" / "a.rad")

    @pytest.mark.parametrize("path", ["rad/missing.rad", "rad/../state.json", "served/x.rad", "rad/a.gguf", ""])
    def test_resolve_local_refuses(self, rad_env, path):
        write(rad_env / "rad" / "a.gguf")
        with pytest.raises(ValueError):
            radconvert.resolve_local(path)


class TestSyncLocal:
    def test_serves_a_local_rad(self, rad_env):
        target = write(rad_env / "rad" / "m.rad")
        state = {"loc": local_conf(params={"tp": 1, "num-speculative-tokens": 0})}
        sync_system(state, restart=False)
        conf = yaml.safe_load((rad_env / "config.yaml").read_text())
        assert "--config /models/served/loc.radiance.yaml" in conf["models"]["loc"]["cmd"]
        assert os.readlink(rad_env / "loc.rad") == str(target)
        written = yaml.safe_load((rad_env / "loc.radiance.yaml").read_text())
        assert written["models"]["loc"] == {"tp": 1, "num-speculative-tokens": 0, "model": "/models/served/loc.rad"}

    def test_missing_file_marks_missing_and_back(self, rad_env):
        state = {"loc": local_conf()}
        sync_system(state, restart=False)
        assert state["loc"]["status"] == "missing"
        assert "loc" not in (yaml.safe_load((rad_env / "config.yaml").read_text())["models"] or {})
        write(rad_env / "rad" / "m.rad")
        sync_system(state, restart=False)
        assert state["loc"]["status"] == "ready"


class TestSetupLocalApi:
    @pytest.mark.asyncio
    async def test_registers_a_local_config(self, rad_env):
        write(rad_env / "rad" / "m.rad")
        save_state({})
        res = await setup_local_rad(LocalRadSetup(name="m-w4", path="rad/m.rad", parameters='{"tp": 1}'))
        assert "m-w4" in res["status"]
        conf = load_state()["m-w4"]
        assert conf["source"] == "local" and conf["backend"] == "radiance"
        assert conf["quant"] == "rad/m.rad" and conf["params"] == {"tp": 1} and conf["repo"] == ""
        assert os.path.islink(rad_env / "m-w4.rad")

    @pytest.mark.asyncio
    async def test_rename_replaces_the_original(self, rad_env):
        write(rad_env / "rad" / "m.rad")
        save_state({"old": local_conf()})
        await setup_local_rad(LocalRadSetup(name="new", path="rad/m.rad", original_name="old"))
        assert set(load_state()) == {"new"}

    @pytest.mark.asyncio
    async def test_will_not_replace_a_hf_config(self, rad_env):
        write(rad_env / "rad" / "m.rad")
        save_state({"m": {"repo": "a/b", "quant": "Q4_K_M", "revision": "s", "params": {}, "status": "ready"}})
        with pytest.raises(HTTPException) as e:
            await setup_local_rad(LocalRadSetup(name="m", path="rad/m.rad"))
        assert e.value.status_code == 409

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kw", [
        {"name": "bad name", "path": "rad/m.rad"},
        {"name": "m", "path": "rad/nope.rad"},
        {"name": "m", "path": "rad/m.rad", "parameters": "{nope"},
        {"name": "m", "path": "rad/m.rad", "parameters": '{"memory": 4096}'},
    ])
    async def test_rejects(self, rad_env, kw):
        write(rad_env / "rad" / "m.rad")
        save_state({})
        with pytest.raises(HTTPException) as e:
            await setup_local_rad(LocalRadSetup(**kw))
        assert e.value.status_code == 400

    @pytest.mark.asyncio
    async def test_off_without_models_host(self, rad_env):
        with patch("backend.config.MODELS_HOST", ""):
            with pytest.raises(HTTPException):
                await setup_local_rad(LocalRadSetup(name="m", path="rad/m.rad"))


class TestRecipes:
    def test_generic_recipe(self):
        text = radconvert.generic_recipe(dense=True, experts=True)
        lines = [l for l in text.splitlines() if not l.startswith("#")]
        assert lines[0] == "blk.*.ffn_*_exps.*.weight  rtn  codes=i4 group=128 scale=bf16"
        assert "blk.*.attn_q.weight  rtn  codes=i4 group=128 scale=f16 rule=search" in lines
        assert "blk.*.ffn_down.weight  rtn  codes=i4 group=128 scale=f16 rule=search" in lines
        assert not any(l.startswith("output") or "embd" in l for l in lines)
        assert "attn_q" not in radconvert.generic_recipe(dense=False, experts=True)

    def test_candidates_dense_and_moe(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 4}))
        dense = radconvert.auto_candidates(str(tmp_path))
        assert len(dense) == 2 and dense[1][2] == radconvert.CT_SET
        (tmp_path / "config.json").write_text(json.dumps({"text_config": {"num_experts": 128}}))
        moe = radconvert.auto_candidates(str(tmp_path))
        assert len(moe) == 3 and "attn_q" not in moe[2][1]

    def test_stock_recipe_passes_its_set_keys(self):
        client = MagicMock()
        client.containers.run.return_value = (
            b"# rad-convert <ckpt> --recipe x.recipe \\\n#   --set quantization_config.quant_method=compressed-tensors -o y.rad\n"
            b"blk.*.ffn_down.weight rtn codes=i4\n")
        with patch.object(radconvert, "_client", return_value=client):
            label, text, extra = radconvert.stock_candidate("museglimmer-30b-w4a8.recipe")
        assert text is None and extra == ["--set", "quantization_config.quant_method=compressed-tensors"]

    def test_stock_recipe_needing_calibration_is_refused(self):
        client = MagicMock()
        client.containers.run.return_value = b"blk.* gptq calib=$CALIB/x\n"
        with patch.object(radconvert, "_client", return_value=client), pytest.raises(ValueError):
            radconvert.stock_candidate("q38-27b-iq4r-v4.recipe")


class TestJob:
    def test_plan_takes_the_first_candidate_that_plans(self, rad_env):
        src = rad_env / "ckpt"
        write(src / "config.json", b"{}")
        job = {"name": "m", "method": "auto", "log": []}
        results = iter([(False, "op attn_q: no kernel for i4"), (True, "plan printed")])
        calls = []

        def tool(args):
            calls.append(args)
            return next(results)

        with patch.object(radconvert, "_run_tool", side_effect=tool):
            label, path, extra = radconvert.plan(job, str(src))
        assert extra == radconvert.CT_SET and job["recipe"] == label
        assert all("--plan-only" in a for a in calls)
        assert calls[0][:3] == [str(src), "-o", str(rad_env / "rad" / "m.converting.rad")]
        assert open(path).read() == radconvert.generic_recipe(dense=True, experts=True)
        assert any("plan refused" in l for l in job["log"])

    def test_plan_fails_when_nothing_plans(self, rad_env):
        write(rad_env / "ckpt" / "config.json", b"{}")
        job = {"name": "m", "method": "auto", "log": []}
        with patch.object(radconvert, "_run_tool", return_value=(False, "refused")):
            with pytest.raises(RuntimeError, match="no 4-bit form"):
                radconvert.plan(job, str(rad_env / "ckpt"))

    def test_start_validates(self, rad_env):
        write(rad_env / "rad" / "taken.rad")
        for source, name, method in [("org/m", "bad name", "auto"), ("not a repo", "m", "auto"),
                                     ("/etc", "m", "auto"), ("org/m", "taken", "auto"),
                                     ("org/m", "m", "../x.recipe")]:
            with pytest.raises(ValueError):
                radconvert.start(source, name, method, background=False)

    def test_start_takes_a_pasted_hub_link(self, rad_env):
        job = radconvert.start("https://huggingface.co/Qwen/Qwen3.8-27B/tree/main", "m", background=False)
        assert job["source"] == "Qwen/Qwen3.8-27B"

    def test_start_refuses_while_busy(self, rad_env):
        job = radconvert.start("org/m", "m.rad", background=False)
        assert job["output"] == "rad/m.rad" and job["phase"] == "starting"
        with pytest.raises(RuntimeError):
            radconvert.start("org/m", "m2", background=False)

    def test_finish_renames_on_success(self, rad_env):
        job = radconvert.start("org/m", "m", background=False)
        write(rad_env / "rad" / "m.converting.rad", b"rad")
        radconvert.finish(job, 0, "wrote 1 weight")
        assert (rad_env / "rad" / "m.rad").read_bytes() == b"rad"
        status = radconvert.status()
        assert status["phase"] == "done" and "wrote 1 weight" in status["log"]

    def test_finish_cleans_up_on_failure(self, rad_env):
        job = radconvert.start("org/m", "m", background=False)
        write(rad_env / "rad" / "m.converting.rad")
        write(rad_env / "rad" / "m.converting.rad.journal")
        radconvert.finish(job, 3, "")
        assert not list((rad_env / "rad").glob("m.*"))
        assert radconvert.status()["phase"] == "error"

    def test_recover_fails_an_interrupted_download(self, rad_env):
        job = radconvert.start("org/m", "m", background=False)
        job["phase"] = "downloading"
        radconvert._save(job)
        radconvert.recover()
        assert radconvert.status()["phase"] == "error"
        radconvert.start("org/m", "m", background=False)  # free again

    def test_run_reports_errors(self, rad_env):
        job = radconvert.start("org/m", "m", background=False)
        with patch.object(radconvert, "fetch_source", side_effect=RuntimeError("no .safetensors")):
            radconvert.run(job)
        status = radconvert.status()
        assert status["phase"] == "error" and status["error"] == "no .safetensors"
