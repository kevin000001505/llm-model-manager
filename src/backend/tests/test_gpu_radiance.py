import os
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi import HTTPException

from backend.api import get_gpus, get_quants, validate_placement
from backend.config import parse_gpus
from backend.hf_hub import pre_flight_size
from backend.models import ModelSetup
from backend.sync import radiance_config, restart_llama_swap, sync_system

GPUS = {"r9700": "Vulkan0", "card2": "Vulkan1"}


def cache_with(*repos):
    """A scan_cache_dir result: repos given as (repo_id, sha, [file names])."""
    cache = MagicMock()
    cache.repos = []
    for repo_id, sha, names in repos:
        repo = MagicMock(repo_id=repo_id)
        rev = MagicMock(commit_hash=sha)
        rev.files = []
        for n in names:
            f = MagicMock(file_path=f"/models/.cache/{repo_id}/{n}")
            f.file_name = n
            rev.files.append(f)
        repo.revisions = [rev]
        cache.repos.append(repo)
    return cache


def gguf(name, gpu="all", params=None, quant="Q4_K_M"):
    return name, {
        "repo": f"test/{name}", "quant": quant, "mmproj": "", "params": params or {},
        "status": "ready", "revision": f"sha-{name}", "backend": "llama", "gpu": gpu,
    }


def rad(name, params=None):
    return name, {
        "repo": f"test/{name}", "quant": f"{name}.rad", "mmproj": "", "params": params or {},
        "status": "ready", "revision": f"sha-{name}", "backend": "radiance", "gpu": "r9700",
    }


def run_sync(tmp_state_dir, configs, gpus=GPUS, models_host="/opt/models", radiance_gpu="r9700"):
    """sync_system over configs (name, data) pairs; returns the written config.yaml."""
    os.makedirs(tmp_state_dir / ".cache", exist_ok=True)
    state = dict(configs)
    repos = []
    for name, data in configs:
        fname = data["quant"] if data["backend"] == "radiance" else f"model-{data['quant']}.gguf"
        repos.append((data["repo"], data["revision"], [fname]))
    with patch("huggingface_hub.scan_cache_dir", return_value=cache_with(*repos)), \
            patch("backend.config.GPUS", gpus), \
            patch("backend.config.MODELS_HOST", models_host), \
            patch("backend.config.RADIANCE_GPU", radiance_gpu), \
            patch("backend.config.RADIANCE_GROUPS", ["992", "44"]):
        sync_system(state, restart=False)
    with open(tmp_state_dir / "config.yaml") as f:
        return yaml.safe_load(f), state


class TestParseGpus:
    def test_parses_in_order(self):
        assert list(parse_gpus("r9700:Vulkan0, card2:Vulkan1").items()) == [("r9700", "Vulkan0"), ("card2", "Vulkan1")]

    def test_empty_is_no_gpus(self):
        assert parse_gpus("") == {}

    @pytest.mark.parametrize("spec", ["r9700", ":Vulkan0", "all:Vulkan0"])
    def test_rejects_bad_entries(self, spec):
        with pytest.raises(ValueError):
            parse_gpus(spec)


class TestLlamaPlacement:
    def test_pins_config_to_its_gpu(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("small", gpu="card2")])
        assert "--device Vulkan1 " in cfg["models"]["small-Q4_K_M"]["cmd"]

    def test_all_gpus_lists_every_device(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("big")])
        assert "--device Vulkan0,Vulkan1 " in cfg["models"]["big-Q4_K_M"]["cmd"]

    def test_params_device_wins(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("own", gpu="card2", params={"dev": "Vulkan0"})])
        cmd = cfg["models"]["own-Q4_K_M"]["cmd"]
        assert "--device" not in cmd
        assert "-dev Vulkan0" in cmd

    def test_metrics_endpoint_on(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("a"), gguf("b", params={"metrics": False})], gpus={})
        assert cfg["models"]["a-Q4_K_M"]["cmd"].count("--metrics") == 1
        assert "--metrics" not in cfg["models"]["b-Q4_K_M"]["cmd"]

    def test_no_gpus_keeps_old_config(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("a", gpu="card2"), gguf("b")], gpus={})
        assert "--device" not in cfg["models"]["a-Q4_K_M"]["cmd"]
        assert "routing" not in cfg

    def test_unknown_gpu_falls_back_to_all(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("gone", gpu="old-card")])
        assert "--device Vulkan0,Vulkan1 " in cfg["models"]["gone-Q4_K_M"]["cmd"]


class TestMatrixRouting:
    def test_one_model_per_gpu_and_all_alone(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [
            gguf("r1", gpu="r9700"), gguf("r2", gpu="r9700"), gguf("b1", gpu="card2"), gguf("both"),
        ])
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert cfg["routing"]["router"]["use"] == "matrix"
        assert matrix["vars"] == {"m0": "r1-Q4_K_M", "m1": "r2-Q4_K_M", "m2": "b1-Q4_K_M"}
        assert matrix["sets"] == {"gpus": "(m0 | m1) & (m2)"}
        assert "both-Q4_K_M" not in matrix["vars"].values()

    def test_no_routing_when_one_gpu_used(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("r1", gpu="r9700"), gguf("both")])
        assert "routing" not in cfg


class TestRadiance:
    def test_writes_container_entry(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [rad("qwen27", params={"tp": 1, "kv-cache-dtype": "fp8"})])
        entry = cfg["models"]["qwen27"]
        cmd = entry["cmd"]
        assert cmd.startswith("sh -c 'docker rm -f radiance-qwen27 >/dev/null 2>&1; exec docker run ")
        for part in ("--name radiance-qwen27", "--network llm-llama-net", "--device /dev/kfd",
                     "--group-add 992 --group-add 44", "-v /opt/models:/models:ro",
                     "stilldeadcode/radiance:latest --config /models/served/qwen27.radiance.yaml >"):
            assert part in cmd
        # radiance 2.x rejects the pre-2.0 flags: everything goes through --config.
        assert "--model" not in cmd and "--tp" not in cmd and "--port" not in cmd
        assert entry["cmdStop"] == "docker stop -t 60 radiance-qwen27"
        assert entry["proxy"] == "http://radiance-qwen27:8000"
        assert cfg["healthCheckTimeout"] == 900
        assert os.path.islink(tmp_state_dir / "qwen27.rad")
        written = yaml.safe_load((tmp_state_dir / "qwen27.radiance.yaml").read_text())
        assert written == {
            "server": {"host": "0.0.0.0", "port": 8000},
            "models": {"qwen27": {"tp": 1, "kv-cache-dtype": "fp8", "model": "/models/served/qwen27.rad"}},
        }

    def test_stale_radiance_yaml_removed(self, tmp_state_dir):
        run_sync(tmp_state_dir, [rad("qwen27")])
        run_sync(tmp_state_dir, [gguf("r1")])
        assert not (tmp_state_dir / "qwen27.radiance.yaml").exists()

    def test_shares_r9700_with_llama_configs(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [rad("qwen27"), gguf("r1", gpu="r9700"), gguf("b1", gpu="card2")])
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert matrix["vars"] == {"m0": "qwen27", "m1": "r1-Q4_K_M", "m2": "b1-Q4_K_M"}
        assert matrix["sets"] == {"gpus": "(m0 | m1) & (m2)"}

    def test_skipped_without_models_host(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [rad("qwen27")], models_host="")
        assert cfg["models"] == {}
        assert "healthCheckTimeout" not in cfg

    def test_missing_rad_file_marks_missing(self, tmp_state_dir):
        name, data = rad("qwen27")
        os.makedirs(tmp_state_dir / ".cache", exist_ok=True)
        state = {name: data}
        cache = cache_with((data["repo"], data["revision"], ["README.md"]))
        with patch("huggingface_hub.scan_cache_dir", return_value=cache), \
                patch("backend.config.MODELS_HOST", "/opt/models"):
            sync_system(state, restart=False)
        assert state[name]["status"] == "missing"

    def test_config_sections_and_model_keys(self):
        doc = radiance_config("q", {
            "tp": 2, "draft-coupling": False, "chat-template-kwargs": {"enable_thinking": False},
            "memory": {"gpu-headroom-mib": 512}, "scheduler": {"warm-up": False}, "cards": [0, 1],
            "server": {"log": "debug", "port": 9999, "host": "127.0.0.1"},
            "rpc": True, "model": "/elsewhere.rad", "port": 1,
        })
        assert doc["server"] == {"log": "debug", "host": "0.0.0.0", "port": 8000}
        assert doc["memory"] == {"gpu-headroom-mib": 512}
        assert doc["scheduler"] == {"warm-up": False}
        assert doc["cards"] == [0, 1]
        assert doc["models"] == {"q": {
            "tp": 2, "draft-coupling": False, "chat-template-kwargs": {"enable_thinking": False},
            "model": "/models/served/q.rad",
        }}

    @pytest.mark.parametrize("params", [[1, 2], {"memory": 4096}, {"server": "x"}])
    def test_config_rejects_bad_shapes(self, params):
        with pytest.raises(ValueError):
            radiance_config("q", params)

    @patch("backend.sync.docker_sdk")
    def test_restart_stops_radiance_first(self, mock_docker):
        client = MagicMock()
        rad_box, strata_box, paiton_box = MagicMock(), MagicMock(), MagicMock()
        client.containers.list.side_effect = lambda filters: {
            "llm-model-manager.radiance=1": [rad_box], "llm-model-manager.strata=1": [strata_box],
            "llm-model-manager.paiton=1": [paiton_box],
        }[filters["label"]]
        mock_docker.from_env.return_value = client
        restart_llama_swap()
        rad_box.stop.assert_called_once_with(timeout=60)
        strata_box.stop.assert_called_once_with(timeout=120)
        paiton_box.stop.assert_called_once_with(timeout=120)
        client.containers.get.return_value.restart.assert_called_once()


class TestRadianceFiles:
    @patch("backend.hf_hub.HfApi")
    def test_pre_flight_size_counts_the_rad_file(self, mock_api_class):
        files = []
        for name, size in (("q.rad", 19_000), ("README.md", 4), ("other.rad", 7)):
            f = MagicMock(size=size)
            f.rfilename = name
            files.append(f)
        mock_api_class.return_value.model_info.return_value = MagicMock(siblings=files)
        assert pre_flight_size("x/y", "sha", "q.rad", "") == 19_000

    @patch("huggingface_hub.HfApi")
    @pytest.mark.asyncio
    async def test_get_quants_lists_rads(self, mock_api_class):
        f = MagicMock(size=19_000_000_000)
        f.rfilename = "qwen3.8-27b-mxfp4.rad"
        mock_api_class.return_value.model_info.return_value = MagicMock(siblings=[f])
        result = await get_quants("StillDeadcode/qwen3.8-27b-mxfp4")
        assert result["quants"] == []
        assert [r["name"] for r in result["rads"]] == ["qwen3.8-27b-mxfp4.rad"]


def setup_req(**kw):
    base = dict(hf_repo="a/b", quant="Q4_K_M", symlink_name="m", parameters="{}")
    base.update(kw)
    return ModelSetup(**base)


class TestValidatePlacement:
    @pytest.fixture(autouse=True)
    def gpus(self):
        # dev.sh test loads .env, so pin every backend setting get_gpus reports.
        with patch("backend.config.GPUS", GPUS), patch("backend.config.RADIANCE_GPU", "r9700"), \
                patch("backend.config.DEFAULT_BACKEND", "paiton"), \
                patch("backend.config.DEFAULT_FORM_BACKEND", "radiance"), \
                patch("backend.config.DEFAULT_GPU", "r9700"), \
                patch("backend.config.MODELS_HOST", "/opt/models"), \
                patch("backend.config.STRATA_DATA_HOST", ""), patch("backend.config.STRATA_GPU", ""), \
                patch("backend.config.PAITON_CACHE_HOST", ""), patch("backend.config.PAITON_GPU", ""):
            yield

    def test_radiance_forced_onto_its_gpu(self):
        req = setup_req(backend="radiance", quant="q.rad", gpu="card2", mmproj="F16")
        validate_placement(req)
        assert (req.gpu, req.mmproj) == ("r9700", "")

    @pytest.mark.parametrize("kw", [
        dict(backend="vllm"),
        dict(backend="radiance", quant="Q4_K_M"),
        dict(backend="llama", quant="q.rad"),
        dict(gpu="rtx"),
        dict(backend="radiance", quant="q.rad", symlink_name="has space"),
    ])
    def test_rejects(self, kw):
        with pytest.raises(HTTPException) as e:
            validate_placement(setup_req(**kw))
        assert e.value.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("env,expected", [
        (dict(MODELS_HOST=""), {"backend": "llama", "gpu": "r9700"}),
        (dict(DEFAULT_GPU="card2"), {"backend": "radiance", "gpu": "card2"}),
        (dict(DEFAULT_GPU="gone"), {"backend": "radiance", "gpu": "r9700"}),
        (dict(DEFAULT_GPU="gone", RADIANCE_GPU=""), {"backend": "radiance", "gpu": "all"}),
        (dict(DEFAULT_FORM_BACKEND="llama"), {"backend": "llama", "gpu": "r9700"}),
        (dict(DEFAULT_FORM_BACKEND="vllm"), {"backend": "llama", "gpu": "r9700"}),
        # DEFAULT_BACKEND is the box's engine, which the HF form may not be able to make.
        (dict(DEFAULT_BACKEND="paiton"), {"backend": "radiance", "gpu": "r9700"}),
        (dict(GPUS={}), {"backend": "radiance", "gpu": "all"}),
    ])
    async def test_form_defaults(self, env, expected):
        with patch.multiple("backend.config", **env):
            defaults = (await get_gpus())["defaults"]
        assert {k: v for k, v in defaults.items() if k != "engine"} == expected

    def test_radiance_off_without_models_host(self):
        with patch("backend.config.MODELS_HOST", ""):
            with pytest.raises(HTTPException):
                validate_placement(setup_req(backend="radiance", quant="q.rad"))

    def test_cpu_placement_accepted(self):
        req = setup_req(gpu="cpu", kind="embedding")
        validate_placement(req)
        assert (req.gpu, req.kind) == ("cpu", "embedding")

    def test_cpu_placement_accepted_without_gpus(self):
        """A CPU config must be deployable on a box where GPUS names nothing."""
        with patch("backend.config.GPUS", {}):
            req = setup_req(gpu="cpu", kind="rerank")
            validate_placement(req)
            assert req.gpu == "cpu"

    def test_kind_defaults_to_chat(self):
        assert setup_req().kind == "chat"

    def test_radiance_forced_back_to_chat(self):
        """radiance serves chat models only; it has no embedding or rerank endpoint."""
        req = setup_req(backend="radiance", quant="q.rad", kind="embedding")
        validate_placement(req)
        assert req.kind == "chat"

    def test_embedding_on_a_gpu_is_allowed(self):
        """kind only picks the default placement: a big embedder indexes faster on a card."""
        req = setup_req(gpu="card2", kind="embedding")
        validate_placement(req)
        assert req.gpu == "card2"

    @pytest.mark.parametrize("kind", ["decision", "", "CHAT"])
    def test_rejects_unknown_kind(self, kind):
        with pytest.raises(HTTPException) as e:
            validate_placement(setup_req(kind=kind))
        assert e.value.status_code == 400

    @pytest.mark.asyncio
    async def test_get_gpus(self):
        assert await get_gpus() == {
            "defaults": {"backend": "radiance", "gpu": "r9700", "engine": "paiton"},
            "gpus": [{"name": "r9700", "device": "Vulkan0"}, {"name": "card2", "device": "Vulkan1"}],
            "cpu": "cpu",
            "kinds": [
                {"name": "chat", "gpu": "all"},
                {"name": "embedding", "gpu": "cpu"},
                {"name": "rerank", "gpu": "cpu"},
            ],
            "radiance": {"enabled": True, "gpu": "r9700"},
            "strata": {"enabled": False, "gpu": "all"},
            "paiton": {"enabled": False, "gpu": "all"},
        }


def cpu_gguf(name, params=None, quant="Q8_0", kind="embedding"):
    """A config on the CPU placement: no card, --device none, co-runs with everything."""
    return name, {
        "repo": f"test/{name}", "quant": quant, "mmproj": "", "params": params or {},
        "status": "ready", "revision": f"sha-{name}", "backend": "llama", "gpu": "cpu",
        "kind": kind,
    }


class TestCpuPlacement:
    def test_passes_device_none(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [cpu_gguf("embed")])
        assert "--device none " in cfg["models"]["embed-Q8_0"]["cmd"]

    def test_device_none_without_gpus_configured(self, tmp_state_dir):
        """GPU_CPU holds no card, so it does not depend on GPUS naming one."""
        cfg, _ = run_sync(tmp_state_dir, [cpu_gguf("embed")], gpus={})
        assert "--device none " in cfg["models"]["embed-Q8_0"]["cmd"]

    def test_params_device_still_wins(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [cpu_gguf("embed", params={"dev": "Vulkan0"})])
        cmd = cfg["models"]["embed-Q8_0"]["cmd"]
        assert "--device" not in cmd
        assert "-dev Vulkan0" in cmd

    def test_survives_gpus_being_unset(self, tmp_state_dir):
        """An unknown GPU name degrades to GPU_ALL; "cpu" must not, or the model lands on a card."""
        cfg, _ = run_sync(tmp_state_dir, [cpu_gguf("embed"), gguf("chat")], gpus={})
        assert "--device none " in cfg["models"]["embed-Q8_0"]["cmd"]

    def test_embedding_flags_come_from_params(self, tmp_state_dir):
        """kind picks what the form suggests; the params box stays the only source of flags."""
        cfg, _ = run_sync(tmp_state_dir, [cpu_gguf("embed", params={"embedding": True, "ngl": 0, "ub": 2048})])
        cmd = cfg["models"]["embed-Q8_0"]["cmd"]
        assert "--embedding" in cmd and "-ngl 0" in cmd and "-ub 2048" in cmd


class TestCpuRouting:
    def test_runs_beside_every_gpu_set(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [
            gguf("r1", gpu="r9700"), gguf("b1", gpu="card2"), cpu_gguf("embed"),
        ])
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert matrix["vars"] == {"m0": "r1-Q4_K_M", "m1": "b1-Q4_K_M", "m2": "embed-Q8_0"}
        assert matrix["sets"] == {"gpus": "(m0) & (m1) & m2"}

    def test_routing_emitted_for_one_busy_gpu(self, tmp_state_dir):
        """Without a CPU config this returns None; the CPU config is what has to be expressed."""
        cfg, _ = run_sync(tmp_state_dir, [gguf("r1", gpu="r9700"), cpu_gguf("embed")])
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert matrix["sets"] == {"gpus": "(m0) & m1"}

    def test_all_gpus_config_gets_a_set_so_it_cannot_swap_the_cpu_one(self, tmp_state_dir):
        """A model in no set "can only run on its own", which would evict the embedding model."""
        cfg, _ = run_sync(tmp_state_dir, [gguf("big"), cpu_gguf("embed")], gpus={})
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert matrix["vars"] == {"m0": "embed-Q8_0", "m1": "big-Q4_K_M"}
        assert matrix["sets"] == {"all_gpus": "(m1) & m0"}

    def test_all_gpus_configs_stay_exclusive_of_each_other(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("a"), gguf("b"), cpu_gguf("embed")], gpus={})
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        # "|" keeps a and b alternatives: both span every card, so they never co-run.
        assert matrix["sets"] == {"all_gpus": "(m1 | m2) & m0"}

    def test_pinned_and_all_gpus_configs_get_separate_sets(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("r1", gpu="r9700"), gguf("big"), cpu_gguf("embed")])
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert matrix["sets"] == {"gpus": "(m0) & m1", "all_gpus": "(m2) & m1"}

    def test_two_cpu_configs_run_together(self, tmp_state_dir):
        """An embedder and a reranker both on the CPU must not swap each other out."""
        cfg, _ = run_sync(tmp_state_dir, [cpu_gguf("embed"), cpu_gguf("rr", kind="rerank")], gpus={})
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert matrix["sets"] == {"cpu": "m0 & m1"}

    def test_no_routing_without_a_cpu_config(self, tmp_state_dir):
        cfg, _ = run_sync(tmp_state_dir, [gguf("a"), gguf("b")], gpus={})
        assert "routing" not in cfg
