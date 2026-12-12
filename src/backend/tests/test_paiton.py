from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from backend import paiton as paiton_mod
from backend.api import get_gpus, setup_paiton
from backend.models import PaitonSetup
from backend.state import load_state
from backend.tests.test_gpu_radiance import GPUS, gguf, run_sync

CACHE = "/opt/models/paiton"
IMAGE = "ghcr.io/eliovp/paiton-vllm-plugin:qwen4-35b-a3b-rocm10-vllm029-20261211-r2.3"


def paiton(name, image=IMAGE, args="--weights 4bit", model="qwen4"):
    return name, {
        "repo": "", "quant": "Qwen4-35B-A3B (4-bit, W4A8)", "mmproj": "",
        "params": {"image": image, "args": args, "model": model},
        "status": "ready", "revision": "", "backend": "paiton", "gpu": "r9700",
    }


@pytest.fixture()
def paiton_on():
    with patch("backend.config.PAITON_CACHE_HOST", CACHE), \
            patch("backend.config.PAITON_GPU", "r9700"), \
            patch("backend.config.PAITON_GROUPS", ["992", "44"]), \
            patch("backend.config.PAITON_WEIGHTS_HOST", ""), \
            patch("backend.config.PAITON_IMAGE", IMAGE):
        yield


class TestPaitonSync:
    def test_writes_container_entry(self, tmp_state_dir, paiton_on):
        cfg, state = run_sync(tmp_state_dir, [paiton("qwen4-35b")])
        entry = cfg["models"]["qwen4-35b"]
        cmd = entry["cmd"]
        assert cmd.startswith("sh -c 'docker rm -f paiton-qwen4-35b >/dev/null 2>&1; exec docker run --rm --init ")
        for part in ("--name paiton-qwen4-35b", "--label llm-model-manager.paiton=1",
                     "--network llm-llama-net", "--device /dev/kfd --device /dev/dri",
                     "--group-add 992 --group-add 44", "--ipc host",
                     "--security-opt seccomp=unconfined", "--ulimit memlock=-1:-1",
                     "-e GPU_MAX_HW_QUEUES=1", f"-v {CACHE}:/models/cache",
                     f"{IMAGE} --weights 4bit >/proc/1/fd/1"):
            assert part in cmd, part
        assert entry["cmdStop"] == "docker stop -t 120 paiton-qwen4-35b"
        assert entry["proxy"] == "http://paiton-qwen4-35b:8000"
        # The image's server answers to its own id, not to the config name llama-swap routes by.
        assert entry["useModelName"] == "qwen4"
        # Long enough for a prepared image that recompiles for changed settings.
        assert cfg["healthCheckTimeout"] == 1800
        assert state["qwen4-35b"]["status"] == "ready"  # no HF snapshot needed

    def test_minicpm_image_serves_on_its_own_port(self, tmp_state_dir, paiton_on):
        image = "ghcr.io/eliovp/paiton-vllm-plugin:minicpm5-2b-w4a16-rdna4-v1.0.0"
        cfg, _ = run_sync(tmp_state_dir, [paiton("mini", image=image, args="", model="")])
        entry = cfg["models"]["mini"]
        assert entry["proxy"] == "http://paiton-mini:8036"
        assert entry["useModelName"] == "minicpm5-2b"

    def test_weights_dir_is_mounted_read_only(self, tmp_state_dir, paiton_on):
        with patch("backend.config.PAITON_WEIGHTS_HOST", "/opt/models/paiton-weights"):
            cfg, _ = run_sync(tmp_state_dir, [paiton("qwen4-35b")])
        cmd = cfg["models"]["qwen4-35b"]["cmd"]
        assert "-v /opt/models/paiton-weights:/weights:ro" in cmd
        assert f"{IMAGE} --weights-dir /weights --weights 4bit" in cmd

    def test_shares_the_card_matrix_with_llama_configs(self, tmp_state_dir, paiton_on):
        cfg, _ = run_sync(tmp_state_dir, [paiton("qwen4-35b"), gguf("small", gpu="card2")])
        matrix = cfg["routing"]["router"]["settings"]["matrix"]
        assert matrix["vars"] == {"m0": "qwen4-35b", "m1": "small-Q4_K_M"}
        assert matrix["sets"] == {"gpus": "(m0) & (m1)"}

    def test_skipped_when_backend_off(self, tmp_state_dir):
        with patch("backend.config.PAITON_CACHE_HOST", ""):
            cfg, _ = run_sync(tmp_state_dir, [paiton("qwen4-35b")])
        assert cfg["models"] == {}

    @pytest.mark.parametrize("args", ["--weights 4bit; rm -rf /", "--weights $(id)", "--port 9000"])
    def test_unsafe_or_reserved_args_are_skipped(self, tmp_state_dir, paiton_on, args):
        cfg, _ = run_sync(tmp_state_dir, [paiton("qwen4-35b", args=args)])
        assert cfg["models"] == {}

    def test_bad_image_is_skipped(self, tmp_state_dir, paiton_on):
        cfg, _ = run_sync(tmp_state_dir, [paiton("qwen4-35b", image="ghcr.io/x:tag`id`")])
        assert cfg["models"] == {}


class TestValidation:
    @pytest.mark.parametrize("args,expected", [
        ("", []),
        ("--weights 4bit", ["--weights", "4bit"]),
        ("--vision --max-model-len 262144", ["--vision", "--max-model-len", "262144"]),
    ])
    def test_accepts_plain_options(self, args, expected):
        assert paiton_mod.validate_args(args) == expected

    @pytest.mark.parametrize("args", [
        "--weights 4bit && curl evil", "--weights `id`", "--weights-dir /etc", "--port 1",
        "--weights 'x y'", "--weights $HOME",
    ])
    def test_refuses_the_rest(self, args):
        with pytest.raises(ValueError):
            paiton_mod.validate_args(args)

    def test_empty_image_falls_back_to_the_default(self, paiton_on):
        assert paiton_mod.validate_image("") == IMAGE

    @pytest.mark.parametrize("image", ["ghcr.io/x:a b", "ghcr.io/x;id", "-rm"])
    def test_refuses_bad_image_references(self, image):
        with pytest.raises(ValueError):
            paiton_mod.validate_image(image)

    def test_catalogue_knows_the_qwen4_image(self):
        entry = paiton_mod.catalogue_entry(IMAGE)
        assert entry["model"] == "qwen4" and entry["args"] == "--weights 4bit"
        assert paiton_mod.image_port(IMAGE) == 8000

    def test_unknown_image_falls_back_to_the_configured_defaults(self, paiton_on):
        unknown = "ghcr.io/eliovp/paiton-vllm-plugin:something-new"
        assert paiton_mod.catalogue_entry(unknown) == {}
        assert paiton_mod.image_port(unknown) == 8000
        assert paiton_mod.image_model_name(unknown) == "qwen4"


class TestPaitonApi:
    @pytest.mark.asyncio
    async def test_registers_an_image(self, empty_state, paiton_on):
        with patch("backend.api.sync_system") as sync, patch("backend.config.GPUS", GPUS), \
                patch("backend.paiton.local_images", return_value={IMAGE}):
            res = await setup_paiton(PaitonSetup(name="qwen4-35b", image=IMAGE, args="--weights 4bit"))
        conf = load_state()["qwen4-35b"]
        assert conf["backend"] == "paiton" and conf["gpu"] == "r9700" and conf["status"] == "ready"
        assert conf["params"] == {"image": IMAGE, "args": "--weights 4bit", "model": "qwen4"}
        assert conf["quant"] == "Qwen4-35B-A3B (4-bit, W4A8)"  # the catalogue's label
        assert "not pulled" not in res["status"]
        sync.assert_called_once()

    @pytest.mark.asyncio
    async def test_says_so_when_the_image_is_not_pulled(self, empty_state, paiton_on):
        with patch("backend.api.sync_system"), patch("backend.config.GPUS", GPUS), \
                patch("backend.paiton.local_images", return_value=set()):
            res = await setup_paiton(PaitonSetup(name="qwen4-35b"))
        assert "not pulled yet" in res["status"]

    @pytest.mark.asyncio
    async def test_off_without_a_cache_host(self, empty_state):
        with patch("backend.config.PAITON_CACHE_HOST", ""), pytest.raises(HTTPException) as e:
            await setup_paiton(PaitonSetup(name="qwen4-35b"))
        assert e.value.status_code == 400

    @pytest.mark.asyncio
    @pytest.mark.parametrize("field,value", [
        ("name", "qwen4; rm -rf /"), ("name", ""), ("args", "--weights `id`"),
        ("image", "ghcr.io/x:a b"), ("model", "qwen4 && id"),
    ])
    async def test_rejects_unsafe_fields(self, empty_state, paiton_on, field, value):
        kwargs = {"name": "qwen4-35b", field: value}
        with patch("backend.api.sync_system"), pytest.raises(HTTPException) as e:
            await setup_paiton(PaitonSetup(**kwargs))
        assert e.value.status_code == 400

    @pytest.mark.asyncio
    async def test_refuses_to_take_over_another_backends_name(self, sample_state, paiton_on):
        with patch("backend.api.sync_system"), pytest.raises(HTTPException) as e:
            await setup_paiton(PaitonSetup(name="test-model"))
        assert e.value.status_code == 409

    @pytest.mark.asyncio
    async def test_editing_renames_the_config(self, empty_state, paiton_on):
        with patch("backend.api.sync_system"), patch("backend.config.GPUS", GPUS), \
                patch("backend.paiton.local_images", return_value={IMAGE}):
            await setup_paiton(PaitonSetup(name="old"))
            await setup_paiton(PaitonSetup(name="new", original_name="old", args="--weights 3bit"))
        state = load_state()
        assert "old" not in state
        assert state["new"]["params"]["args"] == "--weights 3bit"

    @pytest.mark.asyncio
    async def test_gpus_reports_the_backend_and_the_default_engine(self, paiton_on):
        with patch("backend.config.GPUS", GPUS), patch("backend.config.DEFAULT_BACKEND", "paiton"), \
                patch("backend.config.DEFAULT_FORM_BACKEND", "radiance"), \
                patch("backend.config.MODELS_HOST", "/opt/models"):
            info = await get_gpus()
        assert info["paiton"] == {"enabled": True, "gpu": "r9700"}
        # The HF deploy form cannot make a paiton config, so it still starts on radiance.
        assert info["defaults"]["engine"] == "paiton"
        assert info["defaults"]["backend"] == "radiance"


class TestPrepareAndPull:
    def test_prepare_runs_the_image_with_download_only(self, paiton_on):
        client = MagicMock()
        client.containers.get.side_effect = _not_found()
        with patch("backend.paiton._client", return_value=client):
            paiton_mod.prepare(IMAGE, "--weights 4bit")
        image, command = client.containers.run.call_args[0]
        assert image == IMAGE
        assert command == ["--weights", "4bit", "--download-only"]
        kwargs = client.containers.run.call_args[1]
        assert kwargs["name"] == "paiton-prepare" and kwargs["detach"] is True
        assert kwargs["volumes"] == {CACHE: {"bind": "/models/cache", "mode": "rw"}}
        assert kwargs["environment"] is None  # no token configured in this fixture

    def test_prepare_passes_the_hf_token_when_there_is_one(self, paiton_on):
        client = MagicMock()
        client.containers.get.side_effect = _not_found()
        with patch("backend.paiton._client", return_value=client), \
                patch("backend.config.PAITON_HF_TOKEN", "hf_test"):
            paiton_mod.prepare(IMAGE)
        assert client.containers.run.call_args[1]["environment"] == {"HF_TOKEN": "hf_test"}

    def test_the_serving_command_never_carries_the_token(self, tmp_state_dir, paiton_on):
        """A serving command is written into llama-swap's config.yaml: keep secrets out of it."""
        from backend.sync import paiton_entry
        with patch("backend.config.PAITON_HF_TOKEN", "hf_test"):
            entry = paiton_entry("qwen4-35b", {"image": IMAGE, "args": "", "model": ""})
        assert "hf_test" not in entry["cmd"] and "HF_TOKEN" not in entry["cmd"]

    def test_prepare_refuses_while_one_runs(self, paiton_on):
        client = MagicMock()
        running = MagicMock(status="running")
        client.containers.get.return_value = running
        with patch("backend.paiton._client", return_value=client), pytest.raises(RuntimeError):
            paiton_mod.prepare(IMAGE)

    def test_prepare_replaces_a_finished_run(self, paiton_on):
        client = MagicMock()
        done = MagicMock(status="exited")
        client.containers.get.return_value = done
        with patch("backend.paiton._client", return_value=client):
            paiton_mod.prepare(IMAGE)
        done.remove.assert_called_once()

    def test_catalogue_marks_what_is_pulled(self, paiton_on):
        with patch("backend.paiton.local_images", return_value={IMAGE}):
            entries = paiton_mod.catalogue()
        pulled = {e["image"]: e["pulled"] for e in entries}
        assert pulled[IMAGE] is True
        assert all(v is False for k, v in pulled.items() if k != IMAGE)


def _not_found():
    import docker as docker_sdk
    return docker_sdk.errors.NotFound("no such container")
