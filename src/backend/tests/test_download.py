from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.download import process_model
from backend.hf_hub import matching_files
from backend.models import ModelSetup
from backend.state import load_state


def _files(*names):
    return [SimpleNamespace(rfilename=n) for n in names]


def _names(files):
    return [f.rfilename for f in files]


class TestMatchingFiles:
    def test_matches_lowercase_filename_for_uppercase_quant(self):
        files = _files("translategemma-27b-it-q6_k.gguf", "README.md")
        assert _names(matching_files(files, "Q6_K", "")) == ["translategemma-27b-it-q6_k.gguf"]

    def test_matches_all_shards(self):
        files = _files("m-q8_0-00001-of-00002.gguf", "m-q8_0-00002-of-00002.gguf", "m-Q4_K_M.gguf")
        assert _names(matching_files(files, "Q8_0", "")) == [
            "m-q8_0-00001-of-00002.gguf",
            "m-q8_0-00002-of-00002.gguf",
        ]

    def test_does_not_match_longer_quant(self):
        # Q4_K must not pick up Q4_K_M files.
        files = _files("m-Q4_K_M.gguf", "m-Q4_K.gguf")
        assert _names(matching_files(files, "Q4_K", "")) == ["m-Q4_K.gguf"]

    def test_mmproj_case_insensitive(self):
        files = _files("m-Q6_K.gguf", "mmproj-m-f16.gguf", "mmproj-m-bf16.gguf")
        assert _names(matching_files(files, "Q6_K", "F16")) == ["m-Q6_K.gguf", "mmproj-m-f16.gguf"]

    def test_radiance_matches_exact_filename(self):
        files = _files("model.rad", "other.rad")
        assert _names(matching_files(files, "model.rad", "")) == ["model.rad"]


def _req(**kw):
    return ModelSetup(
        hf_repo="test/download", quant="Q5_K_M", symlink_name="downloading-model",
        parameters="{}", revision="deadbeef1234", **kw,
    )


class TestProcessModelPatterns:
    def test_downloads_exact_lowercase_filenames(self, download_state, tmp_state_dir):
        captured = {}

        def fake_popen(cmd, **_):
            with open(cmd[1]) as f:
                captured["script"] = f.read()
            raise OSError("stop after writing script")

        with patch("backend.download.CACHE_DIR", str(tmp_state_dir / ".cache")), \
             patch("backend.download.download_filenames", return_value=["m-q5_k_m.gguf", "m[v2]-q5_k_m.gguf"]), \
             patch("backend.download.subprocess.Popen", side_effect=fake_popen):
            process_model(_req())

        assert "allow_patterns=['m-q5_k_m.gguf', 'm[[]v2]-q5_k_m.gguf']" in captured["script"]

    def test_errors_when_no_file_matches(self, download_state, tmp_state_dir):
        popen = MagicMock()
        with patch("backend.download.download_filenames", return_value=[]), \
             patch("backend.download.subprocess.Popen", popen):
            process_model(_req())

        popen.assert_not_called()
        entry = load_state()["downloading-model"]
        assert entry["status"] == "error"
        assert "No files" in entry["error_msg"]
