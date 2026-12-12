from typing import Optional, Union

from pydantic import BaseModel


class ModelSetup(BaseModel):
    hf_repo: str
    quant: str
    mmproj: str = ""
    symlink_name: str
    original_name: str = ""
    parameters: str
    revision: str = "latest"
    backend: str = "llama"  # "llama" (GGUF via llama-server) or "radiance" (.rad container).
    # "paiton" and "strata" configs are not made here: their panels register them (backend.config
    # PANEL_BACKENDS), because the image or preset holds the weights and there is nothing to fetch.
    gpu: str = "all"  # a GPUS name, "all", or "cpu" (no card: --device none)
    kind: str = "chat"  # "chat", "embedding" or "rerank" (backend.config.KINDS)


class LocalRadSetup(BaseModel):
    """Serve a .rad file under RADIANCE_LOCAL_DIR with the radiance backend."""
    name: str  # the llama-swap model id
    path: str  # relative to /models, e.g. "rad/qwen3.8-27b-w4.rad"
    parameters: str = "{}"  # radiance params JSON, as for /api/setup
    original_name: str = ""  # set when editing: the config this one replaces


class RadConvertReq(BaseModel):
    """Convert a checkpoint into a 4-bit .rad under RADIANCE_LOCAL_DIR."""
    source: str  # a HF repo id (owner/name) or a checkpoint folder under /models
    name: str  # the output file's name, without .rad
    method: str = "auto"  # "auto" (generic 4-bit, round to nearest) or a stock recipe file name


class PaitonSetup(BaseModel):
    """Serve a Paiton image (ghcr.io/eliovp/paiton-vllm-plugin:TAG) as a llama-swap model."""
    name: str  # the llama-swap model id
    image: str = ""  # the image reference; empty means PAITON_IMAGE
    args: str = ""  # entrypoint options, e.g. "--weights 4bit --max-num-seqs 4"
    model: str = ""  # the id the image's own server answers to; empty means the catalogue's
    label: str = ""  # shown in the UI, e.g. "Qwen4-35B-A3B 4-bit"
    original_name: str = ""  # set when editing: the config this one replaces


class PaitonImageReq(BaseModel):
    image: str = ""
    args: str = ""


class StrataSetup(BaseModel):
    name: str  # the llama-swap model id
    preset: str  # a Strata preset saved by stacks/strata/prepare.sh
    label: str = ""  # shown in the UI, e.g. "Qwen3.8-Flash-Next IQ3_XXS"


class StrataApply(BaseModel):
    preset: str
    # None / left out: keep what the preset has.
    context: Optional[Union[str, int]] = None  # e.g. "128k" or 131072
    parallel: Optional[int] = None  # 1-8
    vision: Optional[str] = None  # off | on | gpu | cpu
    kv: Optional[str] = None  # int8 | q4_0 | k8v4 | fp16
    drafting: Optional[str] = None  # auto | mtp | dflash2 | off
    tune: Optional[str] = None  # quick | thorough | skip
    retune: bool = False
    extra: dict = {}  # Advanced: engine flag or STRATA_* variable -> value ("off" removes a flag)


class RevisionDeleteReq(BaseModel):
    repo: str
    revision: str


class PowerLimitReq(BaseModel):
    gpu: str  # a GPU_PCI name, e.g. "r9700"
    watts: Optional[int] = None  # None resets the card to its factory default
