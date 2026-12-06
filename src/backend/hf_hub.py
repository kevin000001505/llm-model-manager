import logging
import re

from huggingface_hub import HfApi

from backend.config import QUANT_REGEX, RADIANCE_EXT

log = logging.getLogger(__name__)

_HF_URL = re.compile(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co|hf\.co)/", re.IGNORECASE)


def normalize_repo(repo: str) -> str:
    """Turn a pasted Hugging Face link into the `owner/name` id the Hub API takes.

    `https://huggingface.co/owner/name/tree/main` -> `owner/name`; a bare id passes through.
    """
    repo = repo.strip()
    if not _HF_URL.match(repo):
        return repo.strip("/")
    path = _HF_URL.sub("", repo).split("?", 1)[0].split("#", 1)[0]
    parts = [p for p in path.split("/") if p]
    if parts and parts[0] == "models":
        parts = parts[1:]
    return "/".join(parts[:2])


def resolve_sha(repo: str, ref: str = "main") -> str:
    """Resolve a repo ref (branch/tag/SHA) to a concrete commit SHA. Raises on failure."""
    api = HfApi(token=None)
    info = api.model_info(repo, revision=ref)
    return info.sha


def get_branches(repo: str) -> list:
    """List available branches for a repo."""
    api = HfApi(token=None)
    refs = api.list_repo_refs(repo, repo_type="model")
    return [r.name for r in refs.branches]


def get_commits(repo: str, limit: int = 50, revision: str = "main") -> list:
    log.info(f"get_commits: fetching for {repo}, limit={limit}, revision={revision}")
    api = HfApi(token=None)
    log.info(f"get_commits: HfApi created, calling list_repo_commits")
    commits = list(api.list_repo_commits(repo, repo_type="model", revision=revision))[:limit]
    log.info(f"get_commits: got {len(commits)} commits")
    result = []
    for c in commits:
        msg = ""
        if hasattr(c, "short_commit_message") and c.short_commit_message:
            msg = c.short_commit_message
        elif hasattr(c, "message") and c.message:
            msg = c.message.split("\n", 1)[0][:120]
        # committer_timestamp is a float (epoch seconds) or datetime
        ts = getattr(c, "committer_timestamp", None)
        if ts and isinstance(ts, str):
            try:
                ts = float(ts)
            except ValueError:
                ts = 0
        elif ts and hasattr(ts, "timestamp"):
            ts = ts.timestamp()
        result.append({
            "sha": c.commit_id,
            "date": int(ts) if ts else 0,
            "message": msg,
        })
    # Sort by date descending (newest first)
    result.sort(key=lambda x: x["date"], reverse=True)
    return result


def matching_files(siblings, quant: str, mmproj: str) -> list:
    """Repo files a config needs: the quant's GGUF(s) plus the mmproj, matched case-insensitively.

    Upload names vary in case (`model-Q6_K.gguf` vs `model-q6_k.gguf`), so match the tag through
    QUANT_REGEX rather than a glob, which is case-sensitive on Linux.
    """
    if quant.endswith(RADIANCE_EXT):
        # A radiance "quant" is the container's filename: one file holds the whole model.
        return [f for f in siblings if f.rfilename == quant]
    out = []
    for f in siblings:
        if not f.rfilename.endswith(".gguf"):
            continue
        match = re.search(QUANT_REGEX, f.rfilename, re.IGNORECASE)
        if not match:
            continue
        tag = match.group(1).upper()
        if "mmproj" in f.rfilename.lower():
            if mmproj and tag == mmproj.upper():
                out.append(f)
        elif tag == quant.upper():
            out.append(f)
    return out


def download_filenames(repo: str, sha: str, quant: str, mmproj: str) -> list:
    """Exact filenames to download for a config at a pinned revision."""
    info = HfApi(token=None).model_info(repo, revision=sha)
    return [f.rfilename for f in matching_files(info.siblings, quant, mmproj)]


def pre_flight_size(repo: str, sha: str, quant: str, mmproj: str) -> int:
    api = HfApi(token=None)
    info = api.model_info(repo, revision=sha, files_metadata=True)
    return sum(f.size or 0 for f in matching_files(info.siblings, quant, mmproj))
