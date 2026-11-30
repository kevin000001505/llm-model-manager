"""The page itself: index.html with cache-stamped asset links."""
import functools
import hashlib
import os
import re

_ASSET_RE = re.compile(r'"/(static|js)/([A-Za-z0-9_.-]+\.(?:css|js))"')


@functools.lru_cache(maxsize=4)
def versioned_index(frontend_dir: str) -> str:
    """index.html with each /static and /js link stamped ?v=<hash of the file>, read once (the
    files are baked into the image). A rebuild changes the URL of whatever changed, so a browser
    can never pair a new page with an old stylesheet from its cache."""
    with open(os.path.join(frontend_dir, "index.html"), encoding="utf-8") as f:
        html = f.read()

    def stamp(m):
        path = os.path.join(frontend_dir, m.group(1), m.group(2))
        try:
            with open(path, "rb") as asset:
                digest = hashlib.sha256(asset.read()).hexdigest()[:10]
        except OSError:
            return m.group(0)  # a missing file stays as it is (404, as before)
        return f'"/{m.group(1)}/{m.group(2)}?v={digest}"'

    return _ASSET_RE.sub(stamp, html)
