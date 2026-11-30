import hashlib
import re

import pytest

from backend.ui import versioned_index


@pytest.fixture()
def frontend(tmp_path, monkeypatch):
    (tmp_path / "static").mkdir()
    (tmp_path / "js").mkdir()
    (tmp_path / "static" / "output.css").write_bytes(b".a{}")
    (tmp_path / "js" / "app.js").write_bytes(b"x()")
    (tmp_path / "index.html").write_text(
        '<link href="/static/output.css" rel="stylesheet">'
        '<script src="/js/app.js"></script><script src="/js/gone.js"></script>'
    )
    versioned_index.cache_clear()
    yield tmp_path
    versioned_index.cache_clear()


def test_links_carry_the_file_hash(frontend):
    html = versioned_index(str(frontend))
    css = hashlib.sha256(b".a{}").hexdigest()[:10]
    js = hashlib.sha256(b"x()").hexdigest()[:10]
    assert f'"/static/output.css?v={css}"' in html
    assert f'"/js/app.js?v={js}"' in html


def test_missing_file_is_left_alone(frontend):
    assert '"/js/gone.js"' in versioned_index(str(frontend))


def test_a_changed_file_gets_a_new_url(frontend):
    first = re.search(r"output\.css\?v=(\w+)", versioned_index(str(frontend))).group(1)
    (frontend / "static" / "output.css").write_bytes(b".b{}")
    versioned_index.cache_clear()
    assert re.search(r"output\.css\?v=(\w+)", versioned_index(str(frontend))).group(1) != first
