"""Exercise pinned downloads and reuse of previously provisioned text models."""

import hashlib
import io
import re

import pytest

from notsosafety.omni import artifacts


@pytest.mark.parametrize("size", ["small", "base"])
def test_text_config_uses_one_pinned_request_and_the_original_cache(tmp_path, monkeypatch, size):
    model = artifacts.MANIFEST["models"][f"text-{size}"]
    name = f"onnx/notsosafety-text-{size}.json"
    pin = model["files"][name]
    assert re.fullmatch(r"[0-9a-f]{40}/config\.json", pin["source"])
    root = tmp_path / "text" / model["revision"]
    base = f"https://huggingface.co/{model['repo']}/resolve"
    downloads = {}
    for path, spec in model["files"].items():
        data = path.encode()
        monkeypatch.setitem(spec, "size", len(data))
        monkeypatch.setitem(spec, "sha256", hashlib.sha256(data).hexdigest())
        if path.endswith(".fp16.onnx"):
            continue
        source = pin["source"] if path == name else f"{model['revision']}/{path}"
        downloads[f"{base}/{source}"] = data

    def fetch(url, *, timeout):
        return io.BytesIO(downloads.pop(url))

    monkeypatch.setattr(artifacts, "urlopen", fetch)
    sizes = {"text": size}
    assert artifacts.Artifacts(tmp_path, False, sizes=sizes).resolve("text") == root
    assert not downloads
    assert (root / name).read_bytes() == name.encode()
    for offline in (True, False):
        assert artifacts.Artifacts(tmp_path, offline, sizes=sizes).resolve("text") == root

    # A bad descriptor must fail closed, including when a replacement has the right size.
    (root / name).write_bytes(b"x" * pin["size"])
    with pytest.raises(FileNotFoundError):
        artifacts.Artifacts(tmp_path, True, sizes=sizes).resolve("text")
    downloads[f"{base}/{pin['source']}"] = b"y" * pin["size"]
    with pytest.raises(OSError, match="checksum"):
        artifacts.Artifacts(tmp_path, False, sizes=sizes).resolve("text")
    assert not downloads
    assert (root / name).read_bytes() == b"x" * pin["size"]
