import pytest

from cgt.cli import freeze


def test_frozen_protocol_rejects_source_or_config_changes(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    source=tmp_path/"src/cgt/model.py"; source.parent.mkdir(parents=True)
    source.write_text("version = 1\n")
    out=tmp_path/"out"; out.mkdir()
    freeze({"seed":1},out)
    freeze({"seed":1},out)
    with pytest.raises(RuntimeError,match="config mismatch"):
        freeze({"seed":2},out)
    source.write_text("version = 2\n")
    with pytest.raises(RuntimeError,match="Source/protocol mismatch"):
        freeze({"seed":1},out)
