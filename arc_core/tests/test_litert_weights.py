"""The ~4 GB LiteRT weights are downloaded only when ARC_AUTO_DOWNLOAD is set."""

import pytest

from arc_core.perception import litert_weights
from arc_core.perception.gemma_perceiver import GemmaPerceiver


@pytest.mark.parametrize("value,expected", [
    ("", False), ("0", False), ("no", False),
    ("1", True), ("true", True), ("YES", True),
])
def test_auto_download_flag(monkeypatch, value, expected):
    monkeypatch.setenv("ARC_AUTO_DOWNLOAD", value)
    assert litert_weights.auto_download_enabled() is expected


def test_missing_model_message_has_manual_command():
    msg = litert_weights.missing_model_message("models/gemma-4-E4B-it.litertlm")
    assert "hf download litert-community/gemma-4-E4B-it-litert-lm" in msg
    assert "ARC_AUTO_DOWNLOAD=1" in msg


def test_perceiver_does_not_download_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("ARC_AUTO_DOWNLOAD", raising=False)

    def fail(_path):
        raise AssertionError("download must not run without ARC_AUTO_DOWNLOAD")

    monkeypatch.setattr(litert_weights, "download", fail)
    p = GemmaPerceiver(agent_id="t", litert_model_path=str(tmp_path / "missing.litertlm"))
    assert p.stats()["mode"] != "litert"
