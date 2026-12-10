from unittest.mock import patch

import pytest

from vllm_ascend.ascend_config import get_mega_moe_backend


def test_backend_defaults_to_cann(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_MEGAMOE_BACKEND", raising=False)
    with patch("vllm_ascend.ascend_config._module_available", side_effect=lambda name: name == "cann_ops_transformer"):
        assert get_mega_moe_backend() == "cann"


def test_backend_selects_deepep_explicitly(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_MEGAMOE_BACKEND", "deepep")
    with patch(
        "vllm_ascend.ascend_config._module_available",
        side_effect=lambda name: name == "deep_ep_experimental.megamoe",
    ):
        assert get_mega_moe_backend() == "deepep"


def test_backend_auto_prefers_deepep(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_MEGAMOE_BACKEND", "auto")
    with patch("vllm_ascend.ascend_config._module_available", return_value=True):
        assert get_mega_moe_backend() == "deepep"


def test_backend_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_MEGAMOE_BACKEND", "unknown")
    with pytest.raises(ValueError, match="must be one of"):
        get_mega_moe_backend()
