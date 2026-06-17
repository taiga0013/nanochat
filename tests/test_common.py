"""
Tests for nanochat.common utilities.

Run: python -m pytest tests/test_common.py -v
"""

import os
import torch
import pytest
from unittest.mock import patch

from nanochat.common import (
    get_base_dir,
    print0,
    is_ddp_requested,
    is_ddp_initialized,
    get_dist_info,
    autodetect_device_type,
    get_peak_flops,
    DummyWandb,
    ColoredFormatter,
    _detect_compute_dtype,
)


class TestGetBaseDir:
    """Tests for get_base_dir."""

    def test_default_returns_cache_dir(self):
        """Without env override, uses ~/.cache/nanochat."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NANOCHAT_BASE_DIR", None)
            result = get_base_dir()
            home = os.path.expanduser("~")
            expected = os.path.join(home, ".cache", "nanochat")
            assert result == expected
            assert os.path.isdir(result)

    def test_env_override(self, tmp_path):
        """NANOCHAT_BASE_DIR env var overrides the default."""
        custom_dir = str(tmp_path / "custom_nanochat")
        with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": custom_dir}):
            result = get_base_dir()
            assert result == custom_dir
            assert os.path.isdir(result)


class TestDetectComputeDtype:
    """Tests for _detect_compute_dtype."""

    def test_env_override_bfloat16(self):
        with patch.dict(os.environ, {"NANOCHAT_DTYPE": "bfloat16"}):
            dtype, reason = _detect_compute_dtype()
            assert dtype == torch.bfloat16
            assert "NANOCHAT_DTYPE" in reason

    def test_env_override_float32(self):
        with patch.dict(os.environ, {"NANOCHAT_DTYPE": "float32"}):
            dtype, reason = _detect_compute_dtype()
            assert dtype == torch.float32
            assert "NANOCHAT_DTYPE" in reason

    def test_env_override_float16(self):
        with patch.dict(os.environ, {"NANOCHAT_DTYPE": "float16"}):
            dtype, reason = _detect_compute_dtype()
            assert dtype == torch.float16
            assert "NANOCHAT_DTYPE" in reason

    def test_no_cuda_returns_float32(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NANOCHAT_DTYPE", None)
            with patch("torch.cuda.is_available", return_value=False):
                dtype, reason = _detect_compute_dtype()
                assert dtype == torch.float32
                assert "no CUDA" in reason


class TestDDPUtils:
    """Tests for DDP-related utilities."""

    def test_is_ddp_requested_false(self):
        """Not DDP when env vars are absent."""
        with patch.dict(os.environ, {}, clear=False):
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
                os.environ.pop(key, None)
            assert is_ddp_requested() is False

    def test_is_ddp_requested_true(self):
        """DDP when all env vars present."""
        with patch.dict(os.environ, {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "2"}):
            assert is_ddp_requested() is True

    def test_is_ddp_initialized_false(self):
        """dist not initialized in test env."""
        assert is_ddp_initialized() is False

    def test_get_dist_info_single_gpu(self):
        """Single-GPU mode returns sensible defaults."""
        with patch.dict(os.environ, {}, clear=False):
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
                os.environ.pop(key, None)
            ddp, rank, local_rank, world_size = get_dist_info()
            assert ddp is False
            assert rank == 0
            assert local_rank == 0
            assert world_size == 1

    def test_get_dist_info_ddp(self):
        """DDP mode returns correct values from env."""
        with patch.dict(os.environ, {"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "4"}):
            ddp, rank, local_rank, world_size = get_dist_info()
            assert ddp is True
            assert rank == 1
            assert local_rank == 1
            assert world_size == 4


class TestAutodetectDeviceType:
    """Tests for autodetect_device_type."""

    def test_no_cuda_no_mps(self):
        with patch("torch.cuda.is_available", return_value=False):
            with patch("torch.backends.mps.is_available", return_value=False):
                assert autodetect_device_type() == "cpu"

    def test_cuda_available(self):
        with patch("torch.cuda.is_available", return_value=True):
            assert autodetect_device_type() == "cuda"


class TestGetPeakFlops:
    """Tests for get_peak_flops lookup table."""

    def test_h100(self):
        assert get_peak_flops("NVIDIA H100 80GB HBM3") == 989e12

    def test_h100_pcie(self):
        assert get_peak_flops("NVIDIA H100 PCIe") == 756e12

    def test_a100(self):
        assert get_peak_flops("NVIDIA A100-SXM4-80GB") == 312e12

    def test_4090(self):
        assert get_peak_flops("NVIDIA GeForce RTX 4090") == 165.2e12

    def test_unknown_returns_inf(self):
        result = get_peak_flops("UnknownGPU-XYZ-2000")
        assert result == float("inf")

    def test_case_insensitive(self):
        assert get_peak_flops("nvidia h100 80gb") == 989e12

    def test_l40s(self):
        assert get_peak_flops("NVIDIA L40S") == 362e12

    def test_mi300x(self):
        assert get_peak_flops("AMD Instinct MI300X") == 1.3074e15


class TestPrint0:
    """Tests for print0 (only prints on rank 0)."""

    def test_prints_on_rank_0(self, capsys):
        with patch.dict(os.environ, {"RANK": "0"}):
            print0("hello")
            captured = capsys.readouterr()
            assert "hello" in captured.out

    def test_silent_on_rank_1(self, capsys):
        with patch.dict(os.environ, {"RANK": "1"}):
            print0("hello")
            captured = capsys.readouterr()
            assert captured.out == ""


class TestDummyWandb:
    """Tests for DummyWandb placeholder."""

    def test_log_noop(self):
        wb = DummyWandb()
        wb.log({"loss": 0.5}, step=1)

    def test_finish_noop(self):
        wb = DummyWandb()
        wb.finish()


class TestColoredFormatter:
    """Tests for ColoredFormatter."""

    def test_format_info_message(self):
        import logging
        formatter = ColoredFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test", level=logging.INFO,
            pathname="", lineno=0, msg="Processing 42 docs",
            args=(), exc_info=None,
        )
        result = formatter.format(record)
        # Should contain the message text
        assert "42" in result
        assert "docs" in result

    def test_format_error_message(self):
        import logging
        formatter = ColoredFormatter("%(levelname)s - %(message)s")
        record = logging.LogRecord(
            name="test", level=logging.ERROR,
            pathname="", lineno=0, msg="Something failed",
            args=(), exc_info=None,
        )
        result = formatter.format(record)
        assert "Something failed" in result
