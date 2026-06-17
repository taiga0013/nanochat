"""
Tests for nanochat.checkpoint_manager - save/load checkpoints and config patching.

Run: python -m pytest tests/test_checkpoint_manager.py -v
"""

import os
import json
import torch
import pytest

from nanochat.checkpoint_manager import (
    save_checkpoint,
    load_checkpoint,
    _patch_missing_config_keys,
    _patch_missing_keys,
)
from nanochat.gpt import GPTConfig


class TestPatchMissingConfigKeys:
    """Tests for _patch_missing_config_keys backward compat."""

    def test_adds_window_pattern_when_missing(self):
        config_kwargs = {"n_layer": 12, "n_head": 6}
        _patch_missing_config_keys(config_kwargs)
        assert config_kwargs["window_pattern"] == "L"

    def test_preserves_existing_window_pattern(self):
        config_kwargs = {"n_layer": 12, "window_pattern": "SL"}
        _patch_missing_config_keys(config_kwargs)
        assert config_kwargs["window_pattern"] == "SL"


class TestPatchMissingKeys:
    """Tests for _patch_missing_keys backward compat."""

    def test_adds_resid_lambdas(self):
        model_data = {}
        config = GPTConfig(n_layer=4)
        _patch_missing_keys(model_data, config)
        assert "resid_lambdas" in model_data
        assert model_data["resid_lambdas"].shape == (4,)
        assert (model_data["resid_lambdas"] == 1.0).all()

    def test_adds_x0_lambdas(self):
        model_data = {}
        config = GPTConfig(n_layer=4)
        _patch_missing_keys(model_data, config)
        assert "x0_lambdas" in model_data
        assert model_data["x0_lambdas"].shape == (4,)
        assert (model_data["x0_lambdas"] == 0.0).all()

    def test_preserves_existing_keys(self):
        model_data = {
            "resid_lambdas": torch.ones(4) * 2.0,
            "x0_lambdas": torch.ones(4) * 0.5,
        }
        config = GPTConfig(n_layer=4)
        _patch_missing_keys(model_data, config)
        assert (model_data["resid_lambdas"] == 2.0).all()
        assert (model_data["x0_lambdas"] == 0.5).all()


class TestSaveLoadCheckpoint:
    """Tests for save_checkpoint and load_checkpoint."""

    def test_save_and_load_model(self, tmp_path):
        """Can save model data and load it back."""
        checkpoint_dir = str(tmp_path / "checkpoints")
        model_data = {"weight": torch.randn(10, 10), "bias": torch.randn(10)}
        meta_data = {
            "model_config": {"n_layer": 4, "n_head": 4, "n_embd": 256},
            "step": 100,
        }
        save_checkpoint(checkpoint_dir, step=100, model_data=model_data,
                       optimizer_data=None, meta_data=meta_data, rank=0)

        # Check files exist
        assert os.path.exists(os.path.join(checkpoint_dir, "model_000100.pt"))
        assert os.path.exists(os.path.join(checkpoint_dir, "meta_000100.json"))

        # Load back
        loaded_model, loaded_optim, loaded_meta = load_checkpoint(
            checkpoint_dir, step=100, device="cpu"
        )
        assert torch.allclose(loaded_model["weight"], model_data["weight"])
        assert torch.allclose(loaded_model["bias"], model_data["bias"])
        assert loaded_optim is None
        assert loaded_meta["step"] == 100

    def test_save_and_load_with_optimizer(self, tmp_path):
        """Can save and load optimizer state."""
        checkpoint_dir = str(tmp_path / "checkpoints")
        model_data = {"weight": torch.randn(5, 5)}
        optimizer_data = {"state": torch.randn(5, 5), "step": 50}
        meta_data = {"model_config": {"n_layer": 2}, "step": 50}

        save_checkpoint(checkpoint_dir, step=50, model_data=model_data,
                       optimizer_data=optimizer_data, meta_data=meta_data, rank=0)

        # Load with optimizer
        loaded_model, loaded_optim, loaded_meta = load_checkpoint(
            checkpoint_dir, step=50, device="cpu", load_optimizer=True, rank=0
        )
        assert loaded_optim is not None
        assert torch.allclose(loaded_optim["state"], optimizer_data["state"])

    def test_meta_data_json_format(self, tmp_path):
        """Meta data is stored as valid JSON."""
        checkpoint_dir = str(tmp_path / "checkpoints")
        meta_data = {"model_config": {"n_layer": 4}, "val_loss": 0.75}
        save_checkpoint(checkpoint_dir, step=1, model_data={"w": torch.zeros(1)},
                       optimizer_data=None, meta_data=meta_data, rank=0)

        meta_path = os.path.join(checkpoint_dir, "meta_000001.json")
        with open(meta_path) as f:
            loaded = json.load(f)
        assert loaded["val_loss"] == 0.75
        assert loaded["model_config"]["n_layer"] == 4

    def test_non_rank0_skips_model_save(self, tmp_path):
        """Only rank 0 saves model and meta files."""
        checkpoint_dir = str(tmp_path / "checkpoints")
        model_data = {"weight": torch.randn(5, 5)}
        meta_data = {"step": 10}

        save_checkpoint(checkpoint_dir, step=10, model_data=model_data,
                       optimizer_data=None, meta_data=meta_data, rank=1)

        # model and meta should NOT exist (rank != 0)
        assert not os.path.exists(os.path.join(checkpoint_dir, "model_000010.pt"))
        assert not os.path.exists(os.path.join(checkpoint_dir, "meta_000010.json"))

    def test_non_rank0_saves_optimizer(self, tmp_path):
        """Non-rank-0 processes still save their optimizer shard."""
        checkpoint_dir = str(tmp_path / "checkpoints")
        optimizer_data = {"state": torch.randn(3, 3)}

        save_checkpoint(checkpoint_dir, step=5, model_data={"w": torch.zeros(1)},
                       optimizer_data=optimizer_data, meta_data={"step": 5}, rank=2)

        # Optimizer shard for rank 2 should exist
        optim_path = os.path.join(checkpoint_dir, "optim_000005_rank2.pt")
        assert os.path.exists(optim_path)
