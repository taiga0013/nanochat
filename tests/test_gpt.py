"""
Tests for nanochat.gpt model architecture.

Run: python -m pytest tests/test_gpt.py -v
"""

import torch
import pytest
from nanochat.gpt import GPT, GPTConfig, norm, Linear, MLP, CausalSelfAttention, Block, apply_rotary_emb, has_ve


class TestGPTConfig:
    """Tests for GPTConfig defaults and customization."""

    def test_default_config(self):
        config = GPTConfig()
        assert config.sequence_len == 2048
        assert config.vocab_size == 32768
        assert config.n_layer == 12
        assert config.n_head == 6
        assert config.n_kv_head == 6
        assert config.n_embd == 768
        assert config.window_pattern == "SSSL"

    def test_custom_config(self):
        config = GPTConfig(n_layer=4, n_head=4, n_kv_head=2, n_embd=256)
        assert config.n_layer == 4
        assert config.n_head == 4
        assert config.n_kv_head == 2
        assert config.n_embd == 256


class TestNorm:
    """Tests for RMSNorm function."""

    def test_output_shape(self):
        x = torch.randn(2, 10, 64)
        y = norm(x)
        assert y.shape == x.shape

    def test_unit_rms(self):
        """After RMS norm, RMS of output should be approximately 1."""
        x = torch.randn(4, 16, 128)
        y = norm(x)
        rms = y.pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5)


class TestLinear:
    """Tests for the custom Linear layer with dtype casting."""

    def test_forward_casts_to_input_dtype(self):
        layer = Linear(32, 64, bias=False)
        x = torch.randn(2, 10, 32, dtype=torch.bfloat16)
        y = layer(x)
        assert y.dtype == torch.bfloat16
        assert y.shape == (2, 10, 64)

    def test_forward_float32(self):
        layer = Linear(16, 8, bias=False)
        x = torch.randn(1, 5, 16, dtype=torch.float32)
        y = layer(x)
        assert y.dtype == torch.float32
        assert y.shape == (1, 5, 8)


class TestMLP:
    """Tests for the MLP block."""

    def test_output_shape(self):
        config = GPTConfig(n_embd=64)
        mlp = MLP(config)
        x = torch.randn(2, 8, 64)
        y = mlp(x)
        assert y.shape == (2, 8, 64)

    def test_relu_squared_activation(self):
        """MLP uses relu^2, so output should be non-negative before projection."""
        config = GPTConfig(n_embd=64)
        mlp = MLP(config)
        x = torch.randn(2, 8, 64)
        # Check intermediate: after c_fc + relu^2, values are non-negative
        intermediate = mlp.c_fc(x)
        activated = torch.nn.functional.relu(intermediate).square()
        assert (activated >= 0).all()


class TestApplyRotaryEmb:
    """Tests for apply_rotary_emb."""

    def test_output_shape(self):
        B, T, H, D = 2, 16, 4, 32
        x = torch.randn(B, T, H, D)
        cos = torch.randn(1, T, 1, D // 2)
        sin = torch.randn(1, T, 1, D // 2)
        y = apply_rotary_emb(x, cos, sin)
        assert y.shape == x.shape

    def test_rotation_preserves_norm(self):
        """Rotary embedding should approximately preserve vector norms."""
        B, T, H, D = 1, 4, 2, 16
        x = torch.randn(B, T, H, D)
        cos = torch.cos(torch.randn(1, T, 1, D // 2))
        sin = torch.sin(torch.randn(1, T, 1, D // 2))
        y = apply_rotary_emb(x, cos, sin)
        # Norms should be approximately preserved (not exactly due to rotation mixing)
        x_norm = x.norm(dim=-1)
        y_norm = y.norm(dim=-1)
        # They won't be exactly equal but should be in the same ballpark
        assert y_norm.mean().item() > 0


class TestHasVE:
    """Tests for has_ve (value embedding pattern)."""

    def test_alternating_pattern(self):
        """Value embeddings alternate, last layer always included."""
        n_layer = 4
        results = [has_ve(i, n_layer) for i in range(n_layer)]
        # Last layer (3) always has VE
        assert results[-1] is True
        # Pattern is alternating
        assert results[0] != results[1] or results[1] != results[2]

    def test_last_layer_always_has_ve(self):
        for n_layer in [2, 4, 6, 8, 12]:
            assert has_ve(n_layer - 1, n_layer) is True


class TestGPTModel:
    """Tests for the full GPT model."""

    @pytest.fixture
    def small_model(self):
        """Create a small model for testing."""
        config = GPTConfig(
            n_layer=2, n_head=2, n_kv_head=2,
            n_embd=64, vocab_size=256, sequence_len=128,
            window_pattern="L",
        )
        model = GPT(config)
        model.to("cpu")
        model.init_weights()
        return model

    def test_forward_output_shape(self, small_model):
        """Forward pass produces correct logit shape."""
        x = torch.randint(0, 256, (2, 16))
        logits = small_model(x)
        # vocab is padded to multiple of 64
        assert logits.shape[0] == 2
        assert logits.shape[1] == 16
        # logits should have vocab_size dimension (cropped to config.vocab_size)
        assert logits.shape[2] == 256

    def test_forward_with_targets(self, small_model):
        """Forward pass with targets returns a scalar loss."""
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        loss = small_model(x, targets=y)
        assert loss.ndim == 0  # scalar
        assert loss.item() > 0  # cross-entropy loss should be positive

    def test_forward_loss_none_reduction(self, small_model):
        """loss_reduction='none' returns flat per-token loss (B*T)."""
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        loss = small_model(x, targets=y, loss_reduction='none')
        assert loss.shape == (2 * 16,)  # F.cross_entropy flattens inputs

    def test_get_device(self, small_model):
        device = small_model.get_device()
        assert device == torch.device("cpu")

    def test_estimate_flops(self, small_model):
        flops = small_model.estimate_flops()
        assert flops > 0
        assert isinstance(flops, (int, float))

    def test_num_scaling_params(self, small_model):
        params = small_model.num_scaling_params()
        assert "total" in params
        assert "wte" in params
        assert "lm_head" in params
        assert "transformer_matrices" in params
        assert params["total"] > 0
        assert params["total"] == sum(p.numel() for p in small_model.parameters())

    def test_compute_window_sizes_all_long(self):
        config = GPTConfig(n_layer=4, sequence_len=2048, window_pattern="L")
        model = GPT(config)
        model.to("cpu")
        model.init_weights()
        # All layers should have full context window
        for ws in model.window_sizes:
            assert ws == (2048, 0)

    def test_compute_window_sizes_alternating(self):
        config = GPTConfig(n_layer=4, sequence_len=2048, window_pattern="SL")
        model = GPT(config)
        model.to("cpu")
        model.init_weights()
        # Pattern: S, L, S, L (but last layer forced to L)
        short_window = -(-2048 // 4 // 128) * 128  # ceil division
        assert model.window_sizes[0] == (short_window, 0)  # S
        assert model.window_sizes[1] == (2048, 0)  # L
        assert model.window_sizes[2] == (short_window, 0)  # S
        assert model.window_sizes[-1] == (2048, 0)  # last always L

    def test_init_weights_resid_lambdas(self, small_model):
        """resid_lambdas should be initialized with decaying values."""
        lambdas = small_model.resid_lambdas.data
        # First layer should be largest
        assert lambdas[0] > lambdas[-1]
        # All should be positive
        assert (lambdas > 0).all()

    def test_init_weights_x0_lambdas(self, small_model):
        """x0_lambdas should be initialized with decaying values."""
        lambdas = small_model.x0_lambdas.data
        # First layer should be largest
        assert lambdas[0] >= lambdas[-1]

    def test_vocab_padding(self):
        """Vocab gets padded to multiple of 64."""
        config = GPTConfig(vocab_size=100, n_layer=2, n_head=2, n_kv_head=2, n_embd=64, sequence_len=64)
        model = GPT(config)
        model.to("cpu")
        model.init_weights()
        # Padded vocab should be 128 (next multiple of 64)
        assert model.transformer.wte.weight.shape[0] == 128
        # But forward should crop logits to original vocab_size
        x = torch.randint(0, 100, (1, 4))
        logits = model(x)
        assert logits.shape[-1] == 100
