"""
Tests for nanochat.tokenizer - RustBPETokenizer and HuggingFaceTokenizer.

Run: python -m pytest tests/test_tokenizer.py -v
"""

import copy
import pytest

from nanochat.tokenizer import (
    SPECIAL_TOKENS,
    SPLIT_PATTERN,
    RustBPETokenizer,
    HuggingFaceTokenizer,
)


class TestSpecialTokens:
    """Tests for special token constants."""

    def test_bos_in_special_tokens(self):
        assert "<|bos|>" in SPECIAL_TOKENS

    def test_assistant_end_in_special_tokens(self):
        assert "<|assistant_end|>" in SPECIAL_TOKENS

    def test_python_start_end_in_special_tokens(self):
        assert "<|python_start|>" in SPECIAL_TOKENS
        assert "<|python_end|>" in SPECIAL_TOKENS

    def test_output_start_end_in_special_tokens(self):
        assert "<|output_start|>" in SPECIAL_TOKENS
        assert "<|output_end|>" in SPECIAL_TOKENS

    def test_special_tokens_count(self):
        assert len(SPECIAL_TOKENS) == 9


class TestHuggingFaceTokenizerFromPretrained:
    """Tests for HuggingFaceTokenizer loaded from pretrained 'gpt2'."""

    @pytest.fixture
    def tokenizer(self):
        return HuggingFaceTokenizer.from_pretrained("gpt2")

    def test_vocab_size(self, tokenizer):
        """GPT-2 tokenizer has 50257 vocab entries."""
        assert tokenizer.get_vocab_size() == 50257

    def test_encode_simple(self, tokenizer):
        """Encoding a simple string returns a list of ints."""
        ids = tokenizer.encode("hello world")
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)
        assert len(ids) > 0

    def test_encode_decode_roundtrip(self, tokenizer):
        """Encoding then decoding recovers the original text."""
        text = "Hello, world! This is a test."
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        assert text in decoded

    def test_encode_with_prepend(self, tokenizer):
        """Prepend inserts a token ID at the front."""
        ids_no_prepend = tokenizer.encode("hello")
        ids_with_prepend = tokenizer.encode("hello", prepend=42)
        assert ids_with_prepend[0] == 42
        assert ids_with_prepend[1:] == ids_no_prepend

    def test_encode_with_append(self, tokenizer):
        """Append adds a token ID at the end."""
        ids_no_append = tokenizer.encode("hello")
        ids_with_append = tokenizer.encode("hello", append=99)
        assert ids_with_append[-1] == 99
        assert ids_with_append[:-1] == ids_no_append

    def test_encode_list(self, tokenizer):
        """Encoding a list returns a list of token lists."""
        texts = ["hello", "world"]
        result = tokenizer.encode(texts)
        assert isinstance(result, list)
        assert len(result) == 2
        assert all(isinstance(ids, list) for ids in result)

    def test_callable(self, tokenizer):
        """Tokenizer is callable (delegates to encode)."""
        ids = tokenizer("test")
        assert isinstance(ids, list)
        assert len(ids) > 0

    def test_get_bos_token_id(self, tokenizer):
        """GPT-2 uses <|endoftext|> as BOS fallback."""
        bos = tokenizer.get_bos_token_id()
        assert isinstance(bos, int)
        assert bos >= 0

    def test_id_to_token(self, tokenizer):
        """id_to_token returns a string."""
        token = tokenizer.id_to_token(0)
        assert isinstance(token, str)


class TestRustBPETokenizerRenderConversation:
    """Tests for RustBPETokenizer.render_conversation."""

    @pytest.fixture
    def tokenizer(self):
        """Train a RustBPE tokenizer for testing render_conversation."""
        texts = [
            "Hello, how are you?",
            "I'm fine, thanks! How about you?",
            "Great, let me help you with that.",
            "Can you write some Python code?",
            "def hello(): print('Hello, world!')",
            "The output is: Hello, world!",
        ] * 200  # repeat for training
        tok = RustBPETokenizer.train_from_iterator(iter(texts), vocab_size=512)
        return tok

    def test_simple_conversation(self, tokenizer):
        """Basic user-assistant conversation produces ids and mask."""
        conv = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        }
        ids, mask = tokenizer.render_conversation(conv)
        assert len(ids) == len(mask)
        assert len(ids) > 0
        # mask contains 0s and 1s
        assert all(m in (0, 1) for m in mask)
        # first token is BOS (mask=0)
        assert mask[0] == 0

    def test_assistant_tokens_are_supervised(self, tokenizer):
        """Assistant reply tokens have mask=1."""
        conv = {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]
        }
        ids, mask = tokenizer.render_conversation(conv)
        # There should be at least some mask=1 tokens (the assistant part)
        assert sum(mask) > 0

    def test_user_tokens_are_not_supervised(self, tokenizer):
        """User tokens have mask=0."""
        conv = {
            "messages": [
                {"role": "user", "content": "A very long user message with lots of tokens that should all be masked"},
                {"role": "assistant", "content": "ok"},
            ]
        }
        ids, mask = tokenizer.render_conversation(conv)
        # user tokens (after BOS and before assistant) should be mask=0
        # The total mask=0 count should be substantial
        assert mask.count(0) > mask.count(1)

    def test_system_message_merged_with_user(self, tokenizer):
        """System message gets merged into the first user message."""
        conv = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ]
        }
        ids, mask = tokenizer.render_conversation(conv)
        assert len(ids) > 0
        assert len(ids) == len(mask)

    def test_max_tokens_truncation(self, tokenizer):
        """Conversation truncated to max_tokens."""
        conv = {
            "messages": [
                {"role": "user", "content": "Hello " * 100},
                {"role": "assistant", "content": "World " * 100},
            ]
        }
        ids, mask = tokenizer.render_conversation(conv, max_tokens=50)
        assert len(ids) == 50
        assert len(mask) == 50

    def test_multi_turn_conversation(self, tokenizer):
        """Multi-turn conversation works correctly."""
        conv = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "I'm good!"},
            ]
        }
        ids, mask = tokenizer.render_conversation(conv)
        assert len(ids) == len(mask)
        assert len(ids) > 0

    def test_tool_call_conversation(self, tokenizer):
        """Conversation with tool calls (python parts)."""
        conv = {
            "messages": [
                {"role": "user", "content": "Write code"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Here's some code:"},
                    {"type": "python", "text": "print('hello')"},
                    {"type": "python_output", "text": "hello"},
                    {"type": "text", "text": "Done!"},
                ]},
            ]
        }
        ids, mask = tokenizer.render_conversation(conv)
        assert len(ids) == len(mask)
        # python_output tokens should be mask=0 (not supervised)
        # we just check it doesn't crash and produces valid output
        assert len(ids) > 0


class TestHuggingFaceTokenizerTraining:
    """Tests for training a new HuggingFaceTokenizer."""

    def test_train_small_vocab(self):
        """Can train a tokenizer with small vocab."""
        texts = ["hello world " * 50, "foo bar baz " * 50]
        tok = HuggingFaceTokenizer.train_from_iterator(iter(texts), vocab_size=300)
        # Vocab may be smaller than requested if insufficient merges
        assert tok.get_vocab_size() <= 300
        assert tok.get_vocab_size() > 0

    def test_trained_tokenizer_encodes(self):
        """Trained tokenizer can encode text."""
        texts = ["the cat sat on the mat " * 100]
        tok = HuggingFaceTokenizer.train_from_iterator(iter(texts), vocab_size=300)
        ids = tok.encode("the cat")
        assert len(ids) > 0

    def test_trained_tokenizer_has_special_tokens(self):
        """Trained tokenizer includes special tokens."""
        texts = ["hello " * 100]
        tok = HuggingFaceTokenizer.train_from_iterator(iter(texts), vocab_size=300)
        special = tok.get_special_tokens()
        assert "<|bos|>" in special

    def test_save_and_load(self, tmp_path):
        """Tokenizer can be saved and loaded."""
        texts = ["hello world " * 100]
        tok = HuggingFaceTokenizer.train_from_iterator(iter(texts), vocab_size=300)
        save_dir = str(tmp_path / "tok")
        tok.save(save_dir)

        loaded = HuggingFaceTokenizer.from_directory(save_dir)
        assert loaded.get_vocab_size() == tok.get_vocab_size()
        # Encoding should produce the same result
        ids_orig = tok.encode("hello")
        ids_loaded = loaded.encode("hello")
        assert ids_orig == ids_loaded


class TestRenderForCompletion:
    """Tests for render_for_completion method (RustBPETokenizer)."""

    @pytest.fixture
    def tokenizer(self):
        texts = ["Hello world! How are you? I'm fine thanks."] * 200
        return RustBPETokenizer.train_from_iterator(iter(texts), vocab_size=512)

    def test_pops_last_assistant_message(self, tokenizer):
        """render_for_completion removes last assistant message and appends assistant_start."""
        conv = {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]
        }
        ids = tokenizer.render_for_completion(conv)
        # Should end with assistant_start token
        assistant_start_id = tokenizer.encode_special("<|assistant_start|>")
        assert ids[-1] == assistant_start_id

    def test_does_not_mutate_original(self, tokenizer):
        """render_for_completion does not mutate the input conversation."""
        conv = {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
            ]
        }
        original = copy.deepcopy(conv)
        tokenizer.render_for_completion(conv)
        assert conv == original


class TestSplitPattern:
    """Tests for the SPLIT_PATTERN regex constant."""

    def test_pattern_is_string(self):
        assert isinstance(SPLIT_PATTERN, str)
        assert len(SPLIT_PATTERN) > 0
