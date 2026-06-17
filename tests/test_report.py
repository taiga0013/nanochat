"""
Tests for nanochat.report utilities.

Run: python -m pytest tests/test_report.py -v
"""

import os
import datetime
import pytest
from unittest.mock import patch

from nanochat.report import (
    run_command,
    slugify,
    extract,
    extract_timestamp,
    estimate_cost,
    get_system_info,
    Report,
    EXPECTED_FILES,
)


class TestRunCommand:
    """Tests for run_command helper."""

    def test_successful_command(self):
        result = run_command("echo hello")
        assert result == "hello"

    def test_failed_command_returns_none(self):
        result = run_command("false")
        assert result is None

    def test_timeout_returns_none(self):
        result = run_command("sleep 10")
        # timeout is 5s, so this should fail
        assert result is None

    def test_nonexistent_command(self):
        result = run_command("nonexistent_command_xyz_42")
        assert result is None


class TestSlugify:
    """Tests for slugify."""

    def test_basic(self):
        assert slugify("Hello World") == "hello-world"

    def test_already_lowercase(self):
        assert slugify("hello") == "hello"

    def test_multiple_spaces(self):
        assert slugify("foo bar baz") == "foo-bar-baz"


class TestExtract:
    """Tests for extract helper."""

    def test_single_key(self):
        section = "- Loss: 0.45\n- Accuracy: 0.92"
        result = extract(section, "Loss")
        assert result == {"Loss": "0.45"}

    def test_multiple_keys(self):
        section = "- Loss: 0.45\n- Accuracy: 0.92\n- Steps: 1000"
        result = extract(section, ["Loss", "Accuracy"])
        assert result == {"Loss": "0.45", "Accuracy": "0.92"}

    def test_key_not_found(self):
        section = "- Loss: 0.45"
        result = extract(section, "Missing")
        assert result == {}


class TestExtractTimestamp:
    """Tests for extract_timestamp."""

    def test_valid_timestamp(self):
        content = "Run started: 2024-01-15 10:30:00\nSome other content"
        result = extract_timestamp(content, "Run started")
        assert result == datetime.datetime(2024, 1, 15, 10, 30, 0)

    def test_missing_prefix(self):
        content = "Some random content"
        result = extract_timestamp(content, "Run started")
        assert result is None

    def test_invalid_format(self):
        content = "Run started: not-a-date"
        result = extract_timestamp(content, "Run started")
        assert result is None


class TestEstimateCost:
    """Tests for estimate_cost."""

    def test_no_gpu(self):
        result = estimate_cost({"available": False})
        assert result is None

    def test_h100(self):
        gpu_info = {"available": True, "count": 8, "names": ["NVIDIA H100 80GB"]}
        result = estimate_cost(gpu_info, runtime_hours=2.0)
        assert result["gpu_type"] == "NVIDIA H100 80GB"
        assert result["hourly_rate"] == 3.0 * 8
        assert result["estimated_total"] == 3.0 * 8 * 2.0

    def test_a100(self):
        gpu_info = {"available": True, "count": 1, "names": ["NVIDIA A100-SXM4-80GB"]}
        result = estimate_cost(gpu_info, runtime_hours=1.0)
        assert result["hourly_rate"] == 1.79

    def test_unknown_gpu_uses_default(self):
        gpu_info = {"available": True, "count": 2, "names": ["Unknown GPU"]}
        result = estimate_cost(gpu_info)
        assert result["hourly_rate"] == 2.0 * 2
        assert result["estimated_total"] is None

    def test_no_runtime_hours(self):
        gpu_info = {"available": True, "count": 1, "names": ["NVIDIA V100"]}
        result = estimate_cost(gpu_info)
        assert result["estimated_total"] is None


class TestGetSystemInfo:
    """Tests for get_system_info."""

    def test_returns_dict(self):
        info = get_system_info()
        assert isinstance(info, dict)

    def test_contains_required_keys(self):
        info = get_system_info()
        assert "hostname" in info
        assert "platform" in info
        assert "python_version" in info
        assert "torch_version" in info
        assert "cpu_count" in info
        assert "memory_gb" in info


class TestReport:
    """Tests for the Report class."""

    def test_create_report_dir(self, tmp_path):
        report_dir = str(tmp_path / "reports")
        report = Report(report_dir)
        assert os.path.isdir(report_dir)

    def test_log_string_data(self, tmp_path):
        report_dir = str(tmp_path / "reports")
        report = Report(report_dir)
        file_path = report.log("Test Section", ["Some text content\n"])
        assert os.path.exists(file_path)
        with open(file_path) as f:
            content = f.read()
        assert "## Test Section" in content
        assert "Some text content" in content
        assert "timestamp:" in content

    def test_log_dict_data(self, tmp_path):
        report_dir = str(tmp_path / "reports")
        report = Report(report_dir)
        data = [{"loss": 0.456, "steps": 1000}]
        file_path = report.log("Training", data)
        with open(file_path) as f:
            content = f.read()
        assert "- loss: 0.4560" in content
        assert "- steps: 1000" in content

    def test_log_large_int_formatted(self, tmp_path):
        report_dir = str(tmp_path / "reports")
        report = Report(report_dir)
        data = [{"tokens": 50000}]
        file_path = report.log("Stats", data)
        with open(file_path) as f:
            content = f.read()
        assert "50,000" in content

    def test_log_skips_falsy(self, tmp_path):
        report_dir = str(tmp_path / "reports")
        report = Report(report_dir)
        data = [None, "", {"key": "value"}]
        file_path = report.log("Mixed", data)
        with open(file_path) as f:
            content = f.read()
        assert "- key: value" in content

    def test_slug_naming(self, tmp_path):
        report_dir = str(tmp_path / "reports")
        report = Report(report_dir)
        file_path = report.log("Base Model Training", ["data\n"])
        assert "base-model-training.md" in file_path


class TestExpectedFiles:
    """Tests for EXPECTED_FILES constant."""

    def test_is_list(self):
        assert isinstance(EXPECTED_FILES, list)

    def test_all_md_files(self):
        for f in EXPECTED_FILES:
            assert f.endswith(".md")

    def test_includes_training_files(self):
        assert "base-model-training.md" in EXPECTED_FILES
        assert "tokenizer-training.md" in EXPECTED_FILES
