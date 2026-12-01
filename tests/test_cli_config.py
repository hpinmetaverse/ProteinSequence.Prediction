"""Tests for YAML configuration defaults and the CLI's input contract."""

from __future__ import annotations

import pytest

from src.utils.cli_config import load_cli_defaults


def test_bilstm_config_matches_active_csv_pipeline():
    config = load_cli_defaults("configs/bi_lstm_config.yaml")

    assert config["model"] == "bi_lstm"
    assert config["data_dir"] == "data"
    assert config["embed_dim"] == 128
    assert config["q3_loss_weight"] == 0.3


def test_cli_config_rejects_unwired_pssm_input(tmp_path):
    config_path = tmp_path / "pssm.yaml"
    config_path.write_text(
        "model:\n  name: BiLSTM\n  input_dim: 42\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="21 input features"):
        load_cli_defaults(config_path)
