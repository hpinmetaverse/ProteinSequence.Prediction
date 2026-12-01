"""Load supported YAML defaults for the training and evaluation CLIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_cli_defaults(config_path: str | Path) -> dict[str, Any]:
    """Translate a project YAML config into supported argparse defaults.

    Explicit command-line options take precedence because argparse applies them
    after these values are installed as parser defaults.
    """
    with Path(config_path).open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")

    def section(parent: dict[str, Any], key: str) -> dict[str, Any]:
        value = parent.get(key, {})
        if not isinstance(value, dict):
            raise ValueError(
                f"Configuration section '{key}' must be a YAML mapping: {config_path}"
            )
        return value

    model_config = section(config, "model")
    training_config = section(config, "training")
    loss_config = section(training_config, "loss")
    scheduler_config = section(training_config, "lr_scheduler")
    data_config = section(config, "data")
    checkpoint_config = section(config, "checkpointing")

    input_dim = model_config.get("input_dim", 21)
    if input_dim != 21:
        raise ValueError(
            "The train/evaluate CLI currently uses CSV data with 21 input features. "
            "The 42-feature NPY path is not wired to these commands."
        )

    model_name = str(model_config.get("name", "BiLSTM")).lower()
    model_aliases = {"bilstm": "bi_lstm", "birnn": "bi_rnn"}
    if model_name not in model_aliases:
        raise ValueError(f"Unsupported model name in config: {model_name}")

    defaults: dict[str, Any] = {
        "model": model_aliases[model_name],
        "embed_dim": model_config.get("embed_dim", 128),
        "hidden_dim": model_config.get("hidden_dim", 256),
        "dropout": model_config.get("dropout", 0.3),
        "seed": data_config.get("seed", 42),
        "data_dir": data_config.get("data_dir", "data"),
        "batch_size": training_config.get("batch_size", 32),
        "num_workers": data_config.get("num_workers", 0),
        "learning_rate": training_config.get("learning_rate", 1e-3),
        "weight_decay": training_config.get("weight_decay", 1e-5),
        "max_epochs": training_config.get("max_epochs", 50),
        "grad_clip": training_config.get("grad_clip_max_norm", 1.0),
        "early_stopping": training_config.get("early_stopping_patience", 10),
        "q8_loss_weight": loss_config.get("q8_loss_weight", 1.0),
        "q3_loss_weight": loss_config.get("q3_loss_weight", 0.3),
        "lr_scheduler_patience": scheduler_config.get("patience", 3),
        "lr_scheduler_factor": scheduler_config.get("factor", 0.5),
        "checkpoint_dir": checkpoint_config.get("checkpoint_dir", "checkpoints"),
        "log_dir": checkpoint_config.get("log_dir", "logs"),
    }
    return defaults
