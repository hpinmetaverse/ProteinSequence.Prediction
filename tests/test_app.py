"""Tests for public request validation and checkpoint path configuration."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app import PredictionRequest, checkpoint_path


def test_prediction_request_normalizes_case_and_whitespace():
    request = PredictionRequest(sequence=" acd\nEF ", model="bi_lstm")

    assert request.sequence == "ACDEF"


def test_prediction_request_rejects_unsupported_symbols():
    with pytest.raises(ValidationError, match="Unsupported amino acid symbols"):
        PredictionRequest(sequence="ACJ")


def test_prediction_request_limits_sequence_length():
    with pytest.raises(ValidationError, match="2,000 residues or fewer"):
        PredictionRequest(sequence="A" * 2001)


def test_checkpoint_path_respects_environment(monkeypatch, tmp_path):
    checkpoint = tmp_path / "custom.pt"
    monkeypatch.setenv("PSSP_BI_LSTM_CHECKPOINT", str(checkpoint))

    assert checkpoint_path("bi_lstm") == checkpoint
