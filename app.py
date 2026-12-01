"""Small web API and frontend for residue-level PSSP inference."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from src.data.dataset import _AA_ALPHABET, _AA_TO_IDX
from src.models.base_model import q8_preds_to_q3
from src.models.bi_lstm import BiLSTM, BiLSTMConfig
from src.models.bi_rnn import BiRNN, BiRNNConfig

ROOT = Path(__file__).resolve().parent
Q8 = "LTSHIGEB"
Q8_NAMES = ["Loop", "Turn", "Bend", "Alpha helix", "Pi helix", "3-10 helix", "Beta strand", "Beta bridge"]
Q3 = "CHE"
Q3_NAMES = ["Coil", "Helix", "Strand"]
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    else "cpu"
)

app = FastAPI(title="Protein Structure Predictor", version="1.0.0")
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


class PredictionRequest(BaseModel):
    sequence: str
    model: str = "bi_lstm"

    @field_validator("sequence")
    @classmethod
    def clean_sequence(cls, value: str) -> str:
        value = "".join(value.upper().split())
        if not value:
            raise ValueError("Enter an amino acid sequence.")
        if len(value) > 2000:
            raise ValueError("Sequence must be 2,000 residues or fewer.")
        invalid = sorted(set(value) - set(_AA_ALPHABET))
        if invalid:
            raise ValueError(f"Unsupported amino acid symbols: {', '.join(invalid)}")
        return value


def checkpoint_path(name: str) -> Path:
    default_name = "BiLSTM" if name == "bi_lstm" else "BiRNN"
    path = Path(
        os.getenv(
            f"PSSP_{name.upper()}_CHECKPOINT",
            ROOT / "checkpoints" / f"{default_name}_best.pt",
        )
    )
    if not path.is_absolute():
        path = ROOT / path
    return path


@lru_cache(maxsize=2)
def load_model(name: str):
    path = checkpoint_path(name)
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"No {name} checkpoint found. Train the model first or set PSSP_{name.upper()}_CHECKPOINT.")
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    embed_dim = state["embedding.0.weight"].shape[0]
    input_dim = state["embedding.0.weight"].shape[1]
    hidden_dim = state["q8_head.weight"].shape[1] // 2
    if input_dim != 21:
        raise HTTPException(
            status_code=503,
            detail=(
                f"The {name} checkpoint expects {input_dim} input features. "
                "Sequence-only web inference currently supports 21-feature CSV checkpoints."
            ),
        )
    if name == "bi_lstm":
        model = BiLSTM(BiLSTMConfig(input_dim=input_dim, embed_dim=embed_dim, hidden_dim=hidden_dim))
    else:
        model = BiRNN(BiRNNConfig(input_dim=input_dim, embed_dim=embed_dim, hidden_dim=hidden_dim))
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/styles.css")
def styles():
    return FileResponse(ROOT / "web" / "styles.css", media_type="text/css")


@app.get("/app.js")
def frontend_script():
    return FileResponse(ROOT / "web" / "app.js", media_type="text/javascript")


@app.get("/api/status")
def status():
    return {
        "device": str(DEVICE),
        "models": {
            name: checkpoint_path(name).is_file()
            for name in ("bi_lstm", "bi_rnn")
        },
    }


@app.post("/api/predict")
def predict(request: PredictionRequest):
    if request.model not in {"bi_lstm", "bi_rnn"}:
        raise HTTPException(status_code=400, detail="Choose bi_lstm or bi_rnn.")
    model = load_model(request.model)
    features = torch.zeros((1, len(request.sequence), 21), dtype=torch.float32)
    for i, aa in enumerate(request.sequence):
        features[0, i, _AA_TO_IDX[aa]] = 1.0
    with torch.inference_mode():
        output = model(features.to(DEVICE), torch.tensor([len(request.sequence)]))
        q8 = output.q8_preds[0, :len(request.sequence)].cpu()
        q3 = q8_preds_to_q3(q8)
        probs = output.q8_logits[0, :len(request.sequence)].softmax(-1).cpu()
    q8_indices = q8.tolist()
    q3_indices = q3.tolist()
    return {
        "model": request.model,
        "length": len(request.sequence),
        "sequence": request.sequence,
        "q8": "".join(Q8[i] for i in q8_indices),
        "q3": "".join(Q3[i] for i in q3_indices),
        "q8_names": [Q8_NAMES[i] for i in q8_indices],
        "q3_names": [Q3_NAMES[i] for i in q3_indices],
        "confidence": [round(float(probs[i, q8_indices[i]]), 4) for i in range(len(q8_indices))],
    }
