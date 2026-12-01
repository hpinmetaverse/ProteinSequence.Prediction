# Deployment

## Container deployment

The repository includes a Dockerfile that installs the package, copies the web UI and the supplied checkpoints, and launches Uvicorn. The container listens on `0.0.0.0` and uses the platform-provided `PORT` value (default `8000`).

```bash
docker build -t pssp .
docker run --rm -e PORT=8000 -p 8000:8000 pssp
```

Configure the hosting service to build from the repository root using the included `Dockerfile`. The service must allow outbound-free inference; the model weights are loaded from the container filesystem. No external database or PSI-BLAST service is required for the current 21-feature sequence-only models.

## Configuration

- `PORT`: HTTP port supplied by the hosting platform.
- `PSSP_BI_LSTM_CHECKPOINT`: optional path to a trusted BiLSTM checkpoint.
- `PSSP_BI_RNN_CHECKPOINT`: optional path to a trusted BiRNN checkpoint.

Checkpoint paths may be absolute or relative to the application root. Restart the service after changing these variables. Do not accept checkpoint uploads from visitors: PyTorch checkpoint files use Python serialization and must be treated as trusted artifacts.

The web inference path supports checkpoints with a 21-feature one-hot input. A 42-feature NPY/PSSM checkpoint requires precomputed evolutionary features, which this service does not generate.

## Before publishing

1. Confirm the hosting platform has enough memory for PyTorch and a model checkpoint.
2. Build the container from the exact commit intended for deployment.
3. Verify `/api/status`, the web interface, and `/api/predict` against both supplied checkpoints.
4. Add the public service URL to the README after deployment.
5. Review the repository and dataset licensing terms before enabling public reuse.
