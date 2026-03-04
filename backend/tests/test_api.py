import torch
from fastapi.testclient import TestClient

from app.main import app
from app.models import EnsemblePredictor

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "Aquila AI"
    assert data["status"] == "operational"


def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "models_loaded" in data


def test_ensemble_forward_pass():
    model = EnsemblePredictor(
        input_dim=32,
        transformer_seq_len=60,
        lstm_seq_len=30,
        prediction_horizon=5,
        device="cpu",
    )
    model.eval()
    x = torch.randn(2, 60, 32)
    with torch.no_grad():
        outputs = model(x, return_components=True)
    assert outputs["predictions"].shape == (2, 5)
    assert outputs["confidence"].shape == (2, 1)
    assert outputs["weights"].shape == (2, 2)
