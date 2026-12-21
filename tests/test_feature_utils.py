import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.feature_utils import get_features, resolve_device


def test_resolve_device_explicit_cpu():
    assert resolve_device("cpu").type == "cpu"


def test_resolve_device_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device().type == "cpu"


def test_get_features_uses_cpu(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.device = None
            self.eval_called = False

        def to(self, device):
            self.device = device
            return self

        def eval(self):
            self.eval_called = True

        def __call__(self, img):
            assert img.device.type == "cpu"
            return torch.ones((img.shape[0], 4))

    monkeypatch.setattr(
        "src.image_utils.get_image",
        lambda app_id, match_precomputed_pipeline: np.zeros(
            (2, 2, 3),
            dtype=np.uint8,
        ),
    )
    model = FakeModel()
    features = get_features(
        100,
        lambda img: torch.zeros(3, 2, 2),
        model,
        device="cpu",
    )

    assert features.shape == (1, 4)
    assert model.device.type == "cpu"
    assert model.eval_called
