import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.dataset import load_config, load_data
from src.modeling.predict import Predictor

client = TestClient(app)


@pytest.fixture(scope="module")
def engine():
    test = load_data(load_config())[1]
    return test[test.unit == 24]


def test_data_loading(engine):
    assert len(engine) > 30 and "label" in engine


def test_model_output(engine):
    out = Predictor().predict_history(engine)
    assert len(out) == len(engine) and out.probability.between(0, 1).all()


def test_recent_window_matches_full_history(engine):
    p = Predictor()
    assert p.predict_latest(engine.tail(31))["failure_probability"] == pytest.approx(
        p.predict_latest(engine)["failure_probability"], abs=1e-6)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict_endpoint(engine):
    body = {"unit": 24, "readings": engine.drop(columns=["unit", "rul", "label"]).tail(40).to_dict("records")}
    r = client.post("/predict", json=body)
    assert r.status_code == 200 and 0 <= r.json()["failure_probability"] <= 1


def test_bad_request():
    assert client.post("/predict", json={"unit": 1, "readings": [{"cycle": 1}]}).status_code == 422


def test_gap_in_cycles_rejected(engine):
    with pytest.raises(ValueError):
        Predictor().predict_history(engine.iloc[[0, 2]])
