import pytest
from fastapi.testclient import TestClient

from driver_passenger_matching.api import app

client = TestClient(app)


def _payload(**overrides):
    body = {
        "riders": [
            {"id": "r1", "lat": 40.75, "lon": -73.98, "trip_miles": 2.0},
            {"id": "r2", "lat": 40.76, "lon": -73.97, "trip_miles": 3.5},
        ],
        "drivers": [
            {"id": "d1", "lat": 40.751, "lon": -73.981},
            {"id": "d2", "lat": 40.762, "lon": -73.972},
        ],
        "rule": "gale_shapley",
    }
    body.update(overrides)
    return body


def test_health_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_match_returns_stable_assignment():
    resp = client.post("/match", json=_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert body["blocking_pairs"] == 0
    assert len(body["matches"]) == 2
    matched_drivers = {m["driver_id"] for m in body["matches"]}
    assert matched_drivers == {"d1", "d2"}


@pytest.mark.parametrize(
    "overrides",
    [
        {"riders": [{"id": "r1", "lat": 200.0, "lon": -73.98, "trip_miles": 2.0}]},
        {"riders": [{"id": "r1", "lat": 40.75, "lon": -73.98, "trip_miles": -1.0}]},
        {"rule": "random"},
        {"drivers": [{"id": "d1", "lat": 40.75, "lon": -73.98},
                     {"id": "d1", "lat": 40.76, "lon": -73.97}]},
    ],
)
def test_malformed_input_returns_422(overrides):
    resp = client.post("/match", json=_payload(**overrides))
    assert resp.status_code == 422
