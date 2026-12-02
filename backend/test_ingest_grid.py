# Tests for POST /ingest/grid (Regis)
# These tests do not write anything to the database: they all stop at the checks.
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

PROBABILITIES = {
    "broadleaf_forest": 0.01,
    "coniferous_forest": 0.02,
    "cropland": 0.87,
    "grass_shrub": 0.05,
    "olive_grove": 0.03,
    "built_up": 0.01,
    "water": 0.01,
}


def make_point(**changes):
    """A correct grid point. With changes you can make one field wrong."""
    point = {
        "location_id": "loc_00000",
        "region_id": 1,
        "lat": 41.1,
        "lon": 19.8,
        "predicted_class": "cropland",
        "confidence": 0.87,
        "probabilities": PROBABILITIES,
        "image_path": "rgb_jpgs/2024/loc_00000.jpg",
    }
    point.update(changes)
    return point


def upload(points, key="wrong-key"):
    body = {"year": 2024, "model_version_id": 1, "points": points}
    return client.post("/ingest/grid", json=body, headers={"x-api-key": key})


def test_grid_wrong_key():
    r = upload([make_point()])
    assert r.status_code == 401


def test_grid_without_key():
    r = client.post("/ingest/grid", json={"year": 2024, "model_version_id": 1, "points": [make_point()]})
    assert r.status_code == 422


def test_grid_wrong_location_id():
    r = upload([make_point(location_id="point_1")])
    assert r.status_code == 422


def test_grid_wrong_class():
    r = upload([make_point(predicted_class="forest")])
    assert r.status_code == 422


def test_grid_wrong_probability_class():
    r = upload([make_point(probabilities={"forest": 1.0})])
    assert r.status_code == 422


def test_grid_point_outside_albania():
    r = upload([make_point(lat=48.2, lon=16.4)])  # Vienna
    assert r.status_code == 422


def test_grid_confidence_too_big():
    r = upload([make_point(confidence=1.5)])
    assert r.status_code == 422


def test_grid_no_points():
    r = upload([])
    assert r.status_code == 422


def test_grid_too_many_points():
    r = upload([make_point()] * 501)
    assert r.status_code == 422