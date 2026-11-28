# Tests for the endpoints in classification.py and ingest.py (Regis)
# Run from the backend folder: pytest -v
from fastapi.testclient import TestClient

from main import app

	# A "fake browser" that sends requests to our app
client = TestClient(app)


def test_regions():
    r = client.get("/regions")
    assert r.status_code == 200
    assert len(r.json()) == 12


def test_regions_geojson():
    r = client.get("/regions/geojson")
    assert r.status_code == 200
    assert r.json()["type"] == "FeatureCollection"
    assert len(r.json()["features"]) == 12


def test_classes():
    r = client.get("/classes")
    assert r.status_code == 200
    assert len(r.json()) == 7
    assert r.json()[0]["name_de"] == "Laubwald"
    assert r.json()[0]["code"] == "broadleaf_forest"


def test_years():
    r = client.get("/years")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_ingest_confidence_too_big():
    data = {
        "region_id": 10,
        "year": 2021,
        "model_version_id": 1,
        "class_distribution": {"0": 0.5},
        "dominant_class_id": 0,
        "patch_count": 1,
        "mean_confidence": 1.5,
    }
    r = client.post("/ingest/classification", json=data, headers={"X-API-Key": "falsch"})
    assert r.status_code == 422


def test_classification_years():
    r = client.get("/classification/10")
    assert r.status_code == 200
    assert r.json()["region_name"] == "Shkodër"


def test_classification_unknown_region():
    r = client.get("/classification/99")
    assert r.status_code == 404


def test_classification_wrong_type():
    r = client.get("/classification/abc/2021")
    assert r.status_code == 422


def test_ingest_wrong_key():
    data = {
        "region_id": 10,
        "year": 2021,
        "model_version_id": 1,
        "class_distribution": {"1": 0.5},
        "dominant_class_id": 1,
        "patch_count": 1,
    }
    r = client.post("/ingest/classification", json=data, headers={"X-API-Key": "falsch"})
    assert r.status_code == 401


def test_ingest_missing_data():
    r = client.post("/ingest/classification", json={}, headers={"X-API-Key": "falsch"})
    assert r.status_code == 422


def test_classes_have_the_website_colors():
    r = client.get("/classes")
    assert r.status_code == 200
    built_up = [c for c in r.json() if c["code"] == "built_up"][0]
    assert built_up["color_hex"] == "#8C5EC4"
    assert built_up["name_de"] == "Bebaute Fläche"