# Tests for grid.py (Regis)
# These tests do not write anything to the database.
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_grid_years():
    r = client.get("/grid/years")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_grid_geojson_without_year():
    r = client.get("/grid/geojson")
    assert r.status_code == 422


def test_grid_geojson_year_without_data():
    r = client.get("/grid/geojson?year=1990")
    assert r.status_code == 200
    data = r.json()
    assert data["type"] == "FeatureCollection"
    assert data["features"] == []


def test_grid_geojson_format():
    # Only if there is already data: check the first point
    years = client.get("/grid/years").json()
    if years:
        features = client.get(f"/grid/geojson?year={years[0]}").json()["features"]
        assert features[0]["geometry"]["type"] == "Point"
        assert "predicted_class" in features[0]["properties"]


def test_grid_point_not_found():
    r = client.get("/grid/loc_99999")
    assert r.status_code == 404