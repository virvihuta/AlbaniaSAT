# Endpoints for the grid points on the map (Regis)
# The grid: 3,056 fixed points over Albania, each with one prediction per year.
import json

from fastapi import APIRouter, HTTPException
from sqlalchemy import text

from db import engine
from patches import IMAGE_BASE_URL

router = APIRouter(prefix="/grid", tags=["Grid"])


# Must stay before /grid/{location_id}, otherwise FastAPI thinks "years" is a location
@router.get("/years")
def grid_years():
    """Years that have grid predictions, oldest first (for the year buttons on the map)."""
    with engine.connect() as db:
        rows = db.execute(text("SELECT DISTINCT year FROM grid_predictions ORDER BY year")).mappings().all()
    return [r["year"] for r in rows]


@router.get("/geojson")
def grid_geojson(year: int, region_id: int | None = None):
    """All grid points of one year as points for the map. ?year=2024 is required, ?region_id=3 is optional."""
    with engine.connect() as db:
        rows = db.execute(text("""
            SELECT DISTINCT ON (g.location_id)
                g.location_id, g.region_id, gp.year,
                ST_AsGeoJSON(g.center_geom, 6) AS geometry,
                c.code AS predicted_class,
                CAST(gp.confidence AS float) AS confidence,
                mv.label AS model_version,
                :base || gp.preview_path AS image_url
            FROM grid_points g
            JOIN grid_predictions gp ON gp.location_id = g.location_id
            JOIN land_cover_classes c ON c.id = gp.predicted_class_id
            JOIN model_versions mv ON mv.id = gp.model_version_id
            WHERE gp.year = :year
              AND (:region_id IS NULL OR g.region_id = :region_id)
            ORDER BY g.location_id, gp.model_version_id DESC
        """), {"base": IMAGE_BASE_URL, "year": year, "region_id": region_id}).mappings().all()

    # Each grid point becomes a GeoJSON feature: a point with information
    features = []
    for r in rows:
        features.append({
            "type": "Feature",
            "geometry": json.loads(r["geometry"]),
            "properties": {
                "location_id": r["location_id"],
                "region_id": r["region_id"],
                "year": r["year"],
                "predicted_class": r["predicted_class"],
                "confidence": r["confidence"],
                "model_version": r["model_version"],
                "image_url": r["image_url"],
            },
        })
    return {"type": "FeatureCollection", "features": features}


# Must stay at the end, after /grid/years and /grid/geojson
@router.get("/{location_id}")
def grid_point(location_id: str):
    """One grid point with its prediction in every year, so you can see how this place changed."""
    with engine.connect() as db:
        point = db.execute(text("""
            SELECT location_id, region_id,
                   ST_Y(center_geom) AS lat,
                   ST_X(center_geom) AS lon
            FROM grid_points
            WHERE location_id = :location_id
        """), {"location_id": location_id}).mappings().first()
        if not point:
            raise HTTPException(status_code=404, detail="Grid point not found")

        # One row per year (the newest model version if there are more)
        predictions = db.execute(text("""
            SELECT DISTINCT ON (gp.year)
                gp.year,
                c.code AS predicted_class,
                CAST(gp.confidence AS float) AS confidence,
                gp.probabilities,
                mv.label AS model_version,
                :base || gp.preview_path AS image_url
            FROM grid_predictions gp
            JOIN land_cover_classes c ON c.id = gp.predicted_class_id
            JOIN model_versions mv ON mv.id = gp.model_version_id
            WHERE gp.location_id = :location_id
            ORDER BY gp.year, gp.model_version_id DESC
        """), {"base": IMAGE_BASE_URL, "location_id": location_id}).mappings().all()

    return {**dict(point), "predictions": [dict(r) for r in predictions]}