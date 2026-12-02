# Virvi sends her results here (Regis)
import json
import os
from typing import Literal

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from db import engine

router = APIRouter(tags=["Ingest"])

# The 7 class codes (the same as in the table land_cover_classes). Other values → 422
ClassCode = Literal[
    "broadleaf_forest", "coniferous_forest", "cropland", "grass_shrub", "olive_grove", "built_up", "water"
]


def check_key(x_api_key: str):
    """Only Virvi's pipeline knows the ingest API key."""
    if x_api_key != os.environ["INGEST_API_KEY"]:
        raise HTTPException(status_code=401, detail="Wrong API key")


# ---------- Region summaries ----------

# The data Virvi sends
class ClassificationResult(BaseModel):
    region_id: int
    year: int
    model_version_id: int
    class_distribution: dict
    dominant_class_id: int
    patch_count: int
    ai_summary: str = ""
    # How sure the model is on average (0 to 1). Optional.
    mean_confidence: float | None = Field(default=None, ge=0, le=1)


@router.post("/ingest/classification", status_code=201)
def ingest(data: ClassificationResult, x_api_key: str = Header()):
    """Saves the classification result of one region and year (needs the ingest API key)."""
    # 1. Only with the right key
    check_key(x_api_key)

    # 2. Prepare the data (the distribution as JSON text)
    values = data.model_dump()
    values["class_distribution"] = json.dumps(data.class_distribution)

    # 3. Write to the database (insert new or replace the old result)
    try:
        with engine.begin() as db:
            db.execute(
                text("""
                    INSERT INTO region_year_summaries
                        (region_id, year, model_version_id, class_distribution,
                         dominant_class_id, patch_count, ai_summary, mean_confidence, generated_at)
                    VALUES
                        (:region_id, :year, :model_version_id, CAST(:class_distribution AS jsonb),
                         :dominant_class_id, :patch_count, :ai_summary, :mean_confidence, now())
                    ON CONFLICT (region_id, year, model_version_id) DO UPDATE SET
                        class_distribution = EXCLUDED.class_distribution,
                        dominant_class_id = EXCLUDED.dominant_class_id,
                        patch_count = EXCLUDED.patch_count,
                        ai_summary = EXCLUDED.ai_summary,
                        mean_confidence = EXCLUDED.mean_confidence,
                        generated_at = now()
                """),
                values,
            )
    except IntegrityError:
        raise HTTPException(status_code=400, detail="Wrong ID (region, model or class does not exist)") from None

    return {"status": "saved"}


# ---------- Grid points ----------

# One grid point with its prediction
class GridPoint(BaseModel):
    location_id: str = Field(pattern=r"^loc_\d{5}$")  # loc_00000 to loc_03055
    region_id: int | None = None
    lat: float = Field(ge=39, le=43)  # inside Albania
    lon: float = Field(ge=19, le=21.5)
    predicted_class: ClassCode
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[ClassCode, float]
    image_path: str | None = None  # for example rgb_jpgs/2024/loc_00000.jpg


# One upload: one year, one model, up to 500 points
class GridUpload(BaseModel):
    year: int = Field(ge=2015, le=2100)
    model_version_id: int
    points: list[GridPoint] = Field(min_length=1, max_length=500)


# Save the point, or update it if it already exists
SAVE_POINT = """
    INSERT INTO grid_points (location_id, region_id, center_geom)
    VALUES (:location_id, :region_id, ST_SetSRID(ST_MakePoint(:lon, :lat), 4326))
    ON CONFLICT (location_id) DO UPDATE SET
        region_id = EXCLUDED.region_id,
        center_geom = EXCLUDED.center_geom
"""

# Save the prediction, or replace it if this point already has one for this year and model
SAVE_PREDICTION = """
    INSERT INTO grid_predictions
        (location_id, year, model_version_id, predicted_class_id, confidence, probabilities, preview_path)
    VALUES
        (:location_id, :year, :model_version_id,
         (SELECT id FROM land_cover_classes WHERE code = :predicted_class),
         :confidence, CAST(:probabilities AS jsonb), :image_path)
    ON CONFLICT (location_id, year, model_version_id) DO UPDATE SET
        predicted_class_id = EXCLUDED.predicted_class_id,
        confidence = EXCLUDED.confidence,
        probabilities = EXCLUDED.probabilities,
        preview_path = EXCLUDED.preview_path,
        created_at = now()
"""


@router.post("/ingest/grid", status_code=201)
def ingest_grid(data: GridUpload, x_api_key: str = Header()):
    """Saves grid points and their predictions for one year, up to 500 points at once (needs the ingest API key)."""
    # 1. Only with the right key
    check_key(x_api_key)

    # 2. Prepare one row per point
    rows = []
    for point in data.points:
        row = point.model_dump()
        row["probabilities"] = json.dumps(point.probabilities)
        row["year"] = data.year
        row["model_version_id"] = data.model_version_id
        rows.append(row)

    # 3. Write to the database: first the points, then the predictions.
    #    If something fails, nothing is saved.
    try:
        with engine.begin() as db:
            db.execute(text(SAVE_POINT), rows)
            db.execute(text(SAVE_PREDICTION), rows)
    except IntegrityError:
        raise HTTPException(status_code=400, detail="Wrong ID (region or model version does not exist)") from None

    return {"status": "saved", "points": len(rows)}