"""grid points and grid predictions (fixed inference grid over Albania)

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-02
"""
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade():
    # 3,056 fixed points over Albania, about 3 km apart.
    # A point keeps its id (loc_00000) in every year, so years can be compared.
    op.execute("""
        CREATE TABLE grid_points (
            location_id varchar(20) PRIMARY KEY,
            region_id integer REFERENCES regions(id),
            center_geom geometry(Point, 4326) NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)

    # The prediction of one point in one year (one row per point, year and model version)
    op.execute("""
        CREATE TABLE grid_predictions (
            id bigserial PRIMARY KEY,
            location_id varchar(20) NOT NULL REFERENCES grid_points(location_id) ON DELETE CASCADE,
            year smallint NOT NULL,
            model_version_id integer NOT NULL REFERENCES model_versions(id),
            predicted_class_id smallint NOT NULL REFERENCES land_cover_classes(id),
            confidence numeric NOT NULL CHECK (confidence BETWEEN 0 AND 1),
            probabilities jsonb,
            preview_path text,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (location_id, year, model_version_id)
        )
    """)

    # Indexes for the usual questions: points of a region, predictions of a year, points on the map
    op.execute("CREATE INDEX ix_grid_points_region ON grid_points (region_id)")
    op.execute("CREATE INDEX ix_grid_points_geom ON grid_points USING gist (center_geom)")
    op.execute("CREATE INDEX ix_grid_predictions_year ON grid_predictions (year)")


def downgrade():
    # The indexes are deleted together with the tables
    op.execute("DROP TABLE grid_predictions")
    op.execute("DROP TABLE grid_points")