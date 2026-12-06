"""row level security for faqs and the grid tables

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-07
"""
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

# These tables came with Alembic after the baseline.
# The baseline tables already got Row Level Security when we set up Supabase.
TABLES = ["faqs", "grid_points", "grid_predictions"]


def upgrade():
    # Turn on Row Level Security. Without policies nobody can read these tables
    # through the Supabase Data API. Our backend owns the tables and is not affected.
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")


def downgrade():
    # Back: turn Row Level Security off again
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")