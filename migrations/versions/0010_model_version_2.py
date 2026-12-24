"""Add model version 2 (the retrained SoftCon model)

Revision ID: 0010
Revises: 0009
"""
from datetime import date

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None

# Values from Virvi. Fill in the TODOs before merging.
MODEL = {
    "id": 2,
    "label": "AlbaniaSAT-SoftCon-7class-v2",
    "architecture": "ResNet-50 (SoftCon/SSL4EO-S12 pretrained backbone, 18-band conv1)",
    "input_bands": 18,
    "accuracy": 0.81200,
    "f1_macro": None,          # TODO from Virvi
    "dataset_version_id": 1,   # TODO confirm with Virvi
    "trained_at": None,        # TODO from Virvi, for example date(2026, 12, 20)
    "notes": None,             # TODO from Virvi
}


def upgrade():
    op.get_bind().execute(
        sa.text("""
            INSERT INTO model_versions
                (id, label, architecture, input_bands, accuracy, f1_macro,
                 dataset_version_id, trained_at, notes)
            VALUES
                (:id, :label, :architecture, :input_bands, :accuracy, :f1_macro,
                 :dataset_version_id, :trained_at, :notes)
        """),
        MODEL,
    )

    # id is SERIAL. We set it by hand, so the counter has to move up too.
    # Otherwise the next automatic insert would try an id that already exists.
    op.execute("""
        SELECT setval(pg_get_serial_sequence('model_versions', 'id'),
                      (SELECT MAX(id) FROM model_versions))
    """)


def downgrade():
    # Fails on purpose while grid predictions still point to model 2
    op.execute("DELETE FROM model_versions WHERE id = 2")

    # Put the counter back. On an empty table the next id is 1 again.
    op.execute("""
        SELECT setval(pg_get_serial_sequence('model_versions', 'id'),
                      COALESCE((SELECT MAX(id) FROM model_versions), 1),
                      (SELECT MAX(id) FROM model_versions) IS NOT NULL)
    """)