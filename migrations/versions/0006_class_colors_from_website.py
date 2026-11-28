"""class colors and names from the website

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-28
"""
import sqlalchemy as sa
from alembic import op

# ---------------------------------------------------------------
# Names of this migration
# ---------------------------------------------------------------
revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

# ---------------------------------------------------------------
# The 7 classes like on the website (landCover.js and index.css) and in the thesis (table 8)
# ---------------------------------------------------------------
# code: (name_en, name_de, name_sq, color_hex)
NEW_CLASSES = {
    "broadleaf_forest": ("Broadleaf forest", "Laubwald", "Pyll gjethegjerë", "#4C9A3C"),
    "coniferous_forest": ("Coniferous forest", "Nadelwald", "Pyll halor", "#17643B"),
    "cropland": ("Cropland", "Ackerland", "Tokë bujqësore", "#F0A93B"),
    "grass_shrub": ("Grassland and shrubland", "Grünland und Buschland", "Livadhe dhe shkurre", "#CBD05A"),
    "olive_grove": ("Olive groves", "Olivenhaine", "Ullishte", "#8F9E6B"),
    "built_up": ("Built-up", "Bebaute Fläche", "Zonë e ndërtuar", "#8C5EC4"),
    "water": ("Water", "Wasser", "Ujëra", "#2B7FD4"),
}

# The values before this migration, so that downgrade can write them back
OLD_CLASSES = {
    "broadleaf_forest": ("Broadleaf forest", "Laubwald", "Pyll gjethegjerë", "#2E7D32"),
    "coniferous_forest": ("Coniferous forest", "Nadelwald", "Pyll halor", "#1B5E20"),
    "cropland": ("Cropland", "Ackerland", "Tokë bujqësore", "#F9A825"),
    "grass_shrub": ("Grassland and shrubland", "Grünland und Buschland", "Livadhe dhe shkurre", "#9CCC65"),
    "olive_grove": ("Olive groves", "Olivenhaine", "Ullishte", "#827717"),
    "built_up": ("Built-up", "Siedlung", "Zonë e ndërtuar", "#C62828"),
    "water": ("Water", "Gewässer", "Ujëra", "#1565C0"),
}

UPDATE_CLASS = """
    UPDATE land_cover_classes
    SET name_en = :name_en, name_de = :name_de, name_sq = :name_sq, color_hex = :color_hex
    WHERE code = :code
"""


def write_classes(classes):
    # Write names and color for every class, found by its code
    for code, (name_en, name_de, name_sq, color_hex) in classes.items():
        op.execute(sa.text(UPDATE_CLASS).bindparams(
            code=code, name_en=name_en, name_de=name_de, name_sq=name_sq, color_hex=color_hex,
        ))


def upgrade():
    # Colors and names like on the website
    write_classes(NEW_CLASSES)


def downgrade():
    # Back to the old colors and names
    write_classes(OLD_CLASSES)