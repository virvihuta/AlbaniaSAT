"""article translations in Albanian and German

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-02
"""
import sqlalchemy as sa
from alembic import op

# ---------------------------------------------------------------
# Names of this migration
# ---------------------------------------------------------------
revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

# Title, summary and content in Albanian (sq) and German (de).
# All are optional: if one is empty, the API shows the English text.
NEW_COLUMNS = ["title_sq", "summary_sq", "content_sq", "title_de", "summary_de", "content_de"]


def upgrade():
    for name in NEW_COLUMNS:
        op.add_column("articles", sa.Column(name, sa.Text(), nullable=True))


def downgrade():
    # Back in the opposite order
    for name in reversed(NEW_COLUMNS):
        op.drop_column("articles", name)