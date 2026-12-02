# Public news endpoints: only published articles, newest first.
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import text

from db import engine

router = APIRouter(prefix="/articles", tags=["Articles"])

# Allowed topics (the same list as the check in the database). Other values → 422
Category = Literal["urban_growth", "forests", "coast", "agriculture", "methodology"]

# Allowed languages. Other values → 422
Language = Literal["en", "sq", "de"]

# Same filter for the list and for the count. The search also looks in the translated titles.
FILTER = """
    WHERE a.status = 'published'
      AND (lower(a.title) LIKE :q
           OR lower(coalesce(a.summary, '')) LIKE :q
           OR lower(coalesce(a.title_sq, '')) LIKE :q
           OR lower(coalesce(a.title_de, '')) LIKE :q)
      AND (:year IS NULL OR EXTRACT(YEAR FROM a.published_at) = :year)
      AND (:category IS NULL OR a.category = :category)
"""


def translated(column: str, lang: str) -> str:
    """SQL for one text column in the chosen language.
    If the translation is NULL or empty, the English text is used.
    lang can only be en, sq or de (FastAPI checks it), so it is safe in the SQL text."""
    if lang == "en":
        return f"a.{column}"
    return f"COALESCE(NULLIF(a.{column}_{lang}, ''), a.{column}) AS {column}"


def columns(lang: str) -> str:
    """The columns for the list and for one article, in the chosen language."""
    return f"""
        a.id, {translated("title", lang)}, a.slug, {translated("summary", lang)},
        a.image_url, a.published_at, a.category, u.display_name AS author
    """


@router.get("")
def list_articles(
    q: str = "",
    year: int | None = None,
    category: Category | None = None,
    lang: Language = "en",
    page: int = Query(1, ge=1),
    page_size: int = Query(9, ge=1, le=50),
):
    """Published articles, page by page. Optional search (?q=...), year (?year=2025), topic (?category=forests)
    and language (?lang=sq or de, English is the fallback)."""
    params = {"q": f"%{q.lower()}%", "year": year, "category": category}
    with engine.connect() as db:
        total = db.execute(
            text(f"SELECT count(*) FROM articles a {FILTER}"),
            params,
        ).scalar()
        rows = db.execute(
            text(f"""
                SELECT {columns(lang)}
                FROM articles a LEFT JOIN users u ON u.id = a.author_id
                {FILTER}
                ORDER BY a.published_at DESC, a.id DESC
                LIMIT :limit OFFSET :offset
            """),
            {**params, "limit": page_size, "offset": (page - 1) * page_size},
        ).mappings().all()
    return {"items": [dict(r) for r in rows], "total": total, "page": page, "page_size": page_size}


# Must stay before /{slug}, otherwise FastAPI thinks "years" is a slug
@router.get("/years")
def list_years():
    """Years with published articles and how many, newest year first."""
    with engine.connect() as db:
        rows = db.execute(text("""
            SELECT CAST(EXTRACT(YEAR FROM published_at) AS int) AS year, count(*) AS count
            FROM articles
            WHERE status = 'published'
            GROUP BY year
            ORDER BY year DESC
        """)).mappings().all()
    return [dict(r) for r in rows]


@router.get("/{slug}")
def get_article(slug: str, lang: Language = "en"):
    """One published article with its full content. Optional ?lang=sq or de, English is the fallback."""
    with engine.connect() as db:
        row = db.execute(
            text(f"""
                SELECT {columns(lang)}, {translated("content", lang)}
                FROM articles a LEFT JOIN users u ON u.id = a.author_id
                WHERE a.status = 'published' AND a.slug = :slug
            """),
            {"slug": slug},
        ).mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail="Article not found")
    return dict(row)