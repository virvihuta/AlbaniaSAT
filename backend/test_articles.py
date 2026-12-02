# Tests for articles.py and admin_articles.py (Regis)
# These tests do not write anything to the database.
from fastapi.testclient import TestClient

from articles import translated
from main import app

client = TestClient(app)


def test_articles_format():
    r = client.get("/articles?page=1&page_size=1")
    assert r.status_code == 200
    data = r.json()
    assert data["page"] == 1
    assert data["page_size"] == 1
    assert len(data["items"]) <= 1
    assert "total" in data


def test_articles_page_size_too_big():
    r = client.get("/articles?page_size=51")
    assert r.status_code == 422


def test_articles_page_zero():
    r = client.get("/articles?page=0")
    assert r.status_code == 422


def test_admin_articles_without_token():
    r = client.get("/admin/articles")
    assert r.status_code == 401


def test_articles_years():
    r = client.get("/articles/years")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_articles_year_without_articles():
    r = client.get("/articles?year=1990")
    assert r.status_code == 200
    assert r.json()["total"] == 0


def test_articles_wrong_category():
    r = client.get("/articles?category=abc")
    assert r.status_code == 422


def test_articles_category_filter():
    r = client.get("/articles?category=forests")
    assert r.status_code == 200
    assert "total" in r.json()


def test_admin_articles_wrong_status():
    r = client.get("/admin/articles?status=abc")
    assert r.status_code in (401, 422)


def test_article_by_slug():
    # Take the newest article and open it by its slug
    items = client.get("/articles?page_size=1").json()["items"]
    if items:
        r = client.get("/articles/" + items[0]["slug"])
        assert r.status_code == 200
        assert "content" in r.json()


def test_article_by_slug_not_found():
    r = client.get("/articles/this-slug-does-not-exist")
    assert r.status_code == 404


# Translations

def test_translated_english():
    assert translated("title", "en") == "a.title"


def test_translated_albanian():
    sql = translated("title", "sq")
    assert "a.title_sq" in sql
    assert sql.endswith("AS title")


def test_articles_language_sq():
    r = client.get("/articles?lang=sq&page_size=3")
    assert r.status_code == 200
    # Every article has a title: the translation or the English fallback
    for item in r.json()["items"]:
        assert item["title"]


def test_articles_wrong_language():
    r = client.get("/articles?lang=fr")
    assert r.status_code == 422


def test_article_by_slug_german():
    items = client.get("/articles?page_size=1").json()["items"]
    if items:
        r = client.get("/articles/" + items[0]["slug"] + "?lang=de")
        assert r.status_code == 200
        assert r.json()["title"]
        assert r.json()["content"]


def test_article_by_slug_wrong_language():
    r = client.get("/articles/any-slug?lang=fr")
    assert r.status_code == 422


def test_admin_article_by_id_without_token():
    r = client.get("/admin/articles/1")
    assert r.status_code == 401