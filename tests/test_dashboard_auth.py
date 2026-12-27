"""Dashboard sign-in: accounts (hashed passwords), sessions, sign-out, lockout, and the signed-in name in decisions."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from behavior_agent.dashboard import users
from behavior_agent.dashboard.app import create_app


@pytest.fixture
def setup(tmp_path):
    path = tmp_path / "users.json"
    users.set_password("ana", "correct-horse", path, display="Ana Analyst")
    return path, TestClient(create_app("no-such-dataset", token="T", users_path=path))


def test_passwords_are_hashed_and_checked(tmp_path):
    path = tmp_path / "u.json"
    users.set_password("ana", "correct-horse", path)
    raw = path.read_text()
    assert "correct-horse" not in raw and json.loads(raw)["users"]["ana"]["iterations"] >= 100_000
    known = users.load(path)
    assert users.verify("ana", "correct-horse", known) and not users.verify("ana", "wrong", known) and not users.verify("bob", "x", known)
    with pytest.raises(ValueError):
        users.set_password("ana", "short", path)
    with pytest.raises(ValueError):
        users.set_password("bad name!", "long-enough-1", path)


def test_everything_needs_a_session(setup):
    _, c = setup
    assert c.get("/", follow_redirects=False).status_code == 303 and c.get("/", follow_redirects=False).headers["location"] == "/login"
    assert c.get("/api/cases").status_code == 401 and c.get("/static/app.js").status_code == 401
    assert c.post("/api/case/U/close?verdict=watch", headers={"X-CYBERIA-Token": "T"}).status_code == 401
    assert c.get("/login").status_code == 200 and "Sign in" in c.get("/login").text


def test_sign_in_and_out(setup):
    _, c = setup
    assert c.post("/api/login", json={"username": "ana", "password": "nope"}).status_code == 401
    r = c.post("/api/login", json={"username": "ana", "password": "correct-horse"})
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower() and "samesite=strict" in r.headers["set-cookie"].lower()
    assert c.get("/api/me").json()["display"] == "Ana Analyst"
    assert c.get("/", follow_redirects=False).status_code == 200 and 'TOKEN = "T"' in c.get("/").text
    assert c.get("/login", follow_redirects=False).status_code == 303                   # already signed in
    assert c.post("/api/case/U/close?verdict=watch").status_code == 403                 # signed in, but no page token
    c.post("/api/logout")
    assert c.get("/api/cases").status_code == 401


def test_lockout_after_repeated_failures(setup):
    _, c = setup
    for _ in range(5):
        assert c.post("/api/login", json={"username": "ana", "password": "bad"}).status_code == 401
    assert c.post("/api/login", json={"username": "ana", "password": "correct-horse"}).status_code == 429


def test_no_account_page_explains_how_to_create_one(tmp_path):
    c = TestClient(create_app("no-such-dataset", users_path=tmp_path / "none.json"))
    assert 'if("1" === "1")' in c.get("/login").text
