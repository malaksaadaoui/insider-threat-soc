"""SOC dashboard (behavior_agent/dashboard/soc.py + /api/soc/*): observed vs expected wording, and the API on the real pipeline
results when they exist on this machine (skipped otherwise: they are generated data, not part of the repository)."""
import pytest

from behavior_agent.dashboard.soc import observed_expected

HABITS = {"usual_start_of_activity": "08:30", "usual_end_of_activity": "17:30", "computers_used": [{"pc": "PC-1"}, {"pc": "PC-2"}]}


def test_daily_count_observed_vs_expected():
    oe = observed_expected("volume", "Daily summary — file to removable media: 52 today (45.4x the 30-day average)",
                           "file_to_removable_media_vs30d", None, "daily count of file to removable media", None, "2026-01-01 00:00")
    assert oe["observed"] == "file to removable media: 52 today"
    assert oe["expected"] == "about 1.1 per day (30-day average)"


def test_logon_time_and_pc_against_habits():
    t = observed_expected("authentication", "Logon on PC-1", "is_unusual_time", None, "", HABITS, "2026-01-01 03:12:00")
    assert (t["observed"], t["expected"]) == ("activity at 03:12", "usually 08:30–17:30")
    pc = observed_expected("authentication", "Logon on PC-9", "first_time_pc", None, "", HABITS, "2026-01-01 10:00:00")
    assert pc["expected"] == "usual computers: PC-1, PC-2"


def test_fallback_is_the_models_own_measure_and_never_repeats_a_summary():
    oe = observed_expected("email", "Send to a@company.com [BCC]", "uses_bcc", [["uses_bcc", 3.0, 0.5]], "uses BCC", None, "x")
    assert oe["model_ratio"] == 6.0 and "6× its usual size" in oe["expected"]
    vol = observed_expected("volume", "Daily summary — file: 3 today (2.0x the 30-day average)", "authentication_is_unusual_time",
                            None, "", None, "x")
    assert "Daily summary" not in vol["observed"]


@pytest.fixture(scope="module")
def client():
    try:
        from fastapi.testclient import TestClient
        from behavior_agent.dashboard.app import create_app
        app = create_app("unified", auth=False)       # the data API; sign-in is tested in test_dashboard_auth.py
    except Exception as e:                                    # no pipeline results on this machine
        pytest.skip(f"dashboard data not available: {e}")
    c = TestClient(app)
    if c.get("/api/soc/overview").status_code != 200:
        pytest.skip("no pipeline results (run python -m behavior_agent.pipeline run)")
    return c


def test_soc_api(client):
    o = client.get("/api/soc/overview").json()
    assert {"employees", "alerts_per_day", "open_periods"} <= set(o) and "cases" not in o
    days = o["alerts_per_day"]["days"]
    assert all(len(v) == len(days) for v in o["alerts_per_day"]["by_source"].values())
    u = o["employees"][0]["user"]
    U = client.get(f"/api/soc/user/{u}").json()
    assert U["user"] == u and "daily" in U and "periods" in U and "truth_days" not in U
    assert "truth_days" in client.get(f"/api/soc/user/{u}?truth=1").json()
    assert client.get("/api/soc/user/NOBODY-AT-ALL").status_code == 404
    cmp_ = client.get("/api/soc/compare").json()
    assert {"agreement", "users"} <= set(cmp_)
    assert client.get("/api/soc/cases").status_code == 404        # the old Decision Agent route stays removed
    assert client.get("/").status_code == 200 and client.get("/classic").status_code == 404
    html = client.get("/").text
    assert all(f"/static/{f}.js" in html for f in ("app", "charts", "cases", "case", "data", "lab"))
    js = client.get("/static/case.js").text + client.get("/static/app.js").text
    assert all(k in js for k in ("/excel", "/investigate", "/close", "/explain", "X-CYBERIA-Token"))


def test_cases_api(client):
    r = client.get("/api/cases").json()
    assert {"cases", "counts", "alerts", "verdicts", "threshold"} <= set(r) and "others" not in r
    assert all((c["peak"] or 0) > r["threshold"] and c["label"] == "sustained" for c in r["cases"])   # risk AND Behavior Agent agree
    assert r["counts"]["suspicious"] == len(r["cases"])
    prio = lambda c: int(c["rec"]["priority"][1]) if c["rec"] and c["rec"]["up_to_date"] and c["rec"]["status"] in ("pending", "approved", "info") \
        and c["rec"]["priority"] else 9
    keys = [(prio(c), -(c["peak"] or 0)) for c in r["cases"]]
    assert keys == sorted(keys)
    for c in r["cases"]:
        assert set(c["sources"]) <= {"authentication", "email", "device", "file", "http"}
    users = [e["user"] for e in client.get("/api/collection").json()["employees"]]
    x = client.get(f"/api/case/{users[0]}").json()
    assert x["user"] == users[0] and "timeline" in x and "truth_days" not in x["timeline"]
    assert all("truth" not in e for e in x["evidence"])                     # no ground truth without --demo
    assert client.get("/api/case/NOBODY-AT-ALL").status_code == 404
