"""SOC dashboard (cyberia/dashboard/soc.py + /api/soc/*): observed vs expected wording, and the API on the real pipeline
results when they exist on this machine (skipped otherwise: they are generated data, not part of the repository)."""
import pytest

from cyberia.dashboard.soc import observed_expected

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
        from cyberia.dashboard.app import create_app
        app = create_app("unified")
    except Exception as e:                                    # no pipeline results on this machine
        pytest.skip(f"dashboard data not available: {e}")
    c = TestClient(app)
    if c.get("/api/soc/overview").status_code != 200:
        pytest.skip("no pipeline results (run python -m cyberia.pipeline run)")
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
    assert client.get("/api/soc/cases").status_code == 404        # the Decision Agent is removed for now
    assert client.get("/").status_code == 200 and client.get("/classic").status_code == 404
    html = client.get("/").text   # incident pages moved from the removed classic view into the SOC view
    assert all(k in html for k in ("incidentPage", "/excel", "/investigate", "/resolve", "/explain", "/api/live"))
