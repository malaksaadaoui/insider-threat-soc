"""Missing data (data status): silent = quiet longer than the employee's own longest past break."""
import pandas as pd

from cyberia.behavior_agent import evolution


def test_silent_source_uses_own_past_breaks():
    # USB used every 10 days in the past: a quiet period of 6 days is normal for this person, 12 days is longer than ever
    usb_days = ["2026-01-01", "2026-01-11", "2026-01-21"]
    web_days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2026-01-01", "2026-02-02")]
    def built(last_web):
        web = pd.DataFrame({"user": "E1", "timestamp": [d for d in web_days if d <= last_web]})
        usb = pd.DataFrame({"user": "E1", "timestamp": usb_days})
        return {"modules": {"http": web, "device": usb}}
    s = evolution.data_status(built("2026-01-27"), ["E1"], "2026-01-27")["E1"]
    assert s["silent"] == [] and "logon" in s["missing"]
    s = evolution.data_status(built("2026-02-02"), ["E1"], "2026-02-02")["E1"]
    assert s["silent"] == ["USB device"]
    assert s["sources"]["USB device"]["longest_quiet_period_before_days"] == 10
