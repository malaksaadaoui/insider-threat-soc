"""The LLM explanation of a red event: code checks the answer and remembers it."""
import json

from cyberia.behavior_agent import event_explain as ee

PACK = {"event": {"employee": "X", "source": "file", "time": "2026-12-08 14:35:33", "what": "file_open hib.txt",
                  "surprise": 5.025, "limit_of_source": 4.766, "verdict": "alert"},
        "most_unexpected": [{"what": "extension .txt", "times_more_than_usual": 316.47}],
        "employee": {"days_with_activity": 2, "personal_card": "not yet"}}
GOOD = {"in_plain_words": "X opened hib.txt. The surprise 5.025 is above the limit 4.766.",
        "most_likely": "new employee or little history", "why": "Only 2 days of activity.",
        "possible_explanations": [{"explanation": "a normal text file", "innocent": True},
                                  {"explanation": "it could be data taken from a USB stick", "innocent": False}],
        "what_to_check": ["ask what the file is"]}


def test_good_answer_passes():
    assert ee.validate(GOOD, PACK) == []


def test_choice_must_be_from_the_list():
    assert any("most_likely" in e for e in ee.validate({**GOOD, "most_likely": "malicious insider"}, PACK))


def test_needs_an_innocent_explanation():
    bad = {**GOOD, "possible_explanations": [{"explanation": "theft", "innocent": False}]}
    assert any("innocent" in e for e in ee.validate(bad, PACK))


def test_no_verdict_words_and_no_invented_numbers():
    bad = {**GOOD, "why": "This is malicious and proves theft of 77 files."}
    errs = " ".join(ee.validate(bad, PACK))
    assert "forbidden" in errs and "77" in errs


def test_explain_retries_then_remembers(tmp_path, monkeypatch):
    monkeypatch.setattr(ee, "path", lambda ds: tmp_path / "x.json")

    class Fake:
        calls = 0

        def complete(self, msgs):
            Fake.calls += 1
            return json.dumps({**GOOD, "most_likely": "bad"} if Fake.calls == 1 else GOOD), "fake"

    out = ee.explain("t", "file:1", PACK, reasoner=Fake())
    assert out["status"] == "explained" and Fake.calls == 2
    again = ee.explain("t", "file:1", PACK, reasoner=Fake())      # same evidence: no new LLM call
    assert Fake.calls == 2 and again["hash"] == out["hash"]
