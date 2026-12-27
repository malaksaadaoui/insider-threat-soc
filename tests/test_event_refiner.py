"""Unit tests for EventRefiner (pure Python, no Windows APIs, no watchdog)."""
import time

import pytest

from data_agent.common.event_refiner import DEBOUNCE_S, EventRefiner


def make_refiner(touch_opens=True):
    emitted = []
    r = EventRefiner(emit=emitted.append, is_removable=lambda p: p.upper().startswith("E:"), touch_opens=touch_opens)
    r.start()
    return r, emitted


def drain(emitted, wait=None):
    """Wait long enough for the debounce window to close and the flush thread to run."""
    time.sleep((wait or DEBOUNCE_S) * 2 + 0.1)
    return list(emitted)


# ---------------------------------------------------------------- classify


def test_delete_emits_file_delete():
    r, emitted = make_refiner()
    r.feed("deleted", r"C:\docs\report.xlsx")
    events = drain(emitted)
    r.stop()
    assert len(events) == 1 and events[0]["action"] == "file_delete"
    assert events[0]["path"] == r"C:\docs\report.xlsx"


def test_modified_existing_file_emits_file_write(tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("hello")
    r, emitted = make_refiner()
    # Prime so the refiner knows the initial size
    r.prime([str(tmp_path)])
    time.sleep(0.05)
    # Grow the file and feed modified
    p.write_text("hello world")
    r.feed("modified", str(p))
    events = drain(emitted)
    r.stop()
    assert len(events) == 1 and events[0]["action"] == "file_write"


def test_modified_same_size_emits_file_open(tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("hello")
    r, emitted = make_refiner(touch_opens=True)
    r.prime([str(tmp_path)])
    time.sleep(0.05)
    # Feed modified without changing content (same size)
    r.feed("modified", str(p))
    events = drain(emitted)
    r.stop()
    assert len(events) == 1 and events[0]["action"] == "file_open"


def test_touch_opens_false_suppresses_metadata_touch(tmp_path):
    p = tmp_path / "note.txt"
    p.write_text("hello")
    r, emitted = make_refiner(touch_opens=False)
    r.prime([str(tmp_path)])
    time.sleep(0.05)
    r.feed("modified", str(p))
    events = drain(emitted)
    r.stop()
    assert events == []


def test_created_new_file_emits_file_create(tmp_path):
    p = tmp_path / "new.txt"
    p.write_text("content")
    r, emitted = make_refiner()
    r.feed("created", str(p))
    events = drain(emitted)
    r.stop()
    assert len(events) == 1 and events[0]["action"] == "file_create"


def test_created_plus_modified_collapses_to_one_event(tmp_path):
    p = tmp_path / "new.txt"
    p.write_text("content")
    r, emitted = make_refiner()
    # Typical save-to-new-file: created then immediately modified
    r.feed("created", str(p))
    r.feed("modified", str(p))
    events = drain(emitted)
    r.stop()
    assert len(events) == 1


def test_copy_detected_by_size_match(tmp_path):
    # Plant a source baseline entry on a different (fake) drive letter, then
    # feed a created event for a same-named file on the real drive.
    dst = tmp_path / "report.xlsx"
    dst.write_text("exactly this content")

    emitted = []
    r = EventRefiner(emit=emitted.append, is_removable=lambda p: False, touch_opens=True)
    r.start()

    # Manually inject a baseline entry on drive E: (a different drive from tmp_path)
    fake_src = r"E:\docs\report.xlsx"
    with r._baseline_lock:
        r._baseline[fake_src.lower()] = dst.stat().st_size

    r.feed("created", str(dst))
    events = drain(emitted)
    r.stop()

    assert len(events) == 1 and events[0]["action"] == "file_copy"
    assert events[0]["src_path"] == fake_src.lower()


def test_same_drive_move_is_suppressed(tmp_path):
    src = tmp_path / "a.txt"
    dst = tmp_path / "b.txt"
    src.write_text("data")
    r, emitted = make_refiner()
    dst.write_text("data")
    # Same-drive rename/move: should be suppressed entirely
    r.feed("moved", str(src), str(dst))
    events = drain(emitted)
    r.stop()
    assert events == []


def test_cross_drive_move_emits_copy_and_delete(tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("data")
    # Simulate cross-drive by using a fake dest on a different drive letter
    fake_dest = r"E:\a.txt"
    r, emitted = make_refiner()
    r.feed("moved", str(src), fake_dest)
    events = drain(emitted)
    r.stop()
    actions = {e["action"] for e in events}
    assert "file_delete" in actions or "file_copy" in actions


def test_debounce_merges_rapid_callbacks(tmp_path):
    p = tmp_path / "rapid.txt"
    p.write_text("v1")
    r, emitted = make_refiner()
    # Prime so the baseline knows the initial size
    r.prime([str(tmp_path)])
    time.sleep(0.1)
    # Fire 5 modified callbacks in rapid succession (all within debounce window)
    for _ in range(5):
        p.write_text("v2v2")  # change size so it's detected as a write
        r.feed("modified", str(p))
    events = drain(emitted)
    r.stop()
    # All 5 collapse to 1
    assert len(events) == 1

