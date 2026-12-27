from datetime import datetime, timezone

from data_agent.common.identity import Identity
from data_agent.common.parsers import (Collapser, PathResolver, SessionDeduper, access_activity, file_event, logon_event, parse_event_xml, parse_system_time)
from tests.xmlsamples import win_xml

ID = Identity()
T = "2026-11-22T08:30:12.1234567Z"


def logon_rec(eid=4624, rid=1, **kw):
    data = dict(TargetUserName="jdoe", TargetDomainName="LAB", TargetLogonId="0x1a2b", LogonType="2", IpAddress="-") | kw
    return parse_event_xml(win_xml(eid, rid, T, **data))


def test_seven_digit_system_time():
    assert parse_system_time(T) == datetime(2026, 11, 22, 8, 30, 12, 123456, tzinfo=timezone.utc)


def test_logon_basic():
    ev, why = logon_event(logon_rec(), ID)
    assert why == "" and (ev.modality, ev.activity, ev.user, ev.host) == ("logon", "Logon", "JDOE", "PC-0001")
    assert ev.payload["logon_type"] == 2 and ev.ts_utc.tzinfo is not None


def test_logon_noise_is_dropped():
    assert logon_event(logon_rec(TargetUserName="PC-0001$"), ID)[1] == "noise_account"
    assert logon_event(logon_rec(TargetUserName="DWM-2"), ID)[1] == "noise_account"
    assert logon_event(logon_rec(LogonType="5"), ID)[1] == "non_interactive_logon_type"      # service logon
    assert logon_event(logon_rec(LogonType="3"), ID)[1] == "non_interactive_logon_type"      # network logon


def test_logon_type_7_unlock_is_accepted():
    # LogonType=7 (unlock) is in INTERACTIVE_LOGON_TYPES so both Logon and Logoff are kept.
    ev, why = logon_event(logon_rec(LogonType="7"), ID)
    assert why == "" and ev.activity == "Logon"
    ev2, why2 = logon_event(logon_rec(4634, rid=2, LogonType="7"), ID)
    assert why2 == "" and ev2.activity == "Logoff"


def test_duplicate_logoff_within_window_is_suppressed():
    # Windows fires two 4634 events (different logon_id handles) for one sign-out.
    d = SessionDeduper()
    a, _ = logon_event(logon_rec(4634, 10), ID, dedup=d)
    b, why = logon_event(logon_rec(4634, 11), ID, dedup=d)
    assert a.activity == "Logoff" and b is None and why == "duplicate_within_window"


def test_ids_stable_across_reads():
    assert logon_event(logon_rec(rid=5), ID)[0].event_id == logon_event(logon_rec(rid=5), ID)[0].event_id
    assert logon_event(logon_rec(rid=5), ID)[0].event_id != logon_event(logon_rec(rid=6), ID)[0].event_id


def test_user_map(tmp_path):
    p = tmp_path / "m.json"; p.write_text('{"jdoe": "acm2278"}')
    assert logon_event(logon_rec(), Identity(p))[0].user == "ACM2278"


def test_access_masks():
    assert access_activity(0x2) == "File Write" and access_activity(0x4) == "File Write"
    assert access_activity(0x1) == "File Open" and access_activity(0x10000) == "File Delete"
    assert access_activity(0x80) is None and access_activity(0x100000) is None        # attributes / synchronise only


def file_rec(rid=1, mask="0x2", obj=r"\Device\HarddiskVolume7\reports\q3.xlsx", proc=r"C:\Windows\explorer.exe", time=T):
    return parse_event_xml(win_xml(4663, rid, time, SubjectUserName="jdoe", SubjectDomainName="LAB", ObjectType="File", ObjectName=obj, AccessMask=mask,
                                   ProcessName=proc, HandleId="0x44"))


def test_file_event_resolves_nt_path_and_flags():
    res = PathResolver(lambda: {r"\Device\HarddiskVolume7": "E:"})
    ev, why = file_event(file_rec(), ID, res)
    assert why == "" and ev.payload["path"] == r"E:\reports\q3.xlsx" and ev.payload["drive"] == "E:"
    assert (ev.activity, ev.payload["to_removable"], ev.payload["from_removable"], ev.payload["process"]) == ("File Write", True, False, "explorer.exe")
    ev2, _ = file_event(file_rec(rid=2, mask="0x1"), ID, res)
    assert (ev2.activity, ev2.payload["from_removable"]) == ("File Open", True)


def test_path_resolver_rebuilds_map_for_a_new_usb_volume():
    V7, V9, V3 = r"\Device\HarddiskVolume7", r"\Device\HarddiskVolume9", r"\Device\HarddiskVolume3"
    state = {V7: "E:"}
    calls = []
    def provider():
        calls.append(1); return dict(state)
    res = PathResolver(provider)
    assert res.to_dos(V7 + r"\a.doc") == (r"E:\a.doc", "E:") and len(calls) == 1
    assert res.to_dos(V7 + r"\b.doc") == (r"E:\b.doc", "E:") and len(calls) == 1      # cached: no new lookup
    state[V9] = "F:"                                                                  # a second USB stick is plugged in
    assert res.to_dos(V9 + r"\c.doc") == (r"F:\c.doc", "F:") and len(calls) == 2      # unknown volume: map rebuilt once
    assert res.to_dos(V3 + r"\x.doc") == (V3 + r"\x.doc", "")                         # not mapped at all: kept as is


def test_file_collapse_and_noise():
    res, col = PathResolver(lambda: {r"\Device\HarddiskVolume7": "E:"}), Collapser(1.0)
    assert file_event(file_rec(rid=1), ID, res, col)[0] is not None
    assert file_event(file_rec(rid=2, time="2026-11-22T08:30:12.5000000Z"), ID, res, col)[1] == "collapsed_repeat"
    assert file_event(file_rec(rid=3, time="2026-11-22T08:30:20.0000000Z"), ID, res, col)[0] is not None      # later: a new event
    assert file_event(file_rec(rid=4, mask="0x80"), ID, res)[1] == "attribute_only_access"

