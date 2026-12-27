"""The file agent must never record the agent's own writes (exports, reports, spool), even when a watched folder such as
the Desktop contains the project: that would be a feedback loop of fake employee activity."""
import os

from data_agent.collectors.file_agent_watchdog import AGENT_ROOT, should_monitor_path


def test_own_folder_is_never_monitored_even_inside_a_watched_folder():
    parent = os.path.dirname(AGENT_ROOT.rstrip(os.sep))
    own = [os.path.join(AGENT_ROOT, "data", "cert", "file.csv"), os.path.join(AGENT_ROOT, "reports", "r.md"),
           os.path.join(AGENT_ROOT.upper(), "data", "spool.db-wal")]
    for p in own:
        assert not should_monitor_path(p, [parent], set())


def test_employee_files_and_usb_are_still_monitored():
    parent = os.path.dirname(AGENT_ROOT.rstrip(os.sep))
    assert should_monitor_path(os.path.join(parent, "report.docx"), [parent], set())
    assert should_monitor_path(AGENT_ROOT.rstrip(os.sep) + "_other" + os.sep + "x.txt", [parent], set())  # sibling folder
    assert should_monitor_path(r"E:\Backup\a.docx", [], {"E:"})
