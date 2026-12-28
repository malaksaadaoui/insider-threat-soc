"""Who is sitting at this PC? (WINDOWS ONLY, pywin32). WMI volume events carry no user, so the device agent attributes them to the active interactive session."""
from __future__ import annotations


def active_user() -> tuple[str, str] | None:
    """-> (username, domain) of the first active session that has a user, or None."""
    import win32ts
    h = win32ts.WTS_CURRENT_SERVER_HANDLE
    for s in win32ts.WTSEnumerateSessions(h):
        if s["State"] == win32ts.WTSActive:
            name = win32ts.WTSQuerySessionInformation(h, s["SessionId"], win32ts.WTSUserName)
            if name:
                return name, win32ts.WTSQuerySessionInformation(h, s["SessionId"], win32ts.WTSDomainName)
    return None
