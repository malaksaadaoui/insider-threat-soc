"""Link keys of an event, read from its one-line description (observed facts only). Two events of the SAME employee
that share a key are related, however far apart in time: the same file name (opened on Monday, copied to USB on
Thursday), USB activity, the same external mail domain, the same web domain. Keys are generic facts, not attack recipes.
Time is the other link (events close together, the daily summary with the events of its day): see trigger.py."""
from __future__ import annotations

import re

from behavior_agent import artifacts

INTERNAL = artifacts.INTERNAL_DOMAIN.lower()
_USB = re.compile(r"\s+[→←]\s+(TO|FROM) USB\s*$")
_MAIL = re.compile(r"[\w.+-]+@([\w-]+(?:\.[\w-]+)+)")
_LOCAL_WEB = ("127.0.0.1", "localhost", "intranet.")


def keys(module: str, what: str) -> list[str]:
    w = str(what or "")
    out = set()
    if module == "file":
        m = _USB.search(w)
        if m:
            out.add("usb")
        path = _USB.sub("", w).split(" ", 1)[1].strip() if " " in w else ""
        if path:
            name = re.split(r"[\\/]", path)[-1].lower()
            out.add("file:" + path.lower())
            if "." in name and len(name) > 4:
                out.add("filename:" + name)
    elif module == "device":
        out.add("usb")
    elif module == "email":
        for d in _MAIL.findall(w):
            d = d.lower()
            if d != INTERNAL and not d.endswith("." + INTERNAL):
                out.add("maildomain:" + d)
    elif module == "http":
        doms = w.split(":", 1)[1] if ":" in w else ""
        for d in doms.split(","):
            d = d.strip().lower()
            if d and not d.startswith(_LOCAL_WEB) and not d.endswith(INTERNAL):
                out.add("web:" + d)
    return sorted(out)
