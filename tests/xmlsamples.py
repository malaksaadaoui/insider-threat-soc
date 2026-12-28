NS = 'xmlns="http://schemas.microsoft.com/win/2004/08/events/event"'


def win_xml(eid: int, record: int, time: str, computer: str = "PC-0001.lab.local", **data) -> str:
    d = "".join(f'<Data Name="{k}">{v}</Data>' for k, v in data.items())
    return (f'<Event {NS}><System><Provider Name="Microsoft-Windows-Security-Auditing"/><EventID>{eid}</EventID><TimeCreated SystemTime="{time}"/>'
            f'<EventRecordID>{record}</EventRecordID><Channel>Security</Channel><Computer>{computer}</Computer></System><EventData>{d}</EventData></Event>')
