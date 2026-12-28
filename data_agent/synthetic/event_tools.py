
"""Legacy tool schemas for synthetic event generation.

The current DynamicScenarioPlanner uses complete JSON plans,
so these schemas are retained only for backward compatibility.
"""

FILE_TOOL_SCHEMA = {
    "name": "generate_file_event",
    "description": "Generate a file activity event.",
    "parameters": {
        "type": "object",
        "properties": {
            "activity": {
                "type": "string",
                "enum": ["file_open", "file_write", "file_copy", "file_delete"],
            },
            "timestamp_iso": {"type": "string"},
            "user": {"type": "string"},
            "pc": {"type": "string"},
            "path": {"type": "string"},
            "to_removable": {"type": "boolean"},
            "from_removable": {"type": "boolean"},
            "process": {"type": "string"},
            "drive": {"type": "string"},
        },
        "required": [
            "activity", "timestamp_iso", "user", "pc", "path",
            "to_removable", "from_removable",
        ],
    },
}

LOGON_TOOL_SCHEMA = {
    "name": "generate_logon_event",
    "description": "Generate a Windows logon or logoff event.",
    "parameters": {
        "type": "object",
        "properties": {
            "activity": {"type": "string", "enum": ["Logon", "Logoff"]},
            "timestamp_iso": {"type": "string"},
            "user": {"type": "string"},
            "pc": {"type": "string"},
            "logon_type": {"type": "integer"},
        },
        "required": ["activity", "timestamp_iso", "user", "pc"],
    },
}

DEVICE_TOOL_SCHEMA = {
    "name": "generate_device_event",
    "description": "Generate a USB connect or disconnect event.",
    "parameters": {
        "type": "object",
        "properties": {
            "activity": {"type": "string", "enum": ["Connect", "Disconnect"]},
            "timestamp_iso": {"type": "string"},
            "user": {"type": "string"},
            "pc": {"type": "string"},
            "drive": {"type": "string"},
            "volume_name": {"type": "string"},
            "volume_serial": {"type": "string"},
            "size_bytes": {"type": "integer"},
        },
        "required": ["activity", "timestamp_iso", "user", "pc", "drive"],
    },
}

HTTP_TOOL_SCHEMA = {
    "name": "generate_http_event",
    "description": "Generate a web visit or download event.",
    "parameters": {
        "type": "object",
        "properties": {
            "activity": {
                "type": "string",
                "enum": ["WWW Visit", "WWW Download"],
            },
            "timestamp_iso": {"type": "string"},
            "user": {"type": "string"},
            "pc": {"type": "string"},
            "url": {"type": "string"},
            "domain": {"type": "string"},
            "browser": {"type": "string"},
        },
        "required": [
            "activity", "timestamp_iso", "user", "pc", "url", "domain",
        ],
    },
}

EMAIL_TOOL_SCHEMA = {
    "name": "generate_email_event",
    "description": "Generate an email send or receive event.",
    "parameters": {
        "type": "object",
        "properties": {
            "activity": {
                "type": "string",
                "enum": ["Email Send", "Email Receive"],
            },
            "timestamp_iso": {"type": "string"},
            "user": {"type": "string"},
            "pc": {"type": "string"},
            "to": {"type": "string"},
            "from_addr": {"type": "string"},
            "subject": {"type": "string"},
            "size_bytes": {"type": "integer"},
            "has_attachment": {"type": "boolean"},
        },
        "required": [
            "activity", "timestamp_iso", "user", "pc", "to", "from_addr",
        ],
    },
}

ALL_TOOL_SCHEMAS = [
    FILE_TOOL_SCHEMA,
    LOGON_TOOL_SCHEMA,
    DEVICE_TOOL_SCHEMA,
    HTTP_TOOL_SCHEMA,
    EMAIL_TOOL_SCHEMA,
]


def get_tool_schemas() -> list[dict]:
    """Return legacy tool schemas."""
    return list(ALL_TOOL_SCHEMAS)
