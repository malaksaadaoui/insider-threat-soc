# Email Agent - Mailpit Integration

## Overview

The email agent monitors email activity by collecting emails from [Mailpit](https://github.com/axllent/mailpit), a local SMTP testing server with an HTTP API.

## Architecture

```
[Application] --SMTP--> [Mailpit:1025] --HTTP API--> [Email Agent] --> [Spool] --> [Server]
                            |
                         Web UI: localhost:8025
```

## Features

- **Real-time monitoring**: Polls Mailpit API every 10 seconds
- **Incremental collection**: Tracks last seen message ID to avoid duplicates
- **Full metadata**: Captures sender, recipients, subject, size, attachments
- **State persistence**: Resumes from last position after restart
- **CERT CSV export**: Exports to `email.csv` in CERT format

## Setup

### 1. Install Mailpit

**Windows (Scoop):**
```powershell
scoop install mailpit
```

**macOS (Homebrew):**
```bash
brew install mailpit
```

**Docker:**
```bash
docker run -d -p 8025:8025 -p 1025:1025 axllent/mailpit
```

**Binary Download:**
Download from https://github.com/axllent/mailpit/releases

### 2. Start Mailpit

```bash
mailpit
```

Mailpit will start:
- **SMTP server**: `localhost:1025` (for sending emails)
- **Web UI**: `http://localhost:8025` (for viewing emails)
- **API**: `http://localhost:8025/api/v1` (used by email agent)

### 3. Configure the Agent

Edit `config.json`:

```json
{
  "agents": ["logon", "device", "file", "email"],
  "mailpit_url": "http://localhost:8025"
}
```

### 4. Test Email Collection

Send test emails:

```bash
python scripts/test_email_collection.py
```

This will:
1. Clear Mailpit
2. Send 3 test emails
3. Verify they appear in Mailpit

### 5. Run the Agent

```bash
python -m data_agent.run_agents --config config/config.json
```

The email agent will:
- Connect to Mailpit API
- Poll for new messages every 10 seconds
- Create Event objects with modality="email"
- Send events to the server

## Event Structure

### Event Object

```python
Event(
    event_id="<deterministic hash>",
    modality="email",
    host="HOSTNAME",
    user="USER1",  # Extracted from sender email
    ts_utc=datetime(2024, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
    activity="Email Send",  # or "Email Receive"
    source="mailpit",
    payload={
        "to": "user2@company.com, user3@company.com",
        "from": "user1@company.com",
        "subject": "Project Update",
        "size_bytes": 5432,
        "has_attachment": True,
        "attachment_count": 2,
        "attachment_names": ["report.pdf", "data.xlsx"],
        "message_id": "abc123xyz"
    }
)
```

### CERT CSV Format

**File**: `data/cert/email.csv`

| Column | Description | Example |
|--------|-------------|---------|
| `id` | Event ID (hash) | `a1b2c3d4e5f6...` |
| `date` | Local timestamp | `01/15/2024 10:30:45` |
| `user` | User ID (from sender) | `USER1` |
| `pc` | Host name | `PC-SALES01` |
| `to` | Recipient(s) | `user2@company.com` |
| `from` | Sender | `user1@company.com` |
| `subject` | Email subject | `Project Update` |
| `size_bytes` | Message size | `5432` |
| `has_attachment` | Attachment flag | `True` / `False` |
| `activity` | Activity type | `Email Send` / `Email Receive` |
| `content` | Email body (future) | `` (empty for now) |

## Usage Examples

### Send Email via SMTP (Python)

```python
import smtplib
from email.mime.text import MIMEText

msg = MIMEText("Meeting at 3 PM")
msg["From"] = "alice@company.com"
msg["To"] = "bob@company.com"
msg["Subject"] = "Meeting Reminder"

with smtplib.SMTP("localhost", 1025) as server:
    server.send_message(msg)
```

### Send Email via SMTP (PowerShell)

```powershell
Send-MailMessage `
    -From "alice@company.com" `
    -To "bob@company.com" `
    -Subject "Test Email" `
    -Body "This is a test" `
    -SmtpServer "localhost" `
    -Port 1025
```

### View Emails in Web UI

Open http://localhost:8025 in your browser to see all captured emails.

## Export to CERT CSV

```bash
python -m data_agent.export.to_cert_csv --db data/raw_events.db --out data/cert --tz UTC
```

This creates `data/cert/email.csv` with all email events.

## Synthetic Email Events

The agentic agent can generate synthetic email events for testing:

```json
{
  "action": "email_send",
  "offset_minutes": 5,
  "details": {
    "to": "manager@company.com",
    "from_addr": "user1@company.com",
    "subject": "Weekly Report",
    "size_bytes": 8000,
    "has_attachment": true
  }
}
```

The LLM planner will generate realistic email scenarios including:
- Normal communication patterns
- Suspicious bulk email sending
- Data exfiltration via email attachments
- After-hours email activity

## Troubleshooting

### Mailpit not accessible

**Error**: `Cannot connect to Mailpit at http://localhost:8025`

**Solution**:
1. Check if Mailpit is running: `mailpit --version`
2. Start Mailpit: `mailpit`
3. Test API: `curl http://localhost:8025/api/v1/messages`

### No emails appearing

**Check**:
1. Send test email: `python scripts/test_email_collection.py`
2. View Mailpit UI: http://localhost:8025
3. Check agent logs for errors
4. Verify `email` is in `config.json` agents list

### State file issues

If email agent keeps re-reading old messages:

```bash
# Clear state
rm data/email_agent_state.json

# Restart agent
python -m data_agent.run_agents --config config/config.json
```

## API Reference

### Mailpit API Endpoints

**List Messages:**
```
GET /api/v1/messages?limit=100
```

**Get Message Details:**
```
GET /api/v1/message/{id}
```

**Delete All Messages:**
```
DELETE /api/v1/messages
```

## Integration Notes

### Activity Types

- **Email Send**: Outgoing emails (default for Mailpit captures)
- **Email Receive**: Incoming emails (can be customized based on domain logic)

### User Extraction

User is extracted from sender email address:
- `user1@company.com` → `USER1`
- Falls back to hostname if no valid sender

### Timestamp Handling

- Mailpit timestamps are ISO 8601 (UTC)
- Converted to timezone-aware datetime objects
- Exported to CERT format with configurable timezone

## Performance

- **Polling interval**: 10 seconds (configurable)
- **Message limit**: 100 messages per poll
- **API timeout**: 10 seconds
- **State persistence**: JSON file (atomic writes)

## Security Notes

- Mailpit is for **local testing only**
- No authentication required
- Not suitable for production email monitoring
- For production: Use Exchange/Gmail APIs with proper OAuth2

## Future Enhancements

- [ ] Email body content extraction
- [ ] Attachment content analysis
- [ ] Email threading/conversation tracking
- [ ] Spam/phishing classification
- [ ] Domain-based send/receive classification
- [ ] Support for multiple Mailpit instances
- [ ] Email forwarding detection

## References

- **Mailpit**: https://github.com/axllent/mailpit
- **CERT Dataset**: https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247
- **Email RFC**: https://www.rfc-editor.org/rfc/rfc5322
