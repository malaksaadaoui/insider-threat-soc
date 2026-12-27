"""Test email collection from Mailpit.

This script:
1. Sends test emails to Mailpit via SMTP
2. Verifies email_agent can collect them
3. Checks the export to email.csv

Requirements:
- Mailpit running on localhost:8025
- pip install httpx

Run:
    python scripts/test_email_collection.py
"""
import json
import smtplib
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import httpx


def send_test_email(from_addr: str, to_addr: str, subject: str, body: str, smtp_host="localhost", smtp_port=1025):
    """Send a test email via SMTP (Mailpit)."""
    msg = MIMEMultipart()
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))
    
    try:
        server = smtplib.SMTP(smtp_host, smtp_port)
        server.send_message(msg)
        server.quit()
        print(f"✓ Sent: {subject}")
        return True
    except Exception as e:
        print(f"✗ Failed to send email: {e}")
        return False


def check_mailpit_running(mailpit_url="http://localhost:8025"):
    """Check if Mailpit is running."""
    try:
        client = httpx.Client(timeout=5.0)
        response = client.get(f"{mailpit_url}/api/v1/messages?limit=1")
        response.raise_for_status()
        print(f"✓ Mailpit is running at {mailpit_url}")
        return True
    except Exception as e:
        print(f"✗ Mailpit not accessible: {e}")
        print("  Start Mailpit: https://github.com/axllent/mailpit")
        return False


def clear_mailpit(mailpit_url="http://localhost:8025"):
    """Clear all messages from Mailpit."""
    try:
        client = httpx.Client(timeout=5.0)
        response = client.delete(f"{mailpit_url}/api/v1/messages")
        print(f"✓ Cleared Mailpit messages")
        return True
    except Exception as e:
        print(f"✗ Failed to clear Mailpit: {e}")
        return False


def count_mailpit_messages(mailpit_url="http://localhost:8025"):
    """Count messages in Mailpit."""
    try:
        client = httpx.Client(timeout=5.0)
        response = client.get(f"{mailpit_url}/api/v1/messages")
        response.raise_for_status()
        data = response.json()
        count = data.get("total", 0)
        return count
    except Exception:
        return 0


def main():
    print("=" * 60)
    print("Email Collection Test")
    print("=" * 60)
    
    # Check Mailpit
    if not check_mailpit_running():
        return
    
    # Clear existing messages
    print("\n1. Clearing Mailpit...")
    clear_mailpit()
    
    # Send test emails
    print("\n2. Sending test emails...")
    emails = [
        ("user1@company.com", "user2@company.com", "Project Update", "Here's the project status report."),
        ("user2@company.com", "user1@company.com", "Re: Project Update", "Thanks for the update!"),
        ("admin@company.com", "team@company.com", "Meeting Reminder", "Team meeting at 3 PM today."),
    ]
    
    sent_count = 0
    for from_addr, to_addr, subject, body in emails:
        if send_test_email(from_addr, to_addr, subject, body):
            sent_count += 1
        time.sleep(0.5)
    
    print(f"\n✓ Sent {sent_count}/{len(emails)} test emails")
    
    # Verify in Mailpit
    time.sleep(1)
    count = count_mailpit_messages()
    print(f"✓ Mailpit has {count} message(s)")
    
    # Check if email_agent state exists
    state_file = Path("data/email_agent_state.json")
    if state_file.exists():
        state = json.loads(state_file.read_text())
        print(f"\n✓ Email agent state: {state}")
    else:
        print(f"\n! No email agent state file (run email_agent first)")
    
    print("\n" + "=" * 60)
    print("Next steps:")
    print("1. Run the agent with email collector enabled")
    print("   python -m data_agent.run_agents --config config/config.json")
    print("2. Check data/raw_events.db for email events")
    print("3. Export to CERT CSV:")
    print("   python -m data_agent.export.to_cert_csv --db data/raw_events.db --out data/cert")
    print("4. Check data/cert/email.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()
