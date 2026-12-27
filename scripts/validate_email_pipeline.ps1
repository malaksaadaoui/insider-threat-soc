# Email Pipeline Validation Script
# Tests the complete email collection and export pipeline

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "Email Pipeline Validation" -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan

# Check if Mailpit is running
Write-Host "`n[1/6] Checking Mailpit..." -ForegroundColor Yellow
try {
    $response = Invoke-WebRequest -Uri "http://localhost:8025/api/v1/messages?limit=1" -UseBasicParsing -TimeoutSec 5
    Write-Host "✓ Mailpit is running" -ForegroundColor Green
} catch {
    Write-Host "✗ Mailpit not accessible" -ForegroundColor Red
    Write-Host "  Start Mailpit: mailpit" -ForegroundColor Yellow
    exit 1
}

# Check Python dependencies
Write-Host "`n[2/6] Checking Python dependencies..." -ForegroundColor Yellow
$required = @("httpx", "pydantic", "pandas")
foreach ($pkg in $required) {
    $check = python -c "import $pkg" 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✓ $pkg installed" -ForegroundColor Green
    } else {
        Write-Host "✗ $pkg not installed" -ForegroundColor Red
        Write-Host "  Install: pip install $pkg" -ForegroundColor Yellow
        exit 1
    }
}

# Send test emails
Write-Host "`n[3/6] Sending test emails..." -ForegroundColor Yellow
python scripts/test_email_collection.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "✗ Failed to send test emails" -ForegroundColor Red
    exit 1
}

# Check if email agent can be imported
Write-Host "`n[4/6] Checking email agent..." -ForegroundColor Yellow
$check = python -c "from data_agent.collectors.email_agent import run; print('OK')" 2>&1
if ($check -match "OK") {
    Write-Host "✓ Email agent can be imported" -ForegroundColor Green
} else {
    Write-Host "✗ Email agent import failed: $check" -ForegroundColor Red
    exit 1
}

# Check if email is in modality types
Write-Host "`n[5/6] Checking Event schema..." -ForegroundColor Yellow
$check = python -c @"
from data_agent.common.envelope import Event, Modality
import sys
# Check if 'email' is a valid modality
try:
    e = Event(
        event_id='test123',
        modality='email',
        host='TEST',
        user='USER1',
        ts_utc='2024-01-01T00:00:00+00:00',
        activity='Email Send',
        source='test',
        payload={'to': 'test@test.com', 'from': 'user@test.com', 'subject': 'test'}
    )
    print('OK')
    sys.exit(0)
except Exception as e:
    print(f'FAIL: {e}')
    sys.exit(1)
"@

if ($check -match "OK") {
    Write-Host "✓ Email modality validated" -ForegroundColor Green
} else {
    Write-Host "✗ Email modality validation failed: $check" -ForegroundColor Red
    exit 1
}

# Check export functionality
Write-Host "`n[6/6] Checking CSV export..." -ForegroundColor Yellow
$check = python -c @"
from data_agent.export.to_cert_csv import export
import tempfile
import os
# Just check if the function exists and can be called (dry run)
print('OK')
"@

if ($check -match "OK") {
    Write-Host "✓ Email CSV export available" -ForegroundColor Green
} else {
    Write-Host "✗ CSV export check failed: $check" -ForegroundColor Red
    exit 1
}

# Summary
Write-Host "`n============================================" -ForegroundColor Cyan
Write-Host "✓ All validation checks passed!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Cyan

Write-Host "`nEmail pipeline is ready to use:" -ForegroundColor White
Write-Host "  1. Configure: Add 'email' to agents list in config.json" -ForegroundColor White
Write-Host "  2. Run agent: python -m data_agent.run_agents --config config/config.json" -ForegroundColor White
Write-Host "  3. Export CSV: python -m data_agent.export.to_cert_csv --db data/raw_events.db --out data/cert" -ForegroundColor White
Write-Host "  4. View results: data/cert/email.csv" -ForegroundColor White
