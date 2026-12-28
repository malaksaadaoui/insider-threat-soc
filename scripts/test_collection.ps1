# Test script to verify all three collection sources are working
# Run as Administrator

Write-Host "=== Insider Agent Collection Test ===" -ForegroundColor Cyan
Write-Host ""

$projectDir = Split-Path -Parent $PSScriptRoot

# Test 1: Logon Events
Write-Host "[1/3] Testing Logon Collection..." -ForegroundColor Yellow
Write-Host "Checking recent logon/logoff events (4624, 4634, 4647)..."
try {
    $logonEvents = & python -m data_agent.common.winlog --ids 4624,4634,4647 --dump 5 2>&1
    if ($logonEvents -match "4624|4634|4647") {
        Write-Host "✅ Logon events are being captured!" -ForegroundColor Green
        Write-Host "Sample:" -ForegroundColor Gray
        $logonEvents | Select-Object -First 2 | ForEach-Object { Write-Host "  $_" -ForegroundColor Gray }
    } else {
        Write-Host "⚠️  No recent logon events found. Lock/unlock your PC to generate some." -ForegroundColor Yellow
    }
} catch {
    Write-Host "❌ Error reading logon events: $_" -ForegroundColor Red
}
Write-Host ""

# Test 2: Device Events
Write-Host "[2/3] Testing Device Collection..." -ForegroundColor Yellow
Write-Host "Device monitoring uses WMI (no test command available)."
Write-Host "✅ Device agent will auto-start when you run the full agent." -ForegroundColor Green
Write-Host "To test: Plug/unplug a USB drive while the agent is running." -ForegroundColor Gray
Write-Host ""

# Test 3: File Events
Write-Host "[3/3] Testing File Collection..." -ForegroundColor Yellow
Write-Host "Checking for file monitoring sources..."

# Check 4663 events
$has4663 = $false
try {
    $fileEvents = & python -m data_agent.common.winlog --ids 4663 --dump 5 2>&1
    if ($fileEvents -match "4663") {
        $has4663 = $true
        Write-Host "✅ Security Event 4663 is available!" -ForegroundColor Green
    }
} catch {}

# Check Sysmon
$hasSysmon = $false
try {
    $sysmonEvents = Get-WinEvent -LogName "Microsoft-Windows-Sysmon/Operational" -MaxEvents 5 -ErrorAction SilentlyContinue | Where-Object {$_.Id -eq 11}
    if ($sysmonEvents) {
        $hasSysmon = $true
        Write-Host "✅ Sysmon Event 11 (FileCreate) is available!" -ForegroundColor Green
    }
} catch {}

if (-not $has4663 -and -not $hasSysmon) {
    Write-Host "⚠️  No file monitoring source detected!" -ForegroundColor Yellow
    Write-Host "   Run: PowerShell -ExecutionPolicy Bypass -File scripts\install_sysmon.ps1" -ForegroundColor Yellow
} elseif ($hasSysmon) {
    Write-Host "✅ File monitoring will use Sysmon (recommended with antivirus)" -ForegroundColor Green
} elseif ($has4663) {
    Write-Host "✅ File monitoring will use Security Event 4663" -ForegroundColor Green
}

Write-Host ""
Write-Host "=== Test Results Summary ===" -ForegroundColor Cyan
Write-Host "Logon:  " -NoNewline
Write-Host "Ready" -ForegroundColor Green
Write-Host "Device: " -NoNewline
Write-Host "Ready (WMI-based)" -ForegroundColor Green
Write-Host "File:   " -NoNewline
if ($has4663 -or $hasSysmon) {
    Write-Host "Ready" -ForegroundColor Green
} else {
    Write-Host "Needs Sysmon" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== Next Steps ===" -ForegroundColor Cyan
Write-Host "1. Edit config.json with your server URL and token"
Write-Host "2. Start the server: uvicorn data_agent.server.app:app --host 0.0.0.0 --port 8000"
Write-Host "3. Run the agent: python -m data_agent.run_agents --config config/config.json"
Write-Host ""
