# Registers (or replaces) a Windows scheduled task that runs scripts\daily_run.ps1 every day under the current user.
#   powershell -ExecutionPolicy Bypass -File scripts\register_daily_task.ps1            # every day at 07:00
#   powershell -ExecutionPolicy Bypass -File scripts\register_daily_task.ps1 -Time 06:30
#   powershell -ExecutionPolicy Bypass -File scripts\register_daily_task.ps1 -Remove    # delete the task
# The run scores the previous (closed) day, so any time in the morning works. The PC must be on at that time.
param([string]$Time = "07:00", [switch]$Remove)

$name = "CYBERIA Daily Behavior Agent"
if ($Remove) {
    schtasks /Delete /TN $name /F
    exit $LASTEXITCODE
}
$script = Join-Path $PSScriptRoot "daily_run.ps1"
if ($script -match " ") { Write-Error "The project path contains a space; move the project or register the task by hand."; exit 1 }
schtasks /Create /F /SC DAILY /ST $Time /TN $name /TR "powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script"
if ($LASTEXITCODE -eq 0) { Write-Host "Task '$name' registered: every day at $Time. Remove with -Remove." }
exit $LASTEXITCODE
