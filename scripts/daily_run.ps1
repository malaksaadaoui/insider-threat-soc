# CYBERIA daily run: export -> score -> personal cards -> ranking -> risk engine -> Behavior Agent score.
# Every Monday it also runs the health check (sources arriving, score drift, collectors alive).
# Output: reports\unified\<day>\ (reports, _ranking.json), reports\unified\_health.json, log in data\logs\daily_<date>.log
# Run by hand:      powershell -ExecutionPolicy Bypass -File scripts\daily_run.ps1
# Schedule daily:   powershell -ExecutionPolicy Bypass -File scripts\register_daily_task.ps1
param([switch]$NoLlm)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$logDir = Join-Path $root "data\logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir ("daily_" + (Get-Date -Format "yyyy-MM-dd") + ".log")

$pyArgs = "-m behavior_agent.pipeline run"
if ($NoLlm) { $pyArgs += " --no-llm" }
Add-Content -Path $log -Value ("==== " + (Get-Date -Format s) + " pipeline: uv run python $pyArgs")
cmd /c "uv run python $pyArgs >> `"$log`" 2>&1"
$code = $LASTEXITCODE

if ((Get-Date).DayOfWeek -eq "Monday") {
    Add-Content -Path $log -Value ("==== " + (Get-Date -Format s) + " weekly health check")
    cmd /c "uv run python -m behavior_agent.health >> `"$log`" 2>&1"
}
Add-Content -Path $log -Value ("==== " + (Get-Date -Format s) + " done (pipeline exit code $code)")
exit $code
