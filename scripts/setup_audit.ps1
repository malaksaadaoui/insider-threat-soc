# Run ONCE on the monitored Windows machine, in an elevated PowerShell (Run as Administrator).
# Enables the audit subcategories the agents read, grows the Security log and adds the folder audit rules.
#
# Usage:
#   .\scripts\setup_audit.ps1                          # audit Desktop, Documents, Downloads
#   .\scripts\setup_audit.ps1 -Paths "C:\Users\Alice\Documents","E:\"
#
# This script runs setup_audit_fr.ps1, which works on every Windows language (English, French, ...):
# audit subcategories are set by GUID and "Everyone" by its well-known SID, never by localized names.
# The previous version of this file used English names ("Logon", "File System"), which fail on French Windows.

param(
    [string[]]$Paths = @(
        "$env:USERPROFILE\Desktop",
        "$env:USERPROFILE\Documents",
        "$env:USERPROFILE\Downloads"
    )
)

& (Join-Path $PSScriptRoot "setup_audit_fr.ps1") -Paths $Paths
exit $LASTEXITCODE
