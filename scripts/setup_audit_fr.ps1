# Run ONCE on the monitored Windows machine, in an elevated PowerShell (Run as Administrator).
# Works on any Windows language (French included): subcategories by GUID, "Everyone" by its well-known SID.
# Fonctionne sur Windows en francais : sous-categories par GUID, "Tout le monde" par son SID universel.
# (ASCII only on purpose: Windows PowerShell 5.1 reads a script without BOM in the ANSI code page.)
#
# Usage:
#   .\scripts\setup_audit_fr.ps1                          # audit Desktop, Documents, Downloads
#   .\scripts\setup_audit_fr.ps1 -Paths "C:\Users\Alice\Documents","E:\"
#
# Safe to run again: an audit rule that already exists is not added twice.

param(
    [string[]]$Paths = @(
        "$env:USERPROFILE\Desktop",
        "$env:USERPROFILE\Documents",
        "$env:USERPROFILE\Downloads"
    )
)

$ErrorActionPreference = "Stop"

function Write-Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "  OK  $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "  WARN $msg" -ForegroundColor Yellow }

# Runs a native command without letting its stderr become a terminating PowerShell error (Windows PowerShell 5.1).
function Invoke-Native([string]$exe, [string[]]$arguments) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $exe @arguments 2>&1 | Out-String
        return @{ Code = $LASTEXITCODE; Output = $out.Trim() }
    } finally {
        $ErrorActionPreference = $prev
    }
}

# ---- 1. Require elevation ----
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Error "Run as Administrator / Executer en tant qu'administrateur."
    exit 1
}

# ---- 2. Enable audit subcategories (GUIDs: locale-independent) ----
Write-Step "Enabling audit subcategories / Activation des sous-categories d'audit"

# Each flag is a SEPARATE argument: one string "/success:enable /failure:enable" is rejected by auditpol (error 0x57).
$subcategories = [ordered]@{
    "{0CCE9215-69AE-11D9-BED3-505054503030}" = @("Logon",                @("/success:enable", "/failure:enable"))
    "{0CCE9216-69AE-11D9-BED3-505054503030}" = @("Logoff",               @("/success:enable"))
    "{0CCE921D-69AE-11D9-BED3-505054503030}" = @("File System",          @("/success:enable"))
    "{0CCE9245-69AE-11D9-BED3-505054503030}" = @("Removable Storage",    @("/success:enable", "/failure:enable"))
    "{0CCE9248-69AE-11D9-BED3-505054503030}" = @("Plug and Play Events", @("/success:enable"))
}

$failed = 0
foreach ($guid in $subcategories.Keys) {
    $name, $flags = $subcategories[$guid]
    $r = Invoke-Native "auditpol.exe" (@("/set", "/subcategory:$guid") + $flags)
    if ($r.Code -eq 0) {
        Write-Ok "$name ($($flags -join ' '))"
    } else {
        Write-Warn "$name failed (exit $($r.Code)): $($r.Output)"
        $failed++
    }
}

# ---- 3. Grow the Security log (1 GB) ----
Write-Step "Growing Security event log to 1 GB / Journal de securite a 1 Go"
$r = Invoke-Native "wevtutil.exe" @("sl", "Security", "/ms:1073741824")
if ($r.Code -eq 0) { Write-Ok "Security log max size set to 1 GB" } else { Write-Warn "wevtutil failed: $($r.Output)" }

# ---- 4. Apply SACL (audit rule) to watched folders ----
# Without a SACL the audit policy alone produces no 4663 event for a folder.
# Rule: Everyone (S-1-1-0, = "Tout le monde") / Read Data (file open) / this folder, subfolders and files / Success.
Write-Step "Applying audit SACL to watched paths / Application du SACL d'audit"

$everyone  = New-Object System.Security.Principal.SecurityIdentifier([System.Security.Principal.WellKnownSidType]::WorldSid, $null)
$rights    = [System.Security.AccessControl.FileSystemRights]"ReadData, ListDirectory"
$inherit   = [System.Security.AccessControl.InheritanceFlags]"ContainerInherit, ObjectInherit"
$propagate = [System.Security.AccessControl.PropagationFlags]"None"
$type      = [System.Security.AccessControl.AuditFlags]"Success"

foreach ($folder in $Paths) {
    if (-not (Test-Path -LiteralPath $folder)) {
        Write-Warn "Path not found, skipping / Chemin introuvable: $folder"
        continue
    }
    try {
        $acl = Get-Acl -LiteralPath $folder -Audit
        $existing = @($acl.GetAuditRules($true, $false, [System.Security.Principal.SecurityIdentifier]) | Where-Object {
            $_.IdentityReference -eq $everyone -and
            ($_.FileSystemRights -band $rights) -eq $rights -and
            $_.InheritanceFlags -eq $inherit -and
            ($_.AuditFlags -band $type)
        })
        if ($existing.Count -gt 0) {
            Write-Ok "SACL already present / deja present: $folder"
            continue
        }
        $rule = New-Object System.Security.AccessControl.FileSystemAuditRule($everyone, $rights, $inherit, $propagate, $type)
        $acl.AddAuditRule($rule)
        Set-Acl -LiteralPath $folder -AclObject $acl
        Write-Ok "SACL applied / SACL applique: $folder"
    } catch {
        Write-Warn "Could not apply SACL to ${folder}: $_"
        $failed++
    }
}

# ---- 5. Verify ----
Write-Step "Current audit policy / Strategie d'audit actuelle"
foreach ($guid in $subcategories.Keys) {
    $r = Invoke-Native "auditpol.exe" @("/get", "/subcategory:$guid")
    $line = ($r.Output -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -Last 1)
    Write-Host ("  {0,-22} {1}" -f $subcategories[$guid][0], $line.Trim())
}

Write-Host ""
if ($failed -eq 0) {
    Write-Host "Setup complete / Configuration terminee." -ForegroundColor Green
} else {
    Write-Host "Setup finished with $failed warning(s) / $failed avertissement(s): see WARN lines above." -ForegroundColor Yellow
}
Write-Host "Next steps / Prochaines etapes:"
Write-Host "  1. Set 'track_file_opens': true in config.json"
Write-Host "  2. Restart the agent / Redemarrer l'agent:  python -m data_agent.run_agents --config config/config.json"
Write-Host "  3. Open a file in a watched folder, then check that 4663 events arrive (as Administrator):"
Write-Host "     python -m data_agent.common.winlog --ids 4663 --dump 5"
