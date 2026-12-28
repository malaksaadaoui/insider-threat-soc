# Simplified audit setup - works on any locale
# Run as Administrator

param(
    [string[]]$Paths = @(
        "$env:USERPROFILE\Desktop",
        "$env:USERPROFILE\Documents",
        "$env:USERPROFILE\Downloads"
    )
)

$ErrorActionPreference = "Continue"

function Write-Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Write-Ok($msg)   { Write-Host "  OK  $msg" -ForegroundColor Green }
function Write-Warn($msg) { Write-Host "  WARN $msg" -ForegroundColor Yellow }

# Check admin
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Error "Must run as Administrator"
    exit 1
}

Write-Step "Step 1: Enable audit policy using category GUIDs"

# Enable entire categories instead of individual subcategories
$categories = @(
    "{69979849-797A-11D9-BED3-505054503030}",  # Logon/Logoff
    "{6997984D-797A-11D9-BED3-505054503030}",  # Object Access (includes File System)
    "{69979850-797A-11D9-BED3-505054503030}"   # System (includes PnP)
)

foreach ($cat in $categories) {
    try {
        $result = auditpol /set /category:$cat /success:enable /failure:enable 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Ok "Category $cat enabled"
        } else {
            Write-Warn "Category ${cat}: $result"
        }
    } catch {
        Write-Warn "Category ${cat} failed: $_"
    }
}

Write-Step "Step 2: Grow Security log to 1 GB"
try {
    wevtutil sl Security /ms:1073741824
    Write-Ok "Security log size set to 1 GB"
} catch {
    Write-Warn "Could not resize Security log: $_"
}

Write-Step "Step 3: Apply SACL (audit rules) to folders"

foreach ($folder in $Paths) {
    if (-not (Test-Path $folder)) {
        Write-Warn "Path not found: $folder"
        continue
    }

    Write-Host "Processing: $folder" -ForegroundColor Yellow
    
    try {
        # Get current audit settings
        $acl = Get-Acl -Path $folder -Audit
        
        # Remove any existing audit rules for Everyone (clean slate)
        $existingRules = $acl.Audit | Where-Object { $_.IdentityReference -eq "Everyone" }
        foreach ($rule in $existingRules) {
            $acl.RemoveAuditRule($rule) | Out-Null
        }
        
        # Create audit rule: Everyone/Tout le monde, ReadData + WriteData + Delete, Success
        # Try French first, fall back to English
        $identity = $null
        try {
            $identity = New-Object System.Security.Principal.NTAccount("Tout le monde")
        } catch {
            try {
                $identity = New-Object System.Security.Principal.NTAccount("Everyone")
            } catch {
                # Use well-known SID for Everyone (works on all locales)
                $everyoneSid = New-Object System.Security.Principal.SecurityIdentifier([System.Security.Principal.WellKnownSidType]::WorldSid, $null)
                $identity = $everyoneSid.Translate([System.Security.Principal.NTAccount])
            }
        }
        $rights    = [System.Security.AccessControl.FileSystemRights]"ReadData,WriteData,AppendData,Delete"
        $inherit   = [System.Security.AccessControl.InheritanceFlags]"ContainerInherit,ObjectInherit"
        $propagate = [System.Security.AccessControl.PropagationFlags]"None"
        $auditType = [System.Security.AccessControl.AuditFlags]"Success"

        $auditRule = New-Object System.Security.AccessControl.FileSystemAuditRule(
            $identity, $rights, $inherit, $propagate, $auditType
        )
        
        # Add the rule
        $acl.AddAuditRule($auditRule)
        
        # Apply it
        Set-Acl -Path $folder -AclObject $acl
        
        Write-Ok "SACL applied: $folder"
        Write-Host "  Auditing: ReadData, WriteData, AppendData, Delete for Everyone" -ForegroundColor Gray
        
    } catch {
        Write-Warn "Failed to apply SACL to ${folder}: $_"
    }
}

Write-Step "Step 4: Verify setup"

Write-Host "`nCurrent audit policy:" -ForegroundColor Yellow
auditpol /get /category:* | Select-Object -First 50

Write-Host "`n=== VERIFICATION ===" -ForegroundColor Cyan
Write-Host "1. Check if 4663 events are now being generated:"
Write-Host "   - Open a file on Desktop"
Write-Host "   - Run: python -m data_agent.common.winlog --ids 4663 --dump 5"
Write-Host "   - You should see NEW events with current timestamp"
Write-Host ""
Write-Host "2. Restart the agent:"
Write-Host "   python -m data_agent.run_agents --config config/config.json"
Write-Host ""
Write-Host "3. Open a file and check agent logs for:"
Write-Host "   'File open: <path> (by <process>)'"
Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
