# SACL setup using SID (works on all locales)
# Run as Administrator

param(
    [string[]]$Paths = @(
        "$env:USERPROFILE\Desktop",
        "$env:USERPROFILE\Documents",
        "$env:USERPROFILE\Downloads"
    )
)

Write-Host "=== Adding SACL using Well-Known SID ===" -ForegroundColor Cyan
Write-Host ""

# Check admin
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Error "Must run as Administrator"
    exit 1
}

# Get Everyone identity using SID (works on all locales)
$everyoneSid = New-Object System.Security.Principal.SecurityIdentifier([System.Security.Principal.WellKnownSidType]::WorldSid, $null)
$everyoneAccount = $everyoneSid.Translate([System.Security.Principal.NTAccount])

Write-Host "Using identity: $everyoneAccount (SID: $everyoneSid)" -ForegroundColor Gray
Write-Host ""

foreach ($folder in $Paths) {
    if (-not (Test-Path $folder)) {
        Write-Host "SKIP: $folder (not found)" -ForegroundColor Yellow
        continue
    }

    Write-Host "Processing: $folder" -ForegroundColor Cyan
    
    try {
        # Get current ACL with audit info
        $acl = Get-Acl -Path $folder -Audit
        
        # Remove existing Everyone audit rules (clean slate)
        $toRemove = @()
        foreach ($rule in $acl.Audit) {
            if ($rule.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value -eq $everyoneSid.Value) {
                $toRemove += $rule
            }
        }
        foreach ($rule in $toRemove) {
            $acl.RemoveAuditRule($rule) | Out-Null
            Write-Host "  Removed existing rule" -ForegroundColor Gray
        }
        
        # Create new audit rule using SID
        $rights    = [System.Security.AccessControl.FileSystemRights]"ReadData,WriteData,AppendData,Delete"
        $inherit   = [System.Security.AccessControl.InheritanceFlags]"ContainerInherit,ObjectInherit"
        $propagate = [System.Security.AccessControl.PropagationFlags]"None"
        $auditType = [System.Security.AccessControl.AuditFlags]"Success"

        $auditRule = New-Object System.Security.AccessControl.FileSystemAuditRule(
            $everyoneAccount, $rights, $inherit, $propagate, $auditType
        )
        
        # Add and apply
        $acl.AddAuditRule($auditRule)
        Set-Acl -Path $folder -AclObject $acl
        
        Write-Host "  SUCCESS - SACL applied!" -ForegroundColor Green
        Write-Host "  Auditing: Read, Write, Append, Delete (Success only)" -ForegroundColor Gray
        
    } catch {
        Write-Host "  ERROR: $_" -ForegroundColor Red
        Write-Host "  Stack: $($_.Exception.StackTrace)" -ForegroundColor Red
    }
    
    Write-Host ""
}

Write-Host "=== Testing ===" -ForegroundColor Cyan
Write-Host "Run these commands to test:" -ForegroundColor Yellow
Write-Host ""
Write-Host "  # 1. Open and edit a file"
Write-Host "  notepad C:\Users\User\Desktop\test.txt"
Write-Host ""
Write-Host "  # 2. Check for NEW 4663 events (should see current timestamp)"
Write-Host "  python -m data_agent.common.winlog --ids 4663 --dump 5"
Write-Host ""
Write-Host "  # 3. If you see new events, restart the agent"
Write-Host "  python -m data_agent.run_agents --config config/config.json"
Write-Host ""
