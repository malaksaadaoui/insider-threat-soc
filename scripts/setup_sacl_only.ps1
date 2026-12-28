# SACL setup only - just add audit rules to folders
# Run as Administrator
# Use this if audit policy is already enabled but SACL is missing

param(
    [string[]]$Paths = @(
        "$env:USERPROFILE\Desktop",
        "$env:USERPROFILE\Documents",
        "$env:USERPROFILE\Downloads"
    )
)

Write-Host "=== Adding SACL (Audit Rules) to Folders ===" -ForegroundColor Cyan
Write-Host ""

# Check admin
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Error "Must run as Administrator"
    exit 1
}

foreach ($folder in $Paths) {
    if (-not (Test-Path $folder)) {
        Write-Host "SKIP: $folder (not found)" -ForegroundColor Yellow
        continue
    }

    Write-Host "Processing: $folder" -ForegroundColor Cyan
    
    try {
        # Get current ACL
        $acl = Get-Acl -Path $folder -Audit
        
        # Check existing audit rules
        $existing = $acl.Audit | Where-Object { $_.IdentityReference -eq "Everyone" }
        if ($existing) {
            Write-Host "  Removing existing audit rules..." -ForegroundColor Gray
            foreach ($rule in $existing) {
                $acl.RemoveAuditRule($rule) | Out-Null
            }
        }
        
        # Create new audit rule
        $identity  = New-Object System.Security.Principal.NTAccount("Everyone")
        $rights    = [System.Security.AccessControl.FileSystemRights]"ReadData,WriteData,AppendData,Delete"
        $inherit   = [System.Security.AccessControl.InheritanceFlags]"ContainerInherit,ObjectInherit"
        $propagate = [System.Security.AccessControl.PropagationFlags]"None"
        $auditType = [System.Security.AccessControl.AuditFlags]"Success"

        $auditRule = New-Object System.Security.AccessControl.FileSystemAuditRule(
            $identity, $rights, $inherit, $propagate, $auditType
        )
        
        # Add and apply
        $acl.AddAuditRule($auditRule)
        Set-Acl -Path $folder -AclObject $acl
        
        Write-Host "  OK - SACL applied" -ForegroundColor Green
        Write-Host "  Auditing: Read, Write, Append, Delete (Success)" -ForegroundColor Gray
        
    } catch {
        Write-Host "  ERROR: $_" -ForegroundColor Red
    }
    
    Write-Host ""
}

Write-Host "=== Testing ===" -ForegroundColor Cyan
Write-Host "1. Open a file on Desktop:"
Write-Host "   notepad `$env:USERPROFILE\Desktop\test.txt"
Write-Host ""
Write-Host "2. Check for new 4663 events:"
Write-Host "   python -m data_agent.common.winlog --ids 4663 --dump 5"
Write-Host ""
Write-Host "3. If you see NEW events (current timestamp), restart the agent:"
Write-Host "   python -m data_agent.run_agents --config config/config.json"
Write-Host ""
Write-Host "Done!" -ForegroundColor Green
