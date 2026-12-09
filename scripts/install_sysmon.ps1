# Download and install Sysmon as alternative to 4663 events
# Run as Administrator
# Sysmon works better with antivirus software like Bitdefender

$sysmonUrl = "https://download.sysinternals.com/files/Sysmon.zip"
$downloadPath = "$env:TEMP\Sysmon.zip"
$extractPath = "$env:TEMP\Sysmon"

Write-Host "=== Installing Sysmon for File Monitoring ==="
Write-Host "This is needed when antivirus blocks 4663 events.`n"

# Check if already installed
$existing = Get-Service -Name Sysmon64 -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host "Sysmon is already installed. Updating configuration..."
    $extractPath = "C:\Windows\System32"  # Sysmon installs to System32
} else {
    Write-Host "Downloading Sysmon..."
    Invoke-WebRequest -Uri $sysmonUrl -OutFile $downloadPath -UseBasicParsing

    Write-Host "Extracting..."
    Expand-Archive -Path $downloadPath -DestinationPath $extractPath -Force
}

# Create Sysmon config to monitor ALL removable drives
# This captures file creation on any drive D: through Z:
$config = @"
<Sysmon schemaversion="4.90">
  <EventFiltering>
    <!-- Capture file creation on removable drives -->
    <FileCreate onmatch="include">
      <TargetFilename condition="begin with">D:\</TargetFilename>
      <TargetFilename condition="begin with">E:\</TargetFilename>
      <TargetFilename condition="begin with">F:\</TargetFilename>
      <TargetFilename condition="begin with">G:\</TargetFilename>
      <TargetFilename condition="begin with">H:\</TargetFilename>
      <TargetFilename condition="begin with">I:\</TargetFilename>
      <TargetFilename condition="begin with">J:\</TargetFilename>
      <TargetFilename condition="begin with">K:\</TargetFilename>
      <TargetFilename condition="begin with">L:\</TargetFilename>
      <TargetFilename condition="begin with">M:\</TargetFilename>
      <TargetFilename condition="begin with">N:\</TargetFilename>
      <TargetFilename condition="begin with">O:\</TargetFilename>
      <TargetFilename condition="begin with">P:\</TargetFilename>
      <TargetFilename condition="begin with">Q:\</TargetFilename>
      <TargetFilename condition="begin with">R:\</TargetFilename>
      <TargetFilename condition="begin with">S:\</TargetFilename>
      <TargetFilename condition="begin with">T:\</TargetFilename>
      <TargetFilename condition="begin with">U:\</TargetFilename>
      <TargetFilename condition="begin with">V:\</TargetFilename>
      <TargetFilename condition="begin with">W:\</TargetFilename>
      <TargetFilename condition="begin with">X:\</TargetFilename>
      <TargetFilename condition="begin with">Y:\</TargetFilename>
      <TargetFilename condition="begin with">Z:\</TargetFilename>
    </FileCreate>
  </EventFiltering>
</Sysmon>
"@

$configPath = "$extractPath\sysmon-config.xml"
$config | Out-File -FilePath $configPath -Encoding UTF8

if ($existing) {
    Write-Host "Updating Sysmon configuration..."
    & "$extractPath\Sysmon64.exe" -c $configPath
} else {
    Write-Host "Installing Sysmon..."
    & "$extractPath\Sysmon64.exe" -accepteula -i $configPath
}

Write-Host "`n=== Testing Sysmon ==="
Write-Host "Copy a file to your USB drive, then run this command:"
Write-Host ""
Write-Host '  Get-WinEvent -LogName "Microsoft-Windows-Sysmon/Operational" -MaxEvents 5 | Where-Object {$_.Id -eq 11} | Format-List TimeCreated, Message'
Write-Host ""
Write-Host "You should see Event ID 11 (FileCreate) with your username and file path."
Write-Host ""
Write-Host "If you see events, Sysmon is working! The agent will auto-detect and use it."
