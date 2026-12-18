# One-time Windows installer: auto-sleep DeepSeek-V4.1 GPU immediately on Win+L (SessionLock) if idle!
# Reads your existing API key from ~/.zcode/v2/provider_config.json (never stores a second copy of the key).
$ErrorActionPreference = 'Stop'
$scriptDir = Join-Path $env:USERPROFILE '.local\bin'
New-Item -ItemType Directory -Force -Path $scriptDir | Out-Null
$scriptPath = Join-Path $scriptDir 'ds41-lock-sleep.ps1'

@'
$ErrorActionPreference = 'SilentlyContinue'
$cfgPath = Join-Path $env:USERPROFILE '.zcode\v2\provider_config.json'
if (-not (Test-Path $cfgPath)) { exit 0 }
$raw = Get-Content $cfgPath -Raw -Encoding UTF8
$m = [regex]::Match($raw, '"apiKey"\s*:\s*"([^"]+)"')
if (-not $m.Success) { exit 0 }
$key = $m.Groups[1].Value
Invoke-RestMethod -Method Post -Uri 'https://your-gateway.example.com/sleep?only_if_idle=1&source=win-lock' `
  -Headers @{ Authorization = "Bearer $key" } -TimeoutSec 8 | Out-Null
'@ | Set-Content -Path $scriptPath -Encoding UTF8

# Register SessionLock trigger (fires instantly on Win+L without needing Admin privileges!)
$taskName = 'DS41-AutoSleep-On-Lock'
$svc = New-Object -ComObject 'Schedule.Service'
$svc.Connect()
$root = $svc.GetFolder('\')
$td = $svc.NewTask(0)
$td.RegistrationInfo.Description = 'Auto-sleep GCP DeepSeek-V4.1 GPU when workstation locks (Win+L) if idle'
$td.Settings.Enabled = $true
$td.Settings.AllowDemandStart = $true
$td.Settings.StartWhenAvailable = $false
$td.Settings.ExecutionTimeLimit = 'PT30S'
# Trigger type 11 = TASK_TRIGGER_SESSION_STATE_CHANGE; StateChange 7 = TASK_SESSION_LOCK (Win+L!)
$trig = $td.Triggers.Create(11)
$trig.StateChange = 7
$trig.Enabled = $true
$act = $td.Actions.Create(0)
$act.Path = 'powershell.exe'
$act.Arguments = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$scriptPath`""
$root.RegisterTaskDefinition($taskName, $td, 6, $null, $null, 3) | Out-Null
Write-Host "OK: Task '$taskName' installed (triggers instantly on Win+L -> POST /sleep?only_if_idle=1&source=win-lock)"
