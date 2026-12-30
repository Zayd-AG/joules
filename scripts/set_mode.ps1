<#
.SYNOPSIS
  Joules M4 power modes (SPEC 3.5). Run from an ADMIN PowerShell on Windows.

.EXAMPLE
  .\scripts\set_mode.ps1 -Sweep            # every mode, runs all measurements in each (scripts/run_mode_all.sh), resets at the end
  .\scripts\set_mode.ps1 -Sweep -Modes c1000,c600
  .\scripts\set_mode.ps1 -Mode c1500       # just apply one mode
  .\scripts\set_mode.ps1 -Reset            # back to defaults (300 W, no clock lock)

.NOTES
  Modes lock the SM (graphics) clock with `nvidia-smi -lgc` and set the board power
  limit with `-pl`. Memory clocks are left at default. The GPU is always reset to
  defaults when -Sweep ends, including on Ctrl+C or an error.
#>
param(
  [string]$Mode,
  [switch]$Reset,
  [switch]$Sweep,
  [string[]]$Modes = @('max', 'pl250', 'c2000', 'c1500', 'c1000', 'c600'),
  [string]$Distro = 'Ubuntu'
)
$ErrorActionPreference = 'Stop'

# name -> power limit (W), SM clock lock (MHz, 0 = none)
$Table = [ordered]@{
  'max'   = @{ PL = 300; Clock = 0 }
  'pl250' = @{ PL = 250; Clock = 0 }
  'c2000' = @{ PL = 250; Clock = 2000 }
  'c1500' = @{ PL = 250; Clock = 1500 }
  'c1000' = @{ PL = 250; Clock = 1000 }
  'c600'  = @{ PL = 250; Clock = 600 }
}
$DefaultPL = 300

function Assert-Admin {
  $id = [Security.Principal.WindowsIdentity]::GetCurrent()
  if (-not (New-Object Security.Principal.WindowsPrincipal $id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this from an Administrator PowerShell (right-click PowerShell > Run as administrator).'
  }
}

function Invoke-Smi([string[]]$SmiArgs) {
  $out = & nvidia-smi @SmiArgs 2>&1 | Out-String
  if ($LASTEXITCODE -ne 0) { throw "nvidia-smi $($SmiArgs -join ' ') failed:`n$out" }
  $out.Trim()
}

function Show-State([string]$Label) {
  $q = Invoke-Smi @('--query-gpu=power.limit,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu', '--format=csv,noheader')
  Write-Host "[$Label] power limit, SM clock, mem clock, temp, util: $q"
}

function Reset-Gpu {
  Write-Host 'Resetting GPU to defaults...'
  try { Invoke-Smi @('-rgc') | Out-Null } catch { Write-Warning $_ }
  try { Invoke-Smi @('-pl', "$DefaultPL") | Out-Null } catch { Write-Warning $_ }
  Show-State 'reset'
}

function Set-Mode([string]$Name) {
  if (-not $Table.Contains($Name)) { throw "Unknown mode '$Name'. Known: $($Table.Keys -join ', ')" }
  $m = $Table[$Name]
  Invoke-Smi @('-pl', "$($m.PL)") | Out-Null
  if ($m.Clock -gt 0) {
    # min,max = the same value: lock the SM clock (the GPU may still go lower under the power limit)
    Invoke-Smi @('-lgc', "$($m.Clock),$($m.Clock)") | Out-Null
  } else {
    Invoke-Smi @('-rgc') | Out-Null
  }
  $pl = [double](Invoke-Smi @('--query-gpu=power.limit', '--format=csv,noheader,nounits'))
  if ([math]::Abs($pl - $m.PL) -gt 1) { throw "Power limit readback $pl W, expected $($m.PL) W" }
  Show-State $Name
  Write-Host "  (the SM clock only reaches the lock value under load; joules_tune records the clock it actually sees)"
}

Assert-Admin
$Joules = Split-Path -Parent $PSScriptRoot

if ($Reset) { Reset-Gpu; return }
if ($Mode) { Set-Mode $Mode; return }
if (-not $Sweep) { Get-Help $PSCommandPath -Detailed; return }

# ---- full sweep
$wslPath = (& wsl -d $Distro wslpath -a ($Joules -replace '\\', '/')).Trim()
Write-Host "Joules dir: $Joules  (WSL: $wslPath)"
Write-Host "Modes: $($Modes -join ', ')  -- about 20 minutes per mode, 50 for max. Keep games, launchers and video closed."
$start = Get-Date
try {
  foreach ($name in $Modes) {
    Write-Host "`n===== mode $name  ($(Get-Date -Format HH:mm:ss)) ====="
    Set-Mode $name
    Start-Sleep -Seconds 5   # let clocks and power settle
    & wsl -d $Distro --cd $wslPath -- bash scripts/run_mode_all.sh $name
    if ($LASTEXITCODE -ne 0) { throw "sweep failed in mode $name (see results/m4_tune_$name.log)" }
  }
  Write-Host "`nAll modes done in $([int]((Get-Date) - $start).TotalMinutes) min. Results: results/m4_tune_*.log and results/tune_all_*_<mode>.csv"
} finally {
  Reset-Gpu
}
