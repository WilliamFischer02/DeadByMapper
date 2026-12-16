<#
.SYNOPSIS
  The background recorder (DeadByMapper.exe --recorder): install / update / start / stop / status.

.DESCRIPTION
  The recorder records your trials (picture with other players' names blacked out, the game's own sound,
  your game keys incl. F9 / F10 / F8 / F6 marks) into the normal recordings folder while the DeadByMapper
  app is CLOSED or being rebuilt. When you start the app it hands over within about a second (the trial
  in progress is split in two sessions); when you close the app it takes over again by itself. It never
  digests (the app learns from its sessions later) and never writes settings.json.

  It runs from its OWN copy of the build, so rebuilding or reinstalling the app never blocks or stops it:
      %LOCALAPPDATA%\Programs\DeadByMapperRecorder\DeadByMapperRecorder.exe
  (the same build as the app, under another exe name so Task Manager tells the two apart).

  No autostart, no service, no scheduled task, no registry: it runs until you stop it or sign out.
  Stopping is a request file in the user folder - a clean exit (the open video segment and WAV are
  finalised). This script never kills it.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\recorder.ps1 install     # copy dist\DeadByMapper, then start
  powershell -ExecutionPolicy Bypass -File scripts\recorder.ps1 update      # stop, copy the new build, start again if it ran
  powershell -ExecutionPolicy Bypass -File scripts\recorder.ps1 start
  powershell -ExecutionPolicy Bypass -File scripts\recorder.ps1 stop
  powershell -ExecutionPolicy Bypass -File scripts\recorder.ps1 status
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("install", "update", "start", "stop", "status")]
    [string]$Action,
    [string]$Source = (Join-Path (Split-Path $PSScriptRoot -Parent) "dist\DeadByMapper"),
    [string]$RecorderDir = (Join-Path $env:LOCALAPPDATA "Programs\DeadByMapperRecorder"),
    [switch]$NoStart,
    [int]$StopTimeoutSeconds = 30
)
$ErrorActionPreference = "Stop"
$ExeName = "DeadByMapperRecorder.exe"
$Exe = Join-Path $RecorderDir $ExeName
# The user folder the recorder writes to - the app's (DBM_USER_DIR overrides it, as for the app).
$UserDir = if ($env:DBM_USER_DIR) { $env:DBM_USER_DIR } else { Join-Path $env:LOCALAPPDATA "DeadByMapper" }
$StopFile = Join-Path $UserDir "recorder.stop"
$StatusFile = Join-Path $UserDir "recorder.status.json"

function Get-RecorderProcess {
    # Only copies running FROM the recorder folder (never the app, never a smoke test from dist\).
    $full = [IO.Path]::GetFullPath($Exe)
    Get-Process -Name "DeadByMapperRecorder" -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -and ([IO.Path]::GetFullPath($_.Path) -ieq $full) }
}

function Stop-Recorder {
    $procs = @(Get-RecorderProcess)
    if (-not $procs) {
        Remove-Item $StopFile -ErrorAction SilentlyContinue  # nobody to read it: it must not stop the next start
        Write-Host "    the recorder is not running"
        return $false
    }
    Write-Host "==> asking the recorder to stop (pid $($procs.Id -join ', '))" -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $UserDir | Out-Null
    Set-Content -Path $StopFile -Value "stop" -Encoding ascii
    $deadline = (Get-Date).AddSeconds($StopTimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (-not @(Get-RecorderProcess)) {
            Write-Host "    stopped cleanly"
            return $true
        }
        Start-Sleep -Milliseconds 250
    }
    # Never a kill: the open video segment and WAV would be cut. Say so and leave the request in place.
    throw "the recorder did not stop within $StopTimeoutSeconds s (the request $StopFile stays; run 'stop' again later)"
}

function Install-Recorder {
    if (-not (Test-Path (Join-Path $Source "DeadByMapper.exe"))) { throw "No build at $Source - run packaging\build.ps1 first" }
    if (@(Get-RecorderProcess)) { throw "the recorder is running - use 'update' (it stops and restarts it)" }
    Write-Host "==> copying $Source -> $RecorderDir" -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $RecorderDir | Out-Null
    # /XF: the renamed exe is ours, robocopy must not delete it as "extra" before the new one is in place
    robocopy $Source $RecorderDir /MIR /XF $ExeName /R:2 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed ($LASTEXITCODE)" }
    Move-Item -Force (Join-Path $RecorderDir "DeadByMapper.exe") $Exe
    $global:LASTEXITCODE = 0
    Write-Host "    installed: $Exe"
}

function Start-Recorder {
    if (-not (Test-Path $Exe)) { throw "not installed: run 'install' first" }
    $running = @(Get-RecorderProcess)
    if ($running) { Write-Host "    already running (pid $($running.Id -join ', '))"; return }
    Remove-Item $StopFile -ErrorAction SilentlyContinue
    Write-Host "==> starting the recorder (user folder $UserDir)" -ForegroundColor Cyan
    if ($env:DBM_USER_DIR) {
        # A throw-away folder (tests, the build check): the child must inherit it, so it is a child of this
        # shell - and may end with it.
        $p = Start-Process -FilePath $Exe -ArgumentList "--recorder" -WorkingDirectory $RecorderDir -PassThru
        $procId = $p.Id
        Write-Warning "DBM_USER_DIR is set: started as a child of this shell (it may end when the shell does)"
    } else {
        # Started through WMI: not a child of this shell (nor of its job), so closing the terminal - or the
        # tool that ran this script - does not end it. It gets the user's normal environment.
        $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
            CommandLine      = "`"$Exe`" --recorder"
            CurrentDirectory = $RecorderDir
        }
        if ($r.ReturnValue -ne 0) { throw "could not start the recorder (Win32_Process.Create returned $($r.ReturnValue))" }
        $procId = $r.ProcessId
    }
    $startedAt = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Milliseconds 500
        if (-not (Get-Process -Id $procId -ErrorAction SilentlyContinue)) {
            throw "the recorder exited at once - see $UserDir\logs\recorder.log"
        }
        if (Test-Path $StatusFile) {
            $doc = Get-Content $StatusFile -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
            if ($doc -and $doc.state -ne "stopped" -and [double]$doc.updated_unix -ge ($startedAt - 1)) {
                Write-Host "    running (pid $procId): $($doc.state_text)"
                return
            }
        }
    }
    Write-Warning "the recorder runs (pid $procId) but wrote no status yet - see $UserDir\logs\recorder.log"
}

function Show-Status {
    $procs = @(Get-RecorderProcess)
    $state = if ($procs) { "RUNNING (pid $($procs.Id -join ', '))" } else { "not running" }
    Write-Host "DeadByMapper background recorder: $state"
    Write-Host "  installed:  $(if (Test-Path $Exe) { $Exe } else { 'no' })"
    if (Test-Path $StatusFile) {
        $doc = Get-Content $StatusFile -Raw | ConvertFrom-Json
        $age = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - [double]$doc.updated_unix
        Write-Host ("  state:      {0} (written {1:N0} s ago)" -f $doc.state_text, $age)
        if ($doc.holds_lock -and $doc.session) {
            Write-Host ("  session:    {0}, {1:N1} min recorded{2}" -f $doc.session, [double]$doc.recorded_min, $(if ($doc.in_trial) { ", a trial is running" } else { "" }))
        }
        Write-Host ("  sessions:   {0} started, {1} hand-over(s) to the app" -f $doc.sessions_started, $doc.handovers)
        if ($null -ne $doc.free_gb) { Write-Host ("  free disk:  {0} GB (recording pauses under 5 GB)" -f $doc.free_gb) }
    } else {
        Write-Host "  no status file yet ($StatusFile)"
    }
    Write-Host "  log:        $UserDir\logs\recorder.log"
}

switch ($Action) {
    "install" {
        Install-Recorder
        if (-not $NoStart) { Start-Recorder }
    }
    "update" {
        $wasRunning = Stop-Recorder
        Install-Recorder
        if ($wasRunning -and -not $NoStart) { Start-Recorder }
    }
    "start" { Start-Recorder }
    "stop" { [void](Stop-Recorder) }
    "status" { Show-Status }
}
$global:LASTEXITCODE = 0
