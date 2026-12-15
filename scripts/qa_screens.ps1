<#
.SYNOPSIS
  Visual QA: render the UI at 100% / 150% / 200% scale into qa\screens\<scale>\.
  Review these PNGs after any UI change (docs/UI_DESIGN.md#crispness-checklist).

.DESCRIPTION
  Two sets per scale:
    qa\screens\<scale>\demo\   - the live demo after -Delay seconds (pane.png, dashboard.png)
    qa\screens\<scale>\        - scripted trial states, one PNG each (deadbymapper.ui.qa_scenes):
                                 loading, nofix (heartbeat tier, no dot), locked (a generator worked
                                 on + an exit gate seen), gates (remembered gate emphasised), post,
                                 learn_empty / learn, live (icon rail + badges), routes_waiting /
                                 routes_suggested / routes_placed (fake placement backend), learning,
                                 calibrate / calibrate_learned / calibrate_typed, maps, underlay
                                 (generated reference image), window (pane as a resizable window),
                                 crumbs (breadcrumb view + finds). Always offscreen.
  -Frames: game screenshots to composite the see-through pane over (composite_<scene>_<n>.png).
  Composites are the player's own screen: qa\ is git-ignored, never commit them.

.PARAMETER Platform
  "offscreen" (default): headless, never opens a window (safe while the game is running);
  its FreeType font database falls back from Segoe UI Variable, so text looks condensed - judge
  layout, not glyph shapes. "windows": the real platform plugin (DirectWrite text, exactly what the
  user sees); the windows briefly appear on screen - only when nobody is playing.

.PARAMETER PaneSize
  Overlay size step for the scripted scenes (settings.ui.pane_size: 270, 360 = default, 450, 540, 630).

.PARAMETER Delay
  Seconds of demo to run before the demo grab (the simulated survivor needs ~20 s to lock).
#>
param(
    [ValidateSet("windows", "offscreen")][string]$Platform = "offscreen",
    [int]$Delay = 20,
    [string[]]$Scales = @("1", "1.5", "2"),
    [string[]]$Frames = @(),
    [int]$PaneSize = 0
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:QT_QPA_PLATFORM = $Platform
foreach ($scale in $Scales) {
    $env:QT_SCALE_FACTOR = $scale
    uv run python -m deadbymapper --demo --screenshot "qa/screens/$scale/demo" --screenshot-delay $Delay
    $sceneArgs = @("-m", "deadbymapper.ui.qa_scenes", "--out", "qa/screens/$scale")
    if ($Frames.Count -gt 0) { $sceneArgs += @("--frames") + $Frames }
    if ($PaneSize -gt 0) { $sceneArgs += @("--pane-size", "$PaneSize") }
    uv run python @sceneArgs
    if ($LASTEXITCODE -ne 0) { Write-Host "QML warnings at scale $scale (see above)" -ForegroundColor Red }
}
Remove-Item Env:\QT_SCALE_FACTOR
Remove-Item Env:\QT_QPA_PLATFORM
Write-Host "Screens in qa\screens\ (platform: $Platform)" -ForegroundColor Green
