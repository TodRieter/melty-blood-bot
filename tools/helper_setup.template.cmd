@echo off
title Melty Bot Helper Setup
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t = Get-Content -LiteralPath '%~f0' -Raw; $m = '::PS' + '::'; Invoke-Expression ($t.Substring($t.IndexOf($m) + $m.Length))"
pause
exit /b
::PS::
$trainer = '{address}'; $key = '{key}'; $repo = '{repo}'; $winsave = '{winsave}'
$folder = Join-Path $env:USERPROFILE 'Documents\Melty Blood Bot'
function Refresh { $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User') }
function Has($command, $arguments) {
    Refresh
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) { return $false }
    & $command @arguments *> $null
    return ($LASTEXITCODE -eq 0)
}
function Need($command, $arguments, $package, $what) {
    if (Has $command $arguments) { return $true }
    Write-Host "Installing $what ..."
    winget install --id $package -e --source winget
    if (Has $command $arguments) { return $true }
    Write-Host "$what did not install. Install it yourself, then run this file again." -ForegroundColor Red
    return $false
}
function Main {
    Write-Host "Melty Bot helper setup: this PC will play fights for the training on $trainer." -ForegroundColor Cyan
    if (-not (Need 'git' @('--version') 'Git.Git' 'Git')) { return }
    if (-not (Need 'gh' @('--version') 'GitHub.cli' 'GitHub CLI')) { return }
    if (-not (Need 'py' @('-3.13', '--version') 'Python.Python.3.13' 'Python 3.13')) { return }
    gh auth status *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Sign in to GitHub in the browser (the code is in your private repository):' -ForegroundColor Cyan
        gh auth login --hostname github.com --git-protocol https --web
        if ($LASTEXITCODE -ne 0) { Write-Host 'Not signed in. Run this file again.' -ForegroundColor Red; return }
    }
    gh auth setup-git *> $null
    if (Test-Path (Join-Path $folder '.git')) { git -C $folder pull --ff-only } else { gh repo clone $repo $folder }
    if (-not (Test-Path (Join-Path $folder 'tools\helper.py'))) { Write-Host 'The code could not be fetched.' -ForegroundColor Red; return }
    Write-Host 'Installing the Python parts (numpy, pillow, torch: a few minutes) ...' -ForegroundColor Cyan
    py -3.13 -m pip install --upgrade numpy pillow torch
    $zip = Join-Path $env:TEMP 'melty-bot-winsave.zip'
    [IO.File]::WriteAllBytes($zip, [Convert]::FromBase64String($winsave))
    py -3.13 (Join-Path $folder 'tools\setup_helper.py') --trainer $trainer --key $key --winsave $zip
    if ($LASTEXITCODE -ne 0) { Write-Host 'The setup stopped: see above.' -ForegroundColor Red; return }
    Write-Host ''
    Write-Host 'Done. Before helping, put Steam on this PC in Offline Mode (Steam menu > Go Offline...): online, it could' -ForegroundColor Green
    Write-Host 'disconnect the training PC, which uses the same account. Then double-click "Melty Bot Helper" on the desktop.' -ForegroundColor Green
}
Main
