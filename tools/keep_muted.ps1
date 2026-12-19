# Keep all training copies muted, also when Windows opens their sound again after a headset was switched.
# Writes down every change. Ends when <Log>.stop exists. The second file can list more copies (first word of each line).
#   powershell -ExecutionPolicy Bypass -File tools\keep_muted.ps1 runs\muted.log [runs\defence\copies.txt]
param([string]$Log, [string]$Also)
$last = ''
while (-not (Test-Path "$Log.stop")) {
    $game = if ($env:MB_GAME) { $env:MB_GAME } else { 'E:\MeltyBlood-Bot' }
    $files = @(Join-Path $game 'copies.txt') + @($Also | Where-Object { $_ })
    $ids = Get-Content $files | Where-Object { $_.Trim() } | ForEach-Object { [int]($_.Trim().Split(' ')[0]) } | Sort-Object -Unique
    $now = (& "$PSScriptRoot\sound.ps1" mute $ids) -join ', '
    if ($now -ne $last) { Add-Content -Path $Log -Value "$(Get-Date -Format HH:mm:ss) $now"; $last = $now }
    Start-Sleep -Seconds 5
}
