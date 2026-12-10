# Speed and memory benchmark. The model is loaded ONCE per configuration,
# then each file is transcribed $Runs times in the same process (CLI --bench mode).
# The first run is considered cold (JIT and ONNX Runtime warm-up); the mean is computed over the rest.
#
# Usage:  powershell -ExecutionPolicy Bypass -File .\tools\measure.ps1
#          powershell -ExecutionPolicy Bypass -File .\tools\measure.ps1 -Runs 5 -Models whisper-small

param(
    [string[]] $Models = @("whisper-small", "whisper-medium"),
    [string[]] $Audio  = @("testdata\audio\audio-1.mp3", "testdata\audio\en-audio-4.mp3", "testdata\audio\en-audio-6.mp3"),
    [int]      $Runs   = 3,
    [switch]   $CompareCache,
    [string]   $Csv    = "testdata\measure.csv"
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$exe = "src\LocalAsr.Cli\bin\Release\net10.0\LocalAsr.Cli.exe"
if (-not (Test-Path $exe)) { throw "$exe not found. Run first: dotnet build -c Release" }
if (Test-Path $Csv) { Remove-Item $Csv }

$cacheModes = if ($CompareCache) { @($true, $false) } else { @($true) }

foreach ($model in $Models) {
    foreach ($useCache in $cacheModes) {
        $cliArgs = @("--model", "models\$model", "--bench", $Runs, "--csv", $Csv)
        foreach ($a in $Audio) { $cliArgs += @("--audio", $a) }
        if (-not $useCache) { $cliArgs += "--no-cache" }

        Write-Host "=== $model, KV-cache: $useCache ===" -ForegroundColor Cyan
        & $exe @cliArgs
        if ($LASTEXITCODE -ne 0) { Write-Warning "Error: $model (exit code $LASTEXITCODE)" }
    }
}

$rows = Import-Csv $Csv
$summary = $rows | Group-Object model, kv_cache, audio | ForEach-Object {
    $all  = $_.Group
    $warm = @($all | Where-Object { [int]$_.run -gt 1 })
    if ($warm.Count -eq 0) { $warm = $all }
    $t   = ($warm | ForEach-Object { [double]::Parse($_.transcribe_s, [cultureinfo]::InvariantCulture) } | Measure-Object -Average).Average
    $dur = [double]::Parse($all[0].audio_s, [cultureinfo]::InvariantCulture)
    [pscustomobject]@{
        Model       = $all[0].model
        KvCache     = $all[0].kv_cache
        Audio       = $all[0].audio
        AudioSec    = [math]::Round($dur, 1)
        LoadSec     = [math]::Round([double]::Parse($all[0].load_s, [cultureinfo]::InvariantCulture), 1)
        ColdSec     = [math]::Round([double]::Parse($all[0].transcribe_s, [cultureinfo]::InvariantCulture), 1)
        WarmSec     = [math]::Round($t, 1)
        RTF         = [math]::Round($t / $dur, 2)
        PeakMB      = ($all | ForEach-Object { [int]$_.peak_mb } | Measure-Object -Maximum).Maximum
    }
}
$summary | Format-Table -AutoSize

Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
"RAM, GB: " + [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
