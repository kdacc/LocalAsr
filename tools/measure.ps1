$exe = "src\LocalAsr.Cli\bin\Release\net10.0\LocalAsr.Cli.exe"

function Measure-Run($model, $audio) {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process $exe -ArgumentList "--model `"$model`" --audio `"$audio`"" `
         -PassThru -NoNewWindow -RedirectStandardOutput "out.txt" -RedirectStandardError "err.txt"
    $null = $p.Handle
    $peak = 0
    while (-not $p.HasExited) {
        try { $p.Refresh(); if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 } } catch {}
        Start-Sleep -Milliseconds 50
    }
    $sw.Stop()
    if ($p.ExitCode -ne 0) { Write-Warning "Помилка ($audio): $(Get-Content out.txt -Raw)" }
    [pscustomobject]@{
        Model    = Split-Path $model -Leaf
        Audio    = Split-Path $audio -Leaf
        Seconds  = [math]::Round($sw.Elapsed.TotalSeconds, 1)
        PeakMB   = [math]::Round($peak / 1MB)
        ExitCode = $p.ExitCode
    }
}

$results = @()
foreach ($model in "models\whisper-small", "models\whisper-medium") {
    foreach ($audio in "testdata\audio\audio-1.mp3", "testdata\audio\audio-4.mp3", "testdata\audio\long-audio.mp3") {
        for ($i = 1; $i -le 2; $i++) {
            $results += Measure-Run $model $audio
        }
    }
}
$results | Format-Table -AutoSize

Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
"RAM, GB: " + [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)