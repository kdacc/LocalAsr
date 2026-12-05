[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$models = @{ small = "models\whisper-small"; medium = "models\whisper-medium" }
$cli = "src\LocalAsr.Cli"

foreach ($m in $models.Keys) {
  New-Item -ItemType Directory -Force "testdata\out\$m" | Out-Null
  Get-ChildItem "testdata\audio\*" -Include *.wav,*.mp3,*.flac | ForEach-Object {
    $lang = if ($_.BaseName -like "en*") { "en" } else { "uk" }
    $name = $_.BaseName
    Write-Host "$m  $($_.Name)  ($lang)"

    $out  = dotnet run -c Release --no-build --project $cli -- `
              --model $models[$m] --audio $_.FullName --language $lang 2>$null
    $code = $LASTEXITCODE
    if ($code -ne 0) { Write-Warning "ПОМИЛКА ($code): $m $name"; return }

    $text = ($out | Where-Object { $_ -notmatch '^\s*>' -and $_ -notmatch '^\[ERROR\]' }) -join " "
    Set-Content "testdata\out\$m\$name.txt" $text -Encoding utf8
  }
}