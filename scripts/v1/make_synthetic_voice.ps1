# 技術検証専用: Windows標準の合成音声で日本語の仮データを作る。
# 本人の声ではないため、品質の合格判定には使わない。出力はlocal_data配下のみ。
param([string]$Out = "local_data/probe/synthetic")
Add-Type -AssemblyName System.Speech
$root = Split-Path (Split-Path $PSScriptRoot)
$dir = Join-Path $root $Out
New-Item -ItemType Directory -Force $dir | Out-Null
$lines = [IO.File]::ReadAllLines((Join-Path $PSScriptRoot "probe_sentences_ja.txt"), [Text.Encoding]::UTF8)
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(44100, 16, 1)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.SelectVoice("Microsoft Haruka Desktop")
$list = @()
for ($i = 0; $i -lt $lines.Length; $i++) {
    if (-not $lines[$i].Trim()) { continue }
    $name = "syn_{0:D3}.wav" -f $i
    $synth.SetOutputToWaveFile((Join-Path $dir $name), $fmt)
    $synth.Speak($lines[$i])
    $list += "$name|probe|ja|$($lines[$i])"
}
$synth.Dispose()
[IO.File]::WriteAllLines((Join-Path $dir "metadata.list"), $list, (New-Object Text.UTF8Encoding $false))
"$($list.Count) files"
