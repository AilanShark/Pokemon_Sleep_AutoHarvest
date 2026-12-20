# Run in Windows PowerShell 5.1 to access the installed Windows Runtime OCR.
# The image is received through a pipe and is never saved to disk.
param([switch]$IngredientBadgeBatch, [switch]$FrameStream)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and
        $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
function Wait-Result ($operation, $resultType) {
    $task = $asTask.MakeGenericMethod($resultType).Invoke($null, @($operation))
    if (-not $task.Wait(4500)) { throw 'Windows OCR timed out' }
    $task.Result
}
function Read-BadgeOrScreenText ([byte[]] $imageBytes) {
    $language = New-Object Windows.Globalization.Language 'zh-Hant-TW'
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
    if (-not $engine) { throw 'Traditional Chinese Windows OCR unavailable' }
    $stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $writer = New-Object Windows.Storage.Streams.DataWriter($stream.GetOutputStreamAt(0))
    $writer.WriteBytes($imageBytes)
    $null = Wait-Result ($writer.StoreAsync()) ([uint32])
    $null = $writer.DetachStream()
    $stream.Seek(0)
    $decoder = Wait-Result ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Wait-Result ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $result = Wait-Result ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    $lines = @(
        foreach ($line in $result.Lines) {
            $words = @(
                foreach ($word in $line.Words) {
                    $r = $word.BoundingRect
                    @{'text'=$word.Text; 'x'=$r.X; 'y'=$r.Y; 'w'=$r.Width; 'h'=$r.Height}
                }
            )
            if ($words.Count) { @{'words'=$words} }
        }
    )
    return (ConvertTo-Json -InputObject $lines -Compress -Depth 5)
}

if ($FrameStream) {
    if ($IngredientBadgeBatch) { throw 'Conflicting OCR modes' }
    # One fresh DataWriter, decoder, bitmap and recognition result per request.
    # No disk, evaluation, command parsing, device interface, or shared output.
    $inbox = [IO.StreamReader]::new([Console]::OpenStandardInput(), [Text.Encoding]::ASCII)
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        for ($slot = 0; $slot -lt 24; $slot++) {
            $packet = $inbox.ReadLine()
            if ($null -eq $packet) { break }
            if ($packet.Length -le 33 -or $packet.Length -gt 11184845 -or
                $packet.Substring(0,33) -cnotmatch '^[a-f0-9]{32}:$') { throw 'Invalid OCR frame' }
            $nonce = $packet.Substring(0,32)
            $payload = [Convert]::FromBase64String($packet.Substring(33))
            $hash = [BitConverter]::ToString($hasher.ComputeHash($payload)).Replace('-','').ToLowerInvariant()
            $answer = Read-BadgeOrScreenText -imageBytes $payload
            [Console]::WriteLine($nonce + ':' + $hash + ':' + $answer)
            [Console]::Out.Flush()
            $packet = $payload = $answer = $null
        }
    } finally {
        $hasher.Dispose()
        $inbox.Dispose()
    }
    return
}

$memory = New-Object System.IO.MemoryStream
[Console]::OpenStandardInput().CopyTo($memory)
if (-not $IngredientBadgeBatch) {
    [Console]::Write((Read-BadgeOrScreenText -imageBytes $memory.ToArray()))
} else {
    # One inventory-cell image, eight independent transformations. Never
    # combine different screenshots, cells, modals or transaction states.
    $items = ConvertFrom-Json -InputObject ([Text.Encoding]::ASCII.GetString($memory.ToArray()))
    if ($items -isnot [array] -or $items.Count -ne 8) { throw 'Expected eight input images' }
    $hasher = [Security.Cryptography.SHA256]::Create()
    try {
        for ($slot=0; $slot -lt $items.Count; $slot++) {
            if ($items[$slot] -isnot [string]) { throw 'Invalid badge image' }
            $inputBytes = [Convert]::FromBase64String($items[$slot])
            $hash = [BitConverter]::ToString($hasher.ComputeHash($inputBytes)).Replace('-','').ToLowerInvariant()
            $json = Read-BadgeOrScreenText -imageBytes $inputBytes
            $row = @{index=$slot; sha256=$hash; result=$json}
            [Console]::WriteLine((ConvertTo-Json -InputObject $row -Compress -Depth 3))
        }
    } finally {
        $hasher.Dispose()
    }
}
