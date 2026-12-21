param(
    [int]$MaxGames = 200,
    [string]$Weights = "models\ntuple_td_c1m.npz",
    [int]$Depth = 4
)

$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Path logs, screenshots -Force | Out-Null

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logPath = "logs\live_until_8192_$stamp.log"

Add-Type -AssemblyName System.Windows.Forms, System.Drawing

function Save-ScreenShot([string]$OutFile) {
    $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
    $bmp = New-Object System.Drawing.Bitmap $bounds.Width, $bounds.Height
    $gfx = [System.Drawing.Graphics]::FromImage($bmp)
    $gfx.CopyFromScreen($bounds.Location, [System.Drawing.Point]::Empty, $bounds.Size)
    $bmp.Save($OutFile, [System.Drawing.Imaging.ImageFormat]::Png)
    $gfx.Dispose()
    $bmp.Dispose()
}

$procInfo = New-Object System.Diagnostics.ProcessStartInfo
$procInfo.FileName = "python"
$procInfo.Arguments = "-m src.live_ui_agent --games $MaxGames --evaluator ntuple --ntuple-weights `"$Weights`" --lookahead-depth $Depth"
$procInfo.WorkingDirectory = (Get-Location).Path
$procInfo.RedirectStandardOutput = $true
$procInfo.RedirectStandardError = $true
$procInfo.UseShellExecute = $false
$procInfo.CreateNoWindow = $false

$proc = New-Object System.Diagnostics.Process
$proc.StartInfo = $procInfo
[void]$proc.Start()

$hit8192 = $false
while (-not $proc.StandardOutput.EndOfStream) {
    $line = $proc.StandardOutput.ReadLine()
    if ($null -eq $line) { continue }
    Write-Host $line
    Add-Content -Path $logPath -Value $line

    if ($line -match "Max Tile:\s*(8192|16384|32768|65536|131072)" -or $line -match "\b(8192|16384|32768)\b") {
        $shotPath = "screenshots\hit_8192_$(Get-Date -Format 'yyyyMMdd_HHmmss').png"
        Start-Sleep -Milliseconds 300
        Save-ScreenShot -OutFile $shotPath
        Write-Host "[SHOT] Saved $shotPath"
        $hit8192 = $true
        break
    }
}

if (-not $proc.HasExited) {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
}
Write-Host "Log saved to: $logPath | Hit 8192+: $hit8192"