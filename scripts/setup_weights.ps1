# Setup script to download pre-trained v1.0.0 6-tuple backoff N-Tuple TD weights into models/.
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ModelsDir = Join-Path $ProjectRoot "models"
$ReleaseTag = "v1.0.0"
$BaseUrl = "https://github.com/yehezkelab-lab/2048-ntuple-td/releases/download/$ReleaseTag"
$ReleasePageUrl = "https://github.com/yehezkelab-lab/2048-ntuple-td/releases/tag/$ReleaseTag"

$WeightFiles = @(
    "ntuple_td_6t_backoff_g1_2m5.npz",
    "ntuple_td_6t_backoff_g1_2m5.json"
)

New-Item -ItemType Directory -Force -Path $ModelsDir | Out-Null

# Ensure TLS 1.2+ on Windows PowerShell 5.1 when downloading from GitHub Releases.
try {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
}
catch {
    # Ignore if runtime defaults already handle modern TLS.
}

foreach ($FileName in $WeightFiles) {
    $DestPath = Join-Path $ModelsDir $FileName
    if ((Test-Path $DestPath) -and ((Get-Item $DestPath).Length -gt 0)) {
        $SizeMb = [Math]::Round(((Get-Item $DestPath).Length / 1MB), 2)
        Write-Host "[ok] $FileName already present in models/ ($SizeMb MB)."
        continue
    }

    $Url = "$BaseUrl/$FileName"
    $TempPath = "$DestPath.part"
    if (Test-Path $TempPath) {
        Remove-Item -Force $TempPath -ErrorAction SilentlyContinue
    }

    Write-Host "Downloading $FileName from $Url ..."
    try {
        $OldProgress = $ProgressPreference
        $ProgressPreference = "SilentlyContinue"
        try {
            Invoke-WebRequest -Uri $Url -OutFile $TempPath -UseBasicParsing
        }
        finally {
            $ProgressPreference = $OldProgress
        }

        if (-not (Test-Path $TempPath) -or ((Get-Item $TempPath).Length -le 0)) {
            throw "Downloaded file was empty: $FileName"
        }

        Move-Item -Force $TempPath $DestPath
        $SizeMb = [Math]::Round(((Get-Item $DestPath).Length / 1MB), 2)
        Write-Host "[ok] Saved $DestPath ($SizeMb MB)."
    }
    catch {
        if (Test-Path $TempPath) {
            Remove-Item -Force $TempPath -ErrorAction SilentlyContinue
        }

        $StatusCode = $null
        if ($_.Exception.Response -and $_.Exception.Response.StatusCode) {
            $StatusCode = [int]$_.Exception.Response.StatusCode
        }

        Write-Host ""
        if ($StatusCode -eq 404) {
            Write-Host "[error] Release asset not found (HTTP 404): $Url" -ForegroundColor Red
            Write-Host "The $ReleaseTag release or '$FileName' asset is not published on GitHub yet." -ForegroundColor Yellow
        }
        else {
            Write-Host "[error] Could not download '$FileName' (offline, blocked, or network error)." -ForegroundColor Red
            Write-Host "Details: $($_.Exception.Message)" -ForegroundColor DarkGray
        }
        Write-Host ""
        Write-Host "Manual setup instructions:" -ForegroundColor Cyan
        Write-Host "  1. Open: $ReleasePageUrl"
        Write-Host "  2. Download BOTH files from release ${ReleaseTag}:"
        Write-Host "       - ntuple_td_6t_backoff_g1_2m5.npz"
        Write-Host "       - ntuple_td_6t_backoff_g1_2m5.json"
        Write-Host "  3. Place them inside:"
        Write-Host "       $ModelsDir"
        Write-Host ""
        Write-Host "Or run fast verification without pre-trained weights using self-play:"
        Write-Host "  python -m src.ntuple_td --episodes 5000 --layout 6tuple_backoff --save-path models\ntuple_td_demo.npz"
        exit 1
    }
}

Write-Host ""
Write-Host "Weights ready in $ModelsDir" -ForegroundColor Green
Write-Host "Watch the AI play now (Tkinter GUI):"
Write-Host "  python -m src.live_ui_agent --mode tk --evaluator ntuple --ntuple-weights models\ntuple_td_6t_backoff_g1_2m5.npz --lookahead-depth 4 --ntuple-endgame-16384 --adaptive-depth"
