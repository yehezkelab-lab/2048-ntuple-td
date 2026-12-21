# Build script for compiling src/c_ntuple_td.c into src/c_ntuple_td.dll using MSVC 2022 Build Tools.
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$SrcFile = Join-Path $ProjectRoot "src\c_ntuple_td.c"
$OutDll = Join-Path $ProjectRoot "src\c_ntuple_td.dll"
$BuildTmp = Join-Path $ProjectRoot "build_c_tmp"

if (-not (Test-Path $SrcFile)) {
    throw "Source file not found: $SrcFile"
}

$VsWhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
$Vcvars = $null
if (Test-Path $VsWhere) {
    $VsPath = & $VsWhere -latest -products * -property installationPath
    if ($VsPath) {
        $Candidate = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $Candidate) {
            $Vcvars = $Candidate
        }
    }
}

if (-not $Vcvars) {
    throw "Could not locate MSVC vcvars64.bat via vswhere.exe."
}

New-Item -ItemType Directory -Force -Path $BuildTmp | Out-Null
try {
    $ObjFile = Join-Path $BuildTmp "c_ntuple_td.obj"
    $TmpDll = Join-Path $BuildTmp "c_ntuple_td.dll"
    $OldDll = Join-Path $ProjectRoot "src\c_ntuple_td.dll.old"
    $Cmd = "call `"$Vcvars`" && cl.exe /nologo /O2 /Oi /Ot /LD /Fo`"$ObjFile`" /Fe`"$TmpDll`" `"$SrcFile`" /link /IMPLIB:`"$BuildTmp\c_ntuple_td.lib`" /PDB:`"$BuildTmp\c_ntuple_td.pdb`""
    Write-Host "Building $OutDll with MSVC..."
    cmd.exe /c $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "MSVC compilation failed with exit code $LASTEXITCODE"
    }
    if (Test-Path $OldDll) {
        Remove-Item -Force $OldDll -ErrorAction SilentlyContinue
    }
    try {
        Copy-Item -Force $TmpDll $OutDll
    }
    catch {
        # If another process holds an open lock on c_ntuple_td.dll, rename it aside atomically.
        $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
        $LockedTarget = Join-Path $ProjectRoot "src\c_ntuple_td.dll.old"
        if (Test-Path $LockedTarget) {
            $LockedTarget = Join-Path $ProjectRoot "src\c_ntuple_td.dll.$Stamp.old"
        }
        Move-Item -Force $OutDll $LockedTarget
        Move-Item -Force $TmpDll $OutDll
    }
    Write-Host "Successfully built $OutDll"
}
finally {
    if (Test-Path $BuildTmp) {
        Remove-Item -Recurse -Force $BuildTmp
    }
}
