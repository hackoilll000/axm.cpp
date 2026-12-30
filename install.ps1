# AXM.cpp one-line installer (Windows PowerShell)
# Usage:
#   irm https://raw.githubusercontent.com/hackoilll000/axm.cpp/main/install.ps1 | iex
# Optional env vars:
#   $env:AXMCPP_VERSION = "v0.3.0"
#   $env:AXMCPP_INSTALL_DIR = "$env:LOCALAPPDATA\axmcpp\bin"
#   $env:AXMCPP_REPO = "hackoilll000/axm.cpp"

$ErrorActionPreference = "Stop"

$Repo = if ($env:AXMCPP_REPO) { $env:AXMCPP_REPO } else { "hackoilll000/axm.cpp" }
$Version = if ($env:AXMCPP_VERSION) { $env:AXMCPP_VERSION } else { "latest" }
$InstallDir = if ($env:AXMCPP_INSTALL_DIR) { $env:AXMCPP_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "axmcpp\bin" }

$Arch = if ([Environment]::Is64BitOperatingSystem) { "x86_64" } else { throw "32-bit Windows is not supported." }
$Asset = "axmcpp-win-$Arch.exe"
$BaseUrl = if ($Version -eq "latest") {
    "https://github.com/$Repo/releases/latest/download"
} else {
    "https://github.com/$Repo/releases/download/$Version"
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("axmcpp-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $BinPath = Join-Path $TmpDir $Asset
    $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"

    Write-Host "Downloading $Asset from $BaseUrl..."
    try {
        Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $BinPath -UseBasicParsing
    } catch {
        throw "Prebuilt Windows release asset ($Asset) not found. See docs/BUILDING.md to build from source with MinGW/MSVC and axmc 0.3.0-beta."
    }

    try {
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing
        $ExpectedLine = Get-Content $SumsPath | Where-Object { $_ -match " $Asset$" } | Select-Object -First 1
        if ($ExpectedLine) {
            $Expected = ($ExpectedLine -split "\s+")[0].ToLowerInvariant()
            $Actual = (Get-FileHash -Path $BinPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($Actual -ne $Expected) {
                throw "SHA-256 mismatch for $Asset (expected $Expected, got $Actual)"
            }
            Write-Host "Verified SHA-256 for $Asset"
        } else {
            Write-Warning "No SHA-256 entry found for $Asset; continuing."
        }
    } catch {
        Write-Warning "Could not verify SHA256SUMS.txt: $($_.Exception.Message)"
    }

    $Dest = Join-Path $InstallDir "axmcpp.exe"
    Move-Item -Force -Path $BinPath -Destination $Dest
    Write-Host "Installed axmcpp.exe to $Dest"
    Write-Host "Add '$InstallDir' to your user PATH if it is not already present."
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
