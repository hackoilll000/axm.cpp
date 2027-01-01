# AXM.cpp one-line installer (Windows PowerShell)
# Usage:
#   irm https://raw.githubusercontent.com/hackoilll000/axm.cpp/main/install.ps1 | iex
# Optional env vars:
#   $env:AXMCPP_VERSION = "v0.6.0"
#   $env:AXMCPP_INSTALL_DIR = "$env:LOCALAPPDATA\axmcpp\bin"
#   $env:AXMCPP_REPO = "hackoilll000/axm.cpp"

$ErrorActionPreference = "Stop"

$Repo = if ($env:AXMCPP_REPO) { $env:AXMCPP_REPO } else { "hackoilll000/axm.cpp" }
$Version = if ($env:AXMCPP_VERSION) { $env:AXMCPP_VERSION } else { "v0.6.0" }
$InstallDir = if ($env:AXMCPP_INSTALL_DIR) { $env:AXMCPP_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "axmcpp\bin" }

if (-not [Environment]::Is64BitOperatingSystem) {
    throw "32-bit Windows is not supported."
}
$Arch = if ($env:PROCESSOR_ARCHITECTURE -match "ARM64") { "arm64" } else { "x64" }
$BaseUrl = if ($Version -eq "latest") {
    "https://github.com/$Repo/releases/latest/download"
} else {
    "https://github.com/$Repo/releases/download/$Version"
}

$Candidates = @(
    "axmcpp-$Version-windows-$Arch.exe",
    "axmcpp-windows-$Arch.exe",
    "axmcpp-win-x86_64.exe"
)

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("axmcpp-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $BinPath = $null
    $SelectedAsset = $null
    foreach ($Asset in $Candidates) {
        $TryPath = Join-Path $TmpDir $Asset
        Write-Host "Trying $BaseUrl/$Asset..."
        try {
            Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $TryPath -UseBasicParsing
            $BinPath = $TryPath
            $SelectedAsset = $Asset
            break
        } catch {
            continue
        }
    }

    if (-not $BinPath) {
        throw "No prebuilt Windows release asset found under $BaseUrl. Build from source with MSYS2/MinGW using: bash scripts/build.sh"
    }

    $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"
    try {
        Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath -UseBasicParsing
    } catch {
        throw "SHA256SUMS.txt could not be downloaded from $BaseUrl; refusing unverified install."
    }

    $ExpectedLine = Get-Content $SumsPath | Where-Object { $_ -match (" (\./)?" + [regex]::Escape($SelectedAsset) + "$") } | Select-Object -First 1
    if (-not $ExpectedLine) {
        throw "No SHA-256 entry found for $SelectedAsset in SHA256SUMS.txt; refusing unverified install."
    }
    $Expected = ($ExpectedLine -split "\s+")[0].ToLowerInvariant()
    $Actual = (Get-FileHash -Path $BinPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Actual -ne $Expected) {
        throw "SHA-256 mismatch for $SelectedAsset (expected $Expected, got $Actual)"
    }
    Write-Host "Verified SHA-256 for $SelectedAsset: $Actual"

    $Dest = Join-Path $InstallDir "axmcpp.exe"
    Move-Item -Force -Path $BinPath -Destination $Dest
    Write-Host "Installed axmcpp.exe to $Dest"
    Write-Host "Add '$InstallDir' to your user PATH if it is not already present."
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $TmpDir
}
