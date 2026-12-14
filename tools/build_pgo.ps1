<#
.SYNOPSIS
Task 7c: Automated Profile-Guided Optimization (PGO) build for `fabric-nest` on Windows (i7-13650HX).
Uses 100% offline vendored crates (`--locked --offline`), profiles on representative `strat120` sets,
merges with `llvm-profdata`, and rebuilds with `-C profile-use` + `-C target-cpu=native`.
#>
param(
    [int]$ProfileFiles = 12,
    [double]$ProfileTimeSec = 10.0,
    [int]$Threads = 12,
    [switch]$Simd
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$CrateDir = Join-Path $RepoRoot "fabric-nest"
$PgoDir = Join-Path $CrateDir "target\pgo-data"
$MergedProf = Join-Path $PgoDir "merged.profdata"

# Locate llvm-profdata from rustup sysroot
$Sysroot = (rustc --print sysroot).Trim()
$LlvmProfdata = Get-ChildItem -Path $Sysroot -Recurse -Filter "llvm-profdata.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if (-not $LlvmProfdata) {
    throw "llvm-profdata.exe not found in $Sysroot. Install with: rustup component add llvm-tools-preview"
}

if (Test-Path $PgoDir) { Remove-Item -Recurse -Force $PgoDir }
New-Item -ItemType Directory -Force -Path $PgoDir | Out-Null

$FeatureArgs = @()
if ($Simd) { $FeatureArgs += @("--features", "sota-simd") }

Write-Host "[1/4] Building instrumented binary (profile-generate)..."
Push-Location $CrateDir
try {
    $env:RUSTFLAGS = "-C target-cpu=native -C profile-generate=$PgoDir"
    cargo build --release --locked --offline @FeatureArgs
    if ($LASTEXITCODE -ne 0) { throw "profile-generate build failed" }

    Write-Host "[2/4] Collecting PGO profiles on $ProfileFiles representative sets ($ProfileTimeSec s/file)..."
    $Bin = Join-Path $CrateDir "target\release\fabric-nest.exe"
    $OutTmp = Join-Path $CrateDir "target\pgo-out"
    New-Item -ItemType Directory -Force -Path $OutTmp | Out-Null

    $StratCsv = Join-Path $RepoRoot "tools\ci_reference_strat120.csv"
    $Files = Import-Csv $StratCsv | Select-Object -First $ProfileFiles -ExpandProperty file
    foreach ($f in $Files) {
        $InPath = Join-Path $RepoRoot "train\$f"
        $OutPath = Join-Path $OutTmp $f
        & $Bin --time-limit $ProfileTimeSec --threads $Threads --seed 42 $InPath $OutPath | Out-Null
    }

    Write-Host "[3/4] Merging raw profile data with llvm-profdata..."
    $ProfrawFiles = Get-ChildItem -Path $PgoDir -Filter "*.profraw" | Select-Object -ExpandProperty FullName
    if (-not $ProfrawFiles) { throw "No .profraw files generated in $PgoDir" }
    & $LlvmProfdata merge -o $MergedProf $ProfrawFiles
    if ($LASTEXITCODE -ne 0) { throw "llvm-profdata merge failed" }

    Write-Host "[4/4] Building final PGO-optimized binary (profile-use + target-cpu=native)..."
    $env:RUSTFLAGS = "-C target-cpu=native -C profile-use=$MergedProf"
    cargo build --release --locked --offline @FeatureArgs
    if ($LASTEXITCODE -ne 0) { throw "profile-use build failed" }
    Write-Host "SUCCESS: PGO binary ready at $Bin"
} finally {
    Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    Pop-Location
}
