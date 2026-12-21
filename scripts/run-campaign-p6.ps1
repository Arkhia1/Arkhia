$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$binary = Join-Path $root "outputs\bin\gpr2077-p6.exe"
if (-not (Test-Path $binary)) {
    cargo build --release --manifest-path kernel/Cargo.toml --bin gpr2077
    New-Item -ItemType Directory -Force (Split-Path $binary) | Out-Null
    Copy-Item kernel\target\release\gpr2077.exe $binary
}
$log = Join-Path $root "outputs\calibration-p6-2077.log"
& $binary calibrate-batches outputs/calibration-p6-2077 1000 100 2077 4000 99 8 4 20 *>> $log
