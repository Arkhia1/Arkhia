$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$binary = Join-Path $root "outputs\bin\gpr2077-convergence.exe"
if (-not (Test-Path $binary)) {
    cargo build --release --manifest-path kernel/Cargo.toml --bin gpr2077
    Copy-Item kernel\target\release\gpr2077.exe $binary
}
$log = Join-Path $root "outputs\convergence-p6.log"
& $binary convergence outputs/calibration-p6-2077 30 4 2000,8000,16000 99 4 1 1 *>> $log
& $binary convergence outputs/calibration-p6-2077 30 4 2000,4000 99 4 4 20 *>> $log
