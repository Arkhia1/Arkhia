$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$binary = Join-Path $root "outputs\bin\gpr2077-p6.exe"
$log = Join-Path $root "outputs\calibration-p6-reserve-1000006.log"
& $binary calibrate-batches outputs/calibration-p6-reserve-1000006 1000 100 1000006 4000 99 8 4 20 *>> $log
