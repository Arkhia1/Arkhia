$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$binary = Join-Path $root "outputs\bin\gpr2077-p7.exe"
& $binary decide 60 1000007 3000 8 *> (Join-Path $root "outputs\decision-reserve-1000007.log")
