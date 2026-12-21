param(
    [switch]$NoPython,
    [switch]$NoLint,
    [switch]$SlowTests
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$manifest = Join-Path $root "kernel\Cargo.toml"
$failures = @()

function Step($label, [scriptblock]$action) {
    Write-Host ""
    Write-Host "=== $label ===" -ForegroundColor Cyan
    try {
        & $action
        if ($LASTEXITCODE -ne 0 -and $null -ne $LASTEXITCODE) {
            throw "exit code $LASTEXITCODE"
        }
        Write-Host "OK: $label" -ForegroundColor Green
    }
    catch {
        Write-Host "FAILED: $label -> $_" -ForegroundColor Red
        $script:failures += $label
    }
}

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    $cargoFolder = Join-Path $env:USERPROFILE ".cargo\bin"
    if (Test-Path (Join-Path $cargoFolder "cargo.exe")) {
        $env:PATH = "$cargoFolder;$env:PATH"
        Write-Host "Rust found in $cargoFolder (added to the path of this run)." -ForegroundColor Yellow
    }
}
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "Rust is not installed ('cargo' command not found)." -ForegroundColor Red
    Write-Host "Install it from https://rustup.rs then close and reopen the terminal."
    exit 1
}

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$msvcPresent = (Get-Command link.exe -ErrorAction SilentlyContinue) -or (Test-Path $vswhere)
if (-not $msvcPresent) {
    $gnuToolchain = "stable-x86_64-pc-windows-gnu"
    $installedToolchains = (rustup toolchain list) -join "`n"
    if ($installedToolchains -match [regex]::Escape($gnuToolchain)) {
        $env:RUSTUP_TOOLCHAIN = $gnuToolchain
        Write-Host "MSVC linker missing: switching to the $gnuToolchain toolchain." -ForegroundColor Yellow
    }
    else {
        Write-Host "No linker available." -ForegroundColor Red
        Write-Host "Two solutions, either one is enough:"
        Write-Host "  1. install 'Desktop development with C++' (Visual Studio Build Tools);"
        Write-Host "  2. or install the GNU toolchain, which is self-sufficient:"
        Write-Host "     rustup toolchain install $gnuToolchain --component rustfmt --component clippy"
        exit 1
    }
}

Write-Host "GPR-2077 — full check" -ForegroundColor White
Write-Host ("Rust    : " + (cargo --version))
if ($env:RUSTUP_TOOLCHAIN) { Write-Host ("Toolchain: " + $env:RUSTUP_TOOLCHAIN) }
if (Get-Command python -ErrorAction SilentlyContinue) {
    Write-Host ("Python  : " + (python --version))
}

if (-not $NoLint) {
    Step "Rust code format (rustfmt applies the fixes)" {
        cargo fmt --manifest-path $manifest --all
    }
    Step "Rust lint (clippy, zero warnings tolerated)" {
        cargo clippy --manifest-path $manifest --all-targets --all-features -- -D warnings
    }
}
Step "Tests of the Rust kernel" { cargo test --manifest-path $manifest --all --all-features }
if ($SlowTests) {
    Step "Slow tests of the Rust kernel" {
        cargo test --manifest-path $manifest --all --all-features -- --ignored
    }
}
Step "Command line start-up" { cargo run --manifest-path $manifest --bin gpr2077 }

if (-not $NoPython) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        Step "Tests of the Python lab" { python -m pytest (Join-Path $root "lab") -q }
    }
    else {
        Write-Host "Python not found: lab part skipped." -ForegroundColor Yellow
    }
}

Write-Host ""
if ($failures.Count -eq 0) {
    Write-Host "ALL GREEN." -ForegroundColor Green
    exit 0
}
Write-Host ("FAILURES (" + $failures.Count + "):") -ForegroundColor Red
$failures | ForEach-Object { Write-Host ("  - " + $_) -ForegroundColor Red }
exit 1
