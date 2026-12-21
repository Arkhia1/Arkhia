#!/usr/bin/env bash

set -u

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
manifest="$root/kernel/Cargo.toml"
no_python=0
no_lint=0
slow_tests=0
failures=()

for arg in "$@"; do
    case "$arg" in
        --no-python) no_python=1 ;;
        --no-lint)   no_lint=1 ;;
        --slow-tests) slow_tests=1 ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

step() {
    local label="$1"; shift
    echo
    echo "=== $label ==="
    if "$@"; then
        echo "OK: $label"
    else
        echo "FAILED: $label"
        failures+=("$label")
    fi
}

if ! command -v cargo >/dev/null 2>&1; then
    echo "Rust is not installed ('cargo' command not found)."
    echo "Install it from https://rustup.rs then reopen the terminal."
    exit 1
fi

echo "GPR-2077 — full check"
echo "Rust    : $(cargo --version)"
command -v python3 >/dev/null 2>&1 && echo "Python  : $(python3 --version)"

if [ "$no_lint" -eq 0 ]; then
    step "Rust code format (rustfmt applies the fixes)"         cargo fmt --manifest-path "$manifest" --all
    step "Rust lint (clippy, zero warnings tolerated)" \
        cargo clippy --manifest-path "$manifest" --all-targets --all-features -- -D warnings
fi
step "Tests of the Rust kernel" cargo test --manifest-path "$manifest" --all --all-features
if [ "$slow_tests" -eq 1 ]; then
    step "Slow tests of the Rust kernel"         cargo test --manifest-path "$manifest" --all --all-features -- --ignored
fi
step "Command line start-up" cargo run --manifest-path "$manifest" --bin gpr2077

if [ "$no_python" -eq 0 ]; then
    if command -v python3 >/dev/null 2>&1; then
        step "Tests of the Python lab" python3 -m pytest "$root/lab" -q
    else
        echo "Python not found: lab part skipped."
    fi
fi

echo
if [ "${#failures[@]}" -eq 0 ]; then
    echo "ALL GREEN."
    exit 0
fi
echo "FAILURES (${#failures[@]}):"
for e in "${failures[@]}"; do echo "  - $e"; done
exit 1
