#!/bin/bash
# Canonical compilation and verification flags for RustMC.
#
# Single source of truth, sourced by tools/cargo-rustmc (the `cargo rustmc test`
# front-end). Installed to $(pkgdatadir)/rustmc-config.sh by `make install`.

if [ "${RUSTMC_NATIVE:-0}" = "1" ] || [ "${RUSTMC_DETHV:-0}" = "1" ]; then
  # Native / DetHV execution mode: allow standard rustc MIR + LLVM -O3 optimizations
  # and SIMD/vectorization; keep only bitcode emission, fat LTO, panic=abort,
  # and overflow-checks=off.
  RUST_COMPILE_FLAGS=(
    "--emit=llvm-bc"
    "-Zdylib-lto"
    "-Zpanic_abort_tests"
    "-C panic=abort"
    "-C codegen-units=1"
    "-C embed-bitcode=yes"
    "-C overflow-checks=off"
    "-C prefer-dynamic=no"
    "-C lto=fat"
    "-C opt-level=3"
    "-C debuginfo=2"
    "--target=x86_64-unknown-linux-gnu"
  )
else
  RUST_COMPILE_FLAGS=(
    "--emit=llvm-bc,llvm-ir"
    "-Zdylib-lto"
    "-Zpanic_abort_tests"
    "-C panic=abort"
    "-C codegen-units=1"
    "-C embed-bitcode=yes"
    "-C overflow-checks=off"
    "-C target-feature=-avx,-avx2,-avx512f,-avx512bw,-avx512cd,-avx512dq,-avx512vl,-sse3,-ssse3,-sse4.1,-sse4.2,-xsave"
    "-C no-vectorize-slp"
    "-C no-vectorize-loops"
    "-C prefer-dynamic=no"
    "-C lto=fat"
    "-C opt-level=3"
    "-C debuginfo=2"
    "-C llvm-args=--bpf-expand-memcpy-in-order"
    "-C no-prepopulate-passes"
    "-C passes=ipsccp"
    "-C passes=globalopt"
    "-C passes=reassociate"
    "-C passes=argpromotion"
    "-C passes=typepromotion"
    "-C passes=lower-constant-intrinsics"
    "-C passes=memcpyopt"
    "-Z mir-opt-level=0"
    "--target=x86_64-unknown-linux-gnu"
  )
fi

GENMC_FLAGS=(
  --input-from-bitcode-file
  --mixer
  --disable-spin-assume
  --disable-loop-jump-threading
  --disable-code-condenser
  --disable-instruction-caching
  --disable-function-inliner
  --print-error-trace
  --disable-stop-on-system-error
)

RUST_TOOLCHAIN="${RUSTMC_TOOLCHAIN:-nightly-2026-10-27-x86_64-unknown-linux-gnu}"
LLVM_VERSION="${RUSTMC_LLVM_VERSION:-23}"
