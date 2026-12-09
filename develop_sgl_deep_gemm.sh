#!/usr/bin/env bash
# Editable SGL distribution: Python modules and JIT headers link to this checkout.
# Rerun this script after modifying the native TORCH_LIBRARY binding.
set -euo pipefail
ROOT_DIR=$(cd "$(dirname "$0")" && pwd)
STAGE_DIR="$ROOT_DIR/build/editable"
PKG_DIR="$STAGE_DIR/deep_gemm"
cd "$ROOT_DIR"
git submodule update --init --recursive
mkdir -p "$PKG_DIR/include"
cp sgl_deep_gemm/pyproject.toml sgl_deep_gemm/README.md sgl_deep_gemm/LICENSE "$STAGE_DIR/"
for name in __init__.py cuda_helpers.py build_ext.py VERSION; do
    ln -sfn "$ROOT_DIR/sgl_deep_gemm/$name" "$PKG_DIR/$name"
done
for name in utils testing legacy mega epilogue.py locality_domain.py; do
    ln -sfn "$ROOT_DIR/deep_gemm/$name" "$PKG_DIR/$name"
done
ln -sfn "$ROOT_DIR/deep_gemm/include/deep_gemm" "$PKG_DIR/include/deep_gemm"
ln -sfn "$ROOT_DIR/third-party/deep_jit/include/deep_jit" "$PKG_DIR/include/deep_jit"
for name in cute cutlass; do
    ln -sfn "$ROOT_DIR/third-party/cutlass/include/$name" "$PKG_DIR/include/$name"
done
python sgl_deep_gemm/build_ext.py "$ROOT_DIR" "$PKG_DIR/_C.so"
python -m pip install --no-build-isolation --no-deps -e "$STAGE_DIR"
# Test outside the root, whose upstream Python package has a different loader.
(cd /tmp && python -c 'import deep_gemm; print("Editable DeepGEMM:", deep_gemm.__file__)')
