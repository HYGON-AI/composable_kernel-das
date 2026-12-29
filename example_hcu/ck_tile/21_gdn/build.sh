#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
build_dir="${BUILD_DIR:-${repo_root}/build}"
targets="${GPU_TARGETS:-gfx936}"
compiler="${CXX:-/opt/dtk/bin/hipcc}"
# Match the AITER toolchain on gfx936. Explicit CXX selections take precedence.
if [[ -z "${CXX:-}" && "$targets" == gfx936 && -x /opt/dtk/bin/aicc ]]; then
  compiler=/opt/dtk/bin/aicc
fi

cmake -S "${repo_root}" -B "${build_dir}" \
  -DCMAKE_CXX_COMPILER="${compiler}" \
  -DGPU_TARGETS="${targets}" \
  -DBUILD_DEV=ON \
  -DBUILD_EXAMPLE=ON \
  -DBUILD_TEST=OFF

cmake --build "${build_dir}" \
  --target tile_example_gdn_prefill tile_example_gdn_decode tile_example_gdn_output_grid \
  -j "${JOBS:-8}"
