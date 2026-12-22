#!/usr/bin/env bash
set -euo pipefail

JULIA_VERSION="1.6.7"
JULIA_TARBALL="julia-${JULIA_VERSION}-linux-x86_64.tar.gz"
JULIA_DIR="julia-${JULIA_VERSION}"

if [ ! -d "${JULIA_DIR}" ]; then
  if [ ! -f "${JULIA_TARBALL}" ]; then
    wget "https://julialang-s3.julialang.org/bin/linux/x64/1.6/${JULIA_TARBALL}"
  fi
  tar -xzf "${JULIA_TARBALL}"
fi

export PATH="$(pwd)/${JULIA_DIR}/bin:${PATH}"
julia --version
julia -e 'using Pkg; Pkg.add(["HDF5", "CellFishing"])'
