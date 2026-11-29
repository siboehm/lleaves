#!/usr/bin/env bash

set -euox pipefail

pushd benchmarks/data/
wget -q https://zenodo.org/records/24660659/files/benchmark_data.zip
unzip benchmark_data.zip
python gen_npy.py
popd