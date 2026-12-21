#!/usr/bin/env bash
# Mengunduh dataset NusaX (Winata dkk., EACL 2023; lisensi Apache 2.0) ke data/nusax
set -e
mkdir -p data
if [ ! -d data/nusax ]; then
  git clone --depth 1 https://github.com/IndoNLP/nusax.git data/nusax
fi
echo "Data siap di data/nusax/datasets"
