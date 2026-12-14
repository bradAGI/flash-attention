#!/usr/bin/env bash
# ptx_matrix.sh <tree> <outdir> <jobs> [regex]: compile the existing-kernel matrix of one checkout, no GPU needed.
# Needs PY=<venv python>. Every case gets a private dump dir: kept artifact names collide and silently overwrite each other.
K=$(cd "$(dirname "$0")" && pwd); O=$(mkdir -p "$2" && cd "$2" && pwd); export K O PY=${PY:?set PY to the venv python}; J=$3; RX=${4:-.}
rm -rf "${O:?}"/*; cd "$1" || exit 1; export PYTHONPATH=$PWD/agent_space/pypath FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=0 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
$PY $K/ptx_case.py list | grep -E "$RX" | xargs -P $J -I{} sh -c 'mkdir -p $O/_dump/{}; CUTE_DSL_DUMP_DIR=$O/_dump/{} nice -n 5 timeout 600 $PY -W ignore $K/ptx_case.py {} $O > $O/{}.log 2>&1 || echo "{}: $(grep -E "^[A-Za-z.]*(Error|Exception)" $O/{}.log | tail -1 | cut -c1-200)" >> $O/_failed.txt'
rm -rf $O/_dump; echo "$1: $(find $O -name '*.ptx' | wc -l) kernels, $(cat $O/_failed.txt 2>/dev/null | wc -l) failed"; cat $O/_failed.txt 2>/dev/null
