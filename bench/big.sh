#!/usr/bin/env bash
# Exact 10 nearest neighbors of 1,000,000 points in 64 dimensions (256 MB file)
# inside a memory limit of 128 MB. The limit includes the page cache of the
# input file, so the file cannot stay in memory.
set -euo pipefail
cd "$(dirname "$0")"
FILE=data/big_1m_64.npy
# Remove the file from the page cache. Pages that another process loaded are
# not counted in the limit of this run.
python3 -c "import os,sys; fd=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)" "$FILE"
systemd-run --user --scope -q -p MemoryMax=128M -p MemorySwapMax=0 bash -c '
    exactdist knn "$0" -k 10 --memory 64M -o data/big --json > results/big.json
    cg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
    echo "{\"cgroup_memory_peak_bytes\": $(cat $cg/memory.peak), \"cgroup_memory_max_bytes\": $(cat $cg/memory.max)}" > results/big.cgroup.json
' "$FILE"
cat results/big.json results/big.cgroup.json
