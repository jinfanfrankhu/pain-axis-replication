#!/usr/bin/env bash
# Copy every results folder in the repo (and the demo's source data) to the
# persistent /workspace volume, keeping the repo-relative paths.
cd /root/repo
mkdir -p /workspace/out
find . -path ./original -prune -o -path ./work -prune -o -type d \( -name results -o -path ./demo/source \) -print \
  | while read -r d; do cp -r --parents "$d" /workspace/out/; done
echo "### SYNCED $(date)"
