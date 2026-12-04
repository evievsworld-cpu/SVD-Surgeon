"""
Sum the Fisher (Hbar) chunks written by the SVD-LLM fork's step 7 into one file.

Step 7 with --hbar_num_chunks K --hbar_chunk_id i writes the Fisher sum over
its share of the calibration samples to <prefix>_chunk<i>, as a dict
{layer_name: tensor (full_k, full_k)}. The full Fisher is the sum over chunks
(the fork never divides by N; the update and selection are scale-invariant).

Writes <out> in the format step 6 reads with --reuse_hbars, plus <out>.json
with the settings. The sum is accumulated in float64 and saved in float32,
like the fork's own Hbars. The output is written to a temporary file first,
so an interrupted merge never leaves a partial <out>.

Run with the fork's venv:
  .venv/bin/python merge_hbar_chunks.py --prefix ./checkpoints_N6144/hbar_parts/hbar \
      --num_chunks 24 --out ./checkpoints_N6144/hbar.pt --meta '{"nsamples": 6144}'
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", required=True, help="hbar_save_path given to step 7")
    p.add_argument("--num_chunks", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--meta", default="{}", help="JSON object of settings to record")
    a = p.parse_args()

    total = None
    for i in range(a.num_chunks):
        path = f"{a.prefix}_chunk{i}"
        chunk = torch.load(path, map_location="cpu")
        if total is None:
            total = {k: v.double().clone() for k, v in chunk.items()}
            continue
        if chunk.keys() != total.keys():
            sys.exit(f"{path}: layer names differ from chunk 0")
        for k, v in chunk.items():
            if v.shape != total[k].shape:
                sys.exit(f"{path}: {k} has shape {tuple(v.shape)}, expected {tuple(total[k].shape)}")
            total[k] += v.double()

    out = {k: v.float() for k, v in total.items()}
    tmp = a.out + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, a.out)

    meta = json.loads(a.meta)
    meta.update(num_chunks=a.num_chunks, layers=len(out), chunk_prefix=a.prefix,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    Path(a.out + ".json").write_text(json.dumps(meta, indent=1))
    print(f"merged {a.num_chunks} chunks, {len(out)} layers -> {a.out}")


if __name__ == "__main__":
    main()
