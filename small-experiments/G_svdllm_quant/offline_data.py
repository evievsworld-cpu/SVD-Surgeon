"""
Offline dataset loading for machines without internet (KISLURM nodes).

The SVD-LLM fork calls datasets.load_dataset() with hub IDs:
  - ("wikitext", "wikitext-2-raw-v1", split=...)
  - ("allenai/c4", data_files={"train"|"validation": "en/c4-....json.gz"}, split=...)
Offline, the c4 call fails ("multiple 'allenai/c4' configurations in the cache").

If LOCAL_DATA_DIR is set, this module replaces load_dataset with a version that
reads the same files from local copies instead:
  $LOCAL_DATA_DIR/wikitext/wikitext-2-raw-v1/{train,validation,test}-00000-of-00001.parquet
  $LOCAL_DATA_DIR/c4/en/c4-train.00000-of-01024.json.gz
  $LOCAL_DATA_DIR/c4/en/c4-validation.00000-of-00008.json.gz
These are the files the hub IDs resolve to, so the text and row order are the
same. Any other call goes to the original load_dataset. If LOCAL_DATA_DIR is
unset, nothing is changed (VPS behaviour).

Import this before the fork's utils.data_utils (it patches the datasets module,
so a later `from datasets import load_dataset` also gets the patched version).
Imported by run_fork_cpu.py, quant_opt.py and profile_whitening.py.
"""

import os

ROOT = os.environ.get("LOCAL_DATA_DIR")

if ROOT:
    import datasets

    _orig = datasets.load_dataset

    def load_dataset(path, name=None, *args, split=None, data_files=None, **kw):
        if path in ("wikitext", "Salesforce/wikitext") and name == "wikitext-2-raw-v1":
            f = os.path.join(ROOT, "wikitext", "wikitext-2-raw-v1",
                             f"{split}-00000-of-00001.parquet")
            return _orig("parquet", data_files={split: f}, split=split)
        if path == "allenai/c4" and isinstance(data_files, dict):
            local = {k: os.path.join(ROOT, "c4", v) for k, v in data_files.items()}
            return _orig("json", data_files=local, split=split)
        return _orig(path, name, *args, split=split, data_files=data_files, **kw)

    datasets.load_dataset = load_dataset
    print(f"offline_data: datasets read from {ROOT}", flush=True)
