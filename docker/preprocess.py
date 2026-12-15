"""Parallel version of ShiftsDataset.process() for one split.

Writes the same processed/*.pt files that src/data/shifts_dataset.py would
write sequentially on first use, with a multiprocessing pool.
Usage: python docker/preprocess.py <shifts_root> <split> [n_workers]
"""
import json
import os
import sys
import multiprocessing

from tqdm import tqdm
from ysdc_dataset_api.utils import get_file_paths

sys.path.insert(0, os.getcwd())
from src.data.shifts_dataset import process_shifts  # noqa: E402



def safe_process(arg):
    try:
        process_shifts(arg)
        return None
    except Exception as err:  # report and continue, like a skipped scene
        return f"{arg[0]}: {err!r}"


def main():
    root, split = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    sub = {"train": "canonical-trn-dev-data/train",
           "dev": "canonical-trn-dev-data/development",
           "eval": "canonical-eval-data/evaluation"}[split]
    raw_dir = os.path.join(root, sub)
    raw_paths = get_file_paths(raw_dir)
    names = [os.path.join(*f.split(os.sep)[-2:]) for f in raw_paths]
    processed = [os.path.join(raw_dir, "processed", os.path.splitext(f)[0] + ".pt") for f in names]
    with open(os.path.join(raw_dir, "tags.txt")) as f:
        tags = [json.loads(line.strip()) for line in f]
    # same pairing as ShiftsDataset.create_process_args (raw_paths = raw_dir/raw_file_names)
    args = [[os.path.join(raw_dir, n), split, tags[i], 50, processed[i]]
            for i, n in enumerate(names) if not os.path.exists(processed[i])]
    for p in {os.path.dirname(a[4]) for a in args}:
        os.makedirs(p, exist_ok=True)
    print(f"[preprocess] {split}: {len(names)} scenes, {len(args)} to process, {workers} workers")
    errors = []
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for res in tqdm(pool.imap_unordered(safe_process, args, chunksize=16), total=len(args)):
            if res:
                errors.append(res)
    print(f"[preprocess] {split}: done, {len(errors)} errors")
    for e in errors[:10]:
        print("  ", e)


if __name__ == "__main__":
    main()
