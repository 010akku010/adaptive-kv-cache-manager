"""
Download the public traces used by the real-data workload and write the compact derived files.

Raw downloads go to data/raw/ (git-ignored, ~700 MB). The derived files in data/real/ hold only
numbers (token counts per conversation turn; request timestamps), no conversation text, and are
what src/realtrace.py reads. The SHA-256 checks make every run start from byte-identical inputs.

Sources
-------
* BurstGPT (Wang et al., KDD 2025), Azure OpenAI GPT request log, CC-BY-4.0:
  https://github.com/HPMLL/BurstGPT  (release v1.1, BurstGPT_without_fails_1.csv)
* ShareGPT conversations (Vicuna release, ShareGPT_V3_unfiltered_cleaned_split.json):
  https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered

Usage:
    python scripts/fetch_traces.py            # download (if missing) + prepare
    python scripts/fetch_traces.py --no-download --raw-dir D:/traces
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.realtrace import (  # noqa: E402
    BURSTGPT_FILE,
    DEFAULT_DATA_DIR,
    SHAREGPT_FILE,
    parse_burstgpt,
    parse_sharegpt,
    write_arrivals,
    write_conversations,
)

SOURCES = {
    "burstgpt": (
        "https://github.com/HPMLL/BurstGPT/releases/download/v1.1/BurstGPT_without_fails_1.csv",
        "BurstGPT_without_fails_1.csv",
        "a4d068a7113ec0290e74063a1b3447dc6001a30e4298eb313581b71006dda1f4",
    ),
    "sharegpt": (
        "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/"
        "ShareGPT_V3_unfiltered_cleaned_split.json",
        "ShareGPT_V3_unfiltered_cleaned_split.json",
        "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4",
    ),
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key: str, raw_dir: str, download: bool) -> str:
    url, name, digest = SOURCES[key]
    path = os.path.join(raw_dir, key, name)
    if not os.path.exists(path):
        if not download:
            raise SystemExit(f"missing {path} (run without --no-download)")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    actual = sha256(path)
    if actual != digest:
        raise SystemExit(f"{path}: SHA-256 {actual} does not match the expected {digest}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=os.path.join(ROOT, "data", "raw"))
    parser.add_argument("--out-dir", default=DEFAULT_DATA_DIR)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    burst_path = fetch("burstgpt", args.raw_dir, not args.no_download)
    with open(burst_path, encoding="utf-8", newline="") as fh:
        arrivals = parse_burstgpt(csv.DictReader(fh))
    write_arrivals(os.path.join(args.out_dir, BURSTGPT_FILE), arrivals)
    span_days = (arrivals[-1].time_s - arrivals[0].time_s) / 86400
    print(f"BurstGPT: {len(arrivals)} successful requests over {span_days:.1f} days")

    share_path = fetch("sharegpt", args.raw_dir, not args.no_download)
    with open(share_path, encoding="utf-8") as fh:
        conversations = parse_sharegpt(json.load(fh))
    write_conversations(
        os.path.join(args.out_dir, SHAREGPT_FILE), conversations, source=SOURCES["sharegpt"][0]
    )
    turns = sum(len(c) for c in conversations)
    print(f"ShareGPT: {len(conversations)} conversations, {turns} turns "
          f"({turns / len(conversations):.2f} turns per conversation)")
    print(f"wrote derived files to {args.out_dir}")


if __name__ == "__main__":
    main()
