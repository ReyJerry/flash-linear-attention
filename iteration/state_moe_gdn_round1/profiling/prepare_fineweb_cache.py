#!/usr/bin/env python3
"""Build deterministic FineWeb-Edu uint16 memmap train & held-out val caches on Ceph."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer


_TOK = None


def _init_worker(tokenizer_root: str) -> None:
    global _TOK
    _TOK = AutoTokenizer.from_pretrained(tokenizer_root, local_files_only=True)


def _encode_chunk(texts: list[str]) -> np.ndarray:
    eos = _TOK.eos_token_id
    encoded = _TOK(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    out = []
    for ids in encoded:
        if ids:
            out.extend(ids)
            if eos is not None:
                out.append(eos)
    return np.asarray(out, dtype=np.uint16)


def tokenize_shards(
    parquet_paths: list[Path],
    tokenizer_root: str,
    target_tokens: int,
    out_path: Path,
    workers: int = 16,
) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".bin.tmp")
    buf = np.memmap(tmp_path, dtype=np.uint16, mode="w+", shape=(target_tokens,))
    written = 0
    docs_used = 0
    shards_used = []
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(tokenizer_root,)) as ex:
        for p in parquet_paths:
            if written >= target_tokens:
                break
            pf = pq.ParquetFile(p)
            shards_used.append(p.name)
            pending = []
            for batch in pf.iter_batches(columns=["text"], batch_size=512, use_threads=True):
                texts = [t or "" for t in batch.column("text").to_pylist()]
                pending.append(ex.submit(_encode_chunk, texts))
                if len(pending) >= workers * 2:
                    arr = pending.pop(0).result()
                    take = min(arr.size, target_tokens - written)
                    buf[written : written + take] = arr[:take]
                    written += take
                    docs_used += 512
                    if written >= target_tokens:
                        break
            for fut in pending:
                if written >= target_tokens:
                    fut.cancel()
                    continue
                arr = fut.result()
                take = min(arr.size, target_tokens - written)
                buf[written : written + take] = arr[:take]
                written += take
                docs_used += 512
            print(f"[{out_path.name}] shard={p.name} written={written:,}/{target_tokens:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    buf.flush()
    del buf
    os.replace(tmp_path, out_path)
    if written < target_tokens:
        raise RuntimeError(f"Only collected {written} tokens, needed {target_tokens}")

    h = hashlib.sha256()
    with out_path.open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return {
        "path": str(out_path),
        "tokens": written,
        "dtype": "uint16",
        "sha256": h.hexdigest(),
        "shards_used": shards_used,
        "docs_approx": docs_used,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/cephfs/akseli/fineweb-edu/sample/100BT"))
    parser.add_argument("--tokenizer-root", type=str, default="/mnt/cephfs/akseli/tokenizer/TinyLlama_v1.1")
    parser.add_argument("--cache-dir", type=Path, default=Path("/mnt/cephfs/akseli/state_moe_cache"))
    parser.add_argument("--train-tokens", type=int, default=262_144_000)
    parser.add_argument("--val-seqs", type=int, default=264)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    all_shards = sorted(args.data_root.glob("*.parquet"))
    train_shards = [p for p in all_shards if p.name.startswith("000_")]
    val_shards = [p for p in all_shards if p.name.startswith("001_")]
    if not train_shards or not val_shards:
        raise RuntimeError(f"Expected 000_* train and 001_* val shards in {args.data_root}")

    val_tokens = args.val_seqs * args.seq_len
    val_info = tokenize_shards(
        val_shards[:2], args.tokenizer_root, val_tokens, args.cache_dir / "fineweb_val_264x4096.bin", workers=args.workers
    )
    train_info = tokenize_shards(
        train_shards[:4], args.tokenizer_root, args.train_tokens, args.cache_dir / "fineweb_train_256m.bin", workers=args.workers
    )
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_root": str(args.data_root),
        "tokenizer_root": args.tokenizer_root,
        "seq_len": args.seq_len,
        "val_seqs": args.val_seqs,
        "val_scored_tokens": args.val_seqs * (args.seq_len - 1),
        "train_val_shard_overlap": sorted(set(train_info["shards_used"]) & set(val_info["shards_used"])),
        "train": train_info,
        "val": val_info,
    }
    manifest_path = args.cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
