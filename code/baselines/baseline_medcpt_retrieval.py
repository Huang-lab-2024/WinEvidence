"""Zero-shot MedCPT query/article bi-encoder baseline for WinEvidence.

The candidate pool, query fields, top-k output and deterministic tie-breaking
match baseline_dense_biomedical_retrieval.py. MedCPT uses its paired query and
article encoders and the official [CLS] representation with dot-product ranking.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm

from baseline_dense_biomedical_retrieval import (
    build_query, clean_text, enumerate_windows, load_civic_queries,
    load_completed_keys, load_sentences_by_pmid, resolve_device,
)


def encode(texts, tokenizer, model, device, batch_size, max_length):
    batches = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start:start + batch_size], padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            batches.append(model(**encoded).last_hidden_state[:, 0, :].cpu().numpy())
    return np.concatenate(batches, axis=0).astype(np.float32, copy=False)


def rank(scores, windows, topk):
    indices = sorted(
        range(len(windows)),
        key=lambda i: (-float(scores[i]), int(windows[i].n_sents), int(windows[i].start_idx)),
    )
    return [{
        "rank": rank_no,
        "score": float(scores[index]),
        "text": windows[index].text,
        "span": [windows[index].sid_start, windows[index].sid_end],
        "n_sents": int(windows[index].n_sents),
        "window_scope": windows[index].window_scope,
        "source": "medcpt_biencoder",
    } for rank_no, index in enumerate(indices[:topk], 1)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--civic_csv", required=True)
    parser.add_argument("--ptc_sents_jsonl", required=True)
    parser.add_argument("--out_jsonl", required=True)
    parser.add_argument(
        "--eid_csv", default="",
        help="Optional CSV containing an eid/EID column; restrict execution to these EIDs.",
    )
    parser.add_argument(
        "--query_audit_csv", default="",
        help="Optional output containing the exact frozen MedCPT query for every retained EID.",
    )
    parser.add_argument(
        "--query_source_jsonl", default="",
        help="Optional frozen prediction JSONL containing eid/pmid/query. When supplied, its exact query overrides CSV-derived text.",
    )
    parser.add_argument(
        "--prepare_only", action="store_true",
        help="Validate/filter queries and write --query_audit_csv without loading MedCPT.",
    )
    parser.add_argument("--query_model", default="ncbi/MedCPT-Query-Encoder")
    parser.add_argument("--article_model", default="ncbi/MedCPT-Article-Encoder")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max_win_sents", type=int, default=3)
    parser.add_argument("--query_max_length", type=int, default=64)
    parser.add_argument("--article_max_length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    rows = load_civic_queries(args.civic_csv)
    if args.eid_csv:
        with open(args.eid_csv, encoding="utf-8-sig", newline="") as handle:
            id_rows = list(csv.DictReader(handle))
        if not id_rows:
            raise ValueError(f"No rows in --eid_csv: {args.eid_csv}")
        eid_column = "eid" if "eid" in id_rows[0] else "EID"
        allowed_eids = {clean_text(row.get(eid_column, "")) for row in id_rows}
        rows = [row for row in rows if row["eid"] in allowed_eids]
        print(f"[FILTER] EIDs retained: {len(rows)}")
        retained = {row["eid"] for row in rows}
        missing = sorted(allowed_eids - retained)
        if missing:
            raise ValueError(f"{len(missing)} requested EIDs absent from --civic_csv; first: {missing[:10]}")
    duplicate_keys = [(row["eid"], row["pmid"]) for row in rows]
    if len(duplicate_keys) != len(set(duplicate_keys)):
        raise ValueError("Duplicate EID-PMID rows after filtering; query inputs are not uniquely aligned.")
    if args.limit > 0:
        rows = rows[:args.limit]
    if args.query_source_jsonl:
        frozen = {}
        conflicting_frozen_keys = set()
        with open(args.query_source_jsonl, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                key = (clean_text(item.get("eid")), clean_text(item.get("pmid")))
                query = str(item.get("query") or "").strip()
                if key in frozen and frozen[key] != query:
                    conflicting_frozen_keys.add(key)
                # Preserve the last record, matching the evaluation loader's
                # EID-keyed overwrite behavior for the existing baseline file.
                frozen[key] = query
        missing_queries = []
        for row in rows:
            key = (row["eid"], row["pmid"])
            if key not in frozen or not frozen[key]:
                missing_queries.append(key)
            else:
                row["query"] = frozen[key]
        if missing_queries:
            raise ValueError(f"{len(missing_queries)} rows lack a frozen query; first: {missing_queries[:10]}")
        print(f"[QUERY SOURCE] exact frozen queries applied: {len(rows)}")
        if conflicting_frozen_keys:
            print(f"[QUERY SOURCE] conflicting duplicate keys resolved by last occurrence: {len(conflicting_frozen_keys)}")
    if args.query_audit_csv:
        audit_path = Path(args.query_audit_csv)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["eid", "pmid", "gene", "variant", "disease", "therapy", "statement", "query"])
            writer.writeheader()
            writer.writerows({key: row.get(key, "") for key in writer.fieldnames} for row in rows)
        print(f"[QUERY AUDIT] wrote {len(rows)} rows: {audit_path}")
    if args.prepare_only:
        return
    sentences = load_sentences_by_pmid(args.ptc_sents_jsonl)
    completed = load_completed_keys(args.out_jsonl) if args.resume else set()
    rows = [row for row in rows if (row["eid"], row["pmid"]) not in completed]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["pmid"]].append(row)

    device = resolve_device(args.device)
    query_tokenizer = AutoTokenizer.from_pretrained(args.query_model)
    article_tokenizer = AutoTokenizer.from_pretrained(args.article_model)
    query_model = AutoModel.from_pretrained(args.query_model).to(device).eval()
    article_model = AutoModel.from_pretrained(args.article_model).to(device).eval()
    mode = "a" if args.resume and os.path.exists(args.out_jsonl) else "w"
    written = 0
    with open(args.out_jsonl, mode, encoding="utf-8") as writer:
        for pmid, pmid_rows in tqdm(grouped.items(), desc="MedCPT retrieval by PMID"):
            windows = enumerate_windows(sentences.get(pmid, []), args.max_win_sents)
            if not windows:
                for row in pmid_rows:
                    writer.write(json.dumps({"eid": row["eid"], "pmid": pmid,
                        "mode": "medcpt_biencoder", "query": row["query"], "topk": [],
                        "note": "NO_CANDIDATE_WINDOWS"}, ensure_ascii=False) + "\n")
                    written += 1
                continue
            document_embeddings = encode(
                [window.text for window in windows], article_tokenizer, article_model,
                device, args.batch_size, args.article_max_length,
            )
            queries = [row["query"] or row["statement"] or row["gene"] or "[EMPTY QUERY]"
                       for row in pmid_rows]
            query_embeddings = encode(
                queries, query_tokenizer, query_model, device,
                args.batch_size, args.query_max_length,
            )
            scores = query_embeddings @ document_embeddings.T
            for row_index, row in enumerate(pmid_rows):
                writer.write(json.dumps({
                    "eid": row["eid"], "pmid": pmid, "mode": "medcpt_biencoder",
                    "query_model": args.query_model, "article_model": args.article_model,
                    "query": queries[row_index],
                    "topk": rank(scores[row_index], windows, args.topk),
                }, ensure_ascii=False) + "\n")
                written += 1
            writer.flush()
    print(f"[OK] wrote {written} records to {args.out_jsonl}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped; rerun with --resume.", file=sys.stderr)
        raise
