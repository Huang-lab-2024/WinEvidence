# -*- coding: utf-8 -*-
"""
baseline_dense_biomedical_retrieval.py

pip install -U sentence-transformers pandas numpy tqdm
代码：
python baseline_dense_biomedical_retrieval.py `
  --civic_csv "E:/E-深技大/科研/2025-summer/肿瘤关系推理/data/civic_09052025_合表共9032条.csv" `
  --ptc_sents_jsonl "E:/E-深技大/科研/2025-summer/肿瘤关系推理/data/datatest/ptc_biocxml_3183_sents_include_rel_id_full_article_scope_新切分_01092026.jsonl" `
  --out_jsonl "E:/E-深技大/科研/2025-summer/肿瘤关系推理/data/评测/baseline_dense_pubmedbert_top5.jsonl" `
  --model_name "pritamdeka/S-PubMedBert-MS-MARCO" `
  --device auto `
  --batch_size 32 `
  --topk 5 `
  --max_win_sents 3 `
  --max_seq_length 512 `
  --resume

Zero-shot biomedical dense-retrieval baseline for WinEvidence.

For each CIViC evidence item:
1. Build the same query used by the BM25 baseline:
   Gene + Variant + Disease + Therapy + Statement
2. Restrict retrieval to the evidence item's PMID.
3. Enumerate all contiguous 1-3 sentence windows (stride=1).
4. Encode the query and windows with a pretrained biomedical
   SentenceTransformer model, without task-specific fine-tuning.
5. Rank windows by cosine similarity.
6. Write the same JSONL structure used by eval_rank_句子数级.py
   with --pred_format baseline.

Default model:
  pritamdeka/S-PubMedBert-MS-MARCO

Alternative:
  NeuML/pubmedbert-base-embeddings
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def clean_text(value) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).replace("\u00a0", " ")).strip()


def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    exact = {str(c): c for c in df.columns}
    lower = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name in exact:
            return exact[name]
        key = name.strip().lower()
        if key in lower:
            return lower[key]
    return None


def resolve_device(requested: str) -> str:
    requested = requested.strip().lower()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_query(row: dict, max_statement_chars: int = 400) -> str:
    parts = []
    for field in ("gene", "variant", "disease", "therapy"):
        value = clean_text(row.get(field, ""))
        if value:
            parts.append(value)
    statement = clean_text(row.get("statement", ""))
    if statement:
        parts.append(statement[:max_statement_chars])
    return " ".join(parts).strip()


def load_civic_queries(civic_csv: str) -> List[dict]:
    df = pd.read_csv(civic_csv, dtype=str, keep_default_na=False)

    # Prefer the canonical publication fields when both canonical and derived
    # lower-case columns coexist in a gold-ready file.  In particular, the
    # derived ``therapy`` column can be empty while ``Therapy`` is populated.
    eid_col = find_col(df, ["EID", "eid", "evidence_id", "Evidence ID"])
    pmid_col = find_col(df, ["PMID", "pmid", "PubMed ID", "pubmed_id", "source", "Source"])

    if eid_col is None:
        eid_col = df.columns[0]
    if pmid_col is None:
        raise RuntimeError(
            "Cannot find a PMID/source column in CIViC CSV.\n"
            f"Available columns: {list(df.columns)}"
        )

    gene_col = find_col(df, ["Gene", "gene"])
    variant_col = find_col(df, ["Variant", "variant", "Variant Name", "variant_name"])
    disease_col = find_col(df, ["Disease", "disease"])
    therapy_col = find_col(df, ["Therapy", "therapy", "Drug", "drug"])
    statement_col = find_col(df, ["Statement", "statement", "Evidence Statement", "evidence_statement"])

    rows = []
    seen_keys = set()
    for _, row in df.iterrows():
        eid = clean_text(row.get(eid_col, ""))
        pmid = clean_text(row.get(pmid_col, ""))
        if not eid or not pmid:
            continue

        key = (eid, pmid)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        rec = {
            "eid": eid,
            "pmid": pmid,
            "gene": clean_text(row.get(gene_col, "")) if gene_col else "",
            "variant": clean_text(row.get(variant_col, "")) if variant_col else "",
            "disease": clean_text(row.get(disease_col, "")) if disease_col else "",
            "therapy": clean_text(row.get(therapy_col, "")) if therapy_col else "",
            "statement": clean_text(row.get(statement_col, "")) if statement_col else "",
        }
        rec["query"] = build_query(rec)
        rows.append(rec)

    print("[CIVIC] columns:")
    print("  eid       =", eid_col)
    print("  pmid      =", pmid_col)
    print("  gene      =", gene_col)
    print("  variant   =", variant_col)
    print("  disease   =", disease_col)
    print("  therapy   =", therapy_col)
    print("  statement =", statement_col)
    print(f"[CIVIC] unique evidence-document pairs: {len(rows)}")
    return rows


SID_RE = re.compile(r"^p(\d+)_s(\d+)$")


def sid_sort_key(sid: str):
    match = SID_RE.match(clean_text(sid))
    if not match:
        return 10**9, 10**9, clean_text(sid)
    return int(match.group(1)), int(match.group(2)), clean_text(sid)


def load_sentences_by_pmid(ptc_sents_jsonl: str, min_sent_len: int = 1) -> Dict[str, List[dict]]:
    temporary = defaultdict(dict)
    with open(ptc_sents_jsonl, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at line {line_number}: {exc}") from exc

            pmid = clean_text(obj.get("pmid", ""))
            sid = clean_text(obj.get("sid", ""))
            text = clean_text(obj.get("text", ""))
            scope = clean_text(obj.get("scope") or obj.get("window_scope") or "UNKNOWN").upper()

            if not pmid or not sid or not text:
                continue
            if len(text) < min_sent_len:
                continue
            if sid not in temporary[pmid]:
                temporary[pmid][sid] = {"sid": sid, "text": text, "scope": scope or "UNKNOWN"}

    output = {}
    for pmid, sid_to_record in temporary.items():
        ordered_sids = sorted(sid_to_record, key=sid_sort_key)
        output[pmid] = [sid_to_record[sid] for sid in ordered_sids]

    print(f"[PTC] PMIDs with sentences: {len(output)}")
    return output


def merge_scope(scopes: List[str]) -> str:
    normalized = [clean_text(x).upper() for x in scopes if clean_text(x)]
    if any(x == "FULLTEXT" for x in normalized):
        return "FULLTEXT"
    if any(x == "ABSTRACT" for x in normalized):
        return "ABSTRACT"
    return normalized[0] if normalized else "UNKNOWN"


@dataclass(frozen=True)
class CandidateWindow:
    sid_start: str
    sid_end: str
    n_sents: int
    text: str
    window_scope: str
    start_idx: int


def enumerate_windows(sentence_records: List[dict], max_win_sents: int = 3) -> List[CandidateWindow]:
    windows = []
    n_sentences = len(sentence_records)

    for start in range(n_sentences):
        for length in range(1, max_win_sents + 1):
            end = start + length - 1
            if end >= n_sentences:
                break

            selected = sentence_records[start:end + 1]
            text = " ".join(
                clean_text(item.get("text", ""))
                for item in selected
                if clean_text(item.get("text", ""))
            )
            if not text:
                continue

            windows.append(
                CandidateWindow(
                    sid_start=selected[0]["sid"],
                    sid_end=selected[-1]["sid"],
                    n_sents=length,
                    text=text,
                    window_scope=merge_scope([item.get("scope", "UNKNOWN") for item in selected]),
                    start_idx=start,
                )
            )
    return windows


def encode_documents(model: SentenceTransformer, texts: List[str], batch_size: int) -> np.ndarray:
    common = dict(
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if hasattr(model, "encode_document"):
        embeddings = model.encode_document(texts, **common)
    else:
        embeddings = model.encode(texts, **common)
    return np.asarray(embeddings, dtype=np.float32)


def encode_queries(model: SentenceTransformer, texts: List[str], batch_size: int) -> np.ndarray:
    common = dict(
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    if hasattr(model, "encode_query"):
        embeddings = model.encode_query(texts, **common)
    else:
        embeddings = model.encode(texts, **common)
    return np.asarray(embeddings, dtype=np.float32)


def rank_one_query(scores: np.ndarray, windows: List[CandidateWindow], topk: int) -> List[dict]:
    indices = list(range(len(windows)))
    indices.sort(
        key=lambda i: (
            -float(scores[i]),
            int(windows[i].n_sents),
            int(windows[i].start_idx),
        )
    )

    output = []
    for rank, index in enumerate(indices[:topk], 1):
        window = windows[index]
        output.append(
            {
                "rank": rank,
                "score": float(scores[index]),
                "text": window.text,
                "span": [window.sid_start, window.sid_end],
                "n_sents": int(window.n_sents),
                "window_scope": window.window_scope,
                "source": "dense_biomedical",
            }
        )
    return output


def load_completed_keys(out_jsonl: str) -> set:
    completed = set()
    if not os.path.exists(out_jsonl):
        return completed

    with open(out_jsonl, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            eid = clean_text(obj.get("eid", ""))
            pmid = clean_text(obj.get("pmid", ""))
            if eid and pmid:
                completed.add((eid, pmid))
    return completed


def main():
    # Keep this dependency local so MedCPT can reuse the data/candidate helpers
    # without requiring sentence-transformers.
    from sentence_transformers import SentenceTransformer
    parser = argparse.ArgumentParser()
    parser.add_argument("--civic_csv", required=True)
    parser.add_argument("--ptc_sents_jsonl", required=True)
    parser.add_argument("--out_jsonl", required=True)

    parser.add_argument(
        "--model_name",
        default="pritamdeka/S-PubMedBert-MS-MARCO",
        help="Alternative: NeuML/pubmedbert-base-embeddings",
    )
    parser.add_argument("--device", default="auto", help="auto, cuda, cuda:0, cpu or mps")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--max_win_sents", type=int, default=3)
    parser.add_argument("--min_sent_len", type=int, default=1)
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Debug: first N evidence rows; 0=all")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.topk <= 0:
        raise ValueError("--topk must be positive")
    if args.max_win_sents <= 0:
        raise ValueError("--max_win_sents must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")

    evidence_rows = load_civic_queries(args.civic_csv)
    if args.limit > 0:
        evidence_rows = evidence_rows[:args.limit]

    sentences_by_pmid = load_sentences_by_pmid(args.ptc_sents_jsonl, args.min_sent_len)

    completed_keys = set()
    file_mode = "w"
    if args.resume:
        completed_keys = load_completed_keys(args.out_jsonl)
        file_mode = "a" if os.path.exists(args.out_jsonl) else "w"
        print(f"[RESUME] completed evidence-document pairs: {len(completed_keys)}")

    remaining_rows = [
        row for row in evidence_rows
        if (row["eid"], row["pmid"]) not in completed_keys
    ]

    grouped_rows = defaultdict(list)
    for row in remaining_rows:
        grouped_rows[row["pmid"]].append(row)

    device = resolve_device(args.device)
    print(f"[MODEL] loading: {args.model_name}")
    print(f"[MODEL] device:  {device}")

    model = SentenceTransformer(args.model_name, device=device)
    if args.max_seq_length > 0:
        model.max_seq_length = args.max_seq_length

    print(f"[MODEL] max_seq_length: {model.max_seq_length}")
    print(f"[RUN] evidence rows remaining: {len(remaining_rows)}")
    print(f"[RUN] PMIDs remaining: {len(grouped_rows)}")

    written = 0
    missing_pmids = 0
    empty_queries = 0
    total_candidates = 0

    with open(args.out_jsonl, file_mode, encoding="utf-8") as writer:
        iterator = tqdm(grouped_rows.items(), total=len(grouped_rows), desc="Dense retrieval by PMID")

        for pmid, rows in iterator:
            sentence_records = sentences_by_pmid.get(pmid, [])

            if not sentence_records:
                missing_pmids += len(rows)
                for row in rows:
                    record = {
                        "eid": row["eid"],
                        "pmid": pmid,
                        "mode": "dense_biomedical",
                        "model_name": args.model_name,
                        "query": row["query"],
                        "topk": [],
                        "note": "NO_SENTS_FOR_PMID",
                    }
                    writer.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                writer.flush()
                continue

            windows = enumerate_windows(sentence_records, args.max_win_sents)
            if not windows:
                for row in rows:
                    record = {
                        "eid": row["eid"],
                        "pmid": pmid,
                        "mode": "dense_biomedical",
                        "model_name": args.model_name,
                        "query": row["query"],
                        "topk": [],
                        "note": "NO_CANDIDATE_WINDOWS",
                    }
                    writer.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                writer.flush()
                continue

            total_candidates += len(windows)
            document_embeddings = encode_documents(
                model,
                [window.text for window in windows],
                args.batch_size,
            )

            queries = []
            for row in rows:
                query = row["query"]
                if not query:
                    query = row["statement"] or row["gene"] or "[EMPTY QUERY]"
                    empty_queries += 1
                queries.append(query)

            query_embeddings = encode_queries(model, queries, args.batch_size)
            similarity_matrix = query_embeddings @ document_embeddings.T

            for row_index, row in enumerate(rows):
                topk = rank_one_query(
                    similarity_matrix[row_index],
                    windows,
                    args.topk,
                )
                record = {
                    "eid": row["eid"],
                    "pmid": pmid,
                    "mode": "dense_biomedical",
                    "model_name": args.model_name,
                    "query": queries[row_index],
                    "topk": topk,
                }
                writer.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
            writer.flush()

    print("\n[OK]")
    print(f"  wrote records:             {written}")
    print(f"  evidence without PTC text: {missing_pmids}")
    print(f"  empty queries repaired:    {empty_queries}")
    print(f"  candidate windows encoded: {total_candidates}")
    print(f"  output:                    {args.out_jsonl}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[STOPPED] Re-run with --resume to continue.", file=sys.stderr)
        raise
