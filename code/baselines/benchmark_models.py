# -*- coding: utf-8 -*-
"""
baseline_retrieval_bm25_and_sentence_v2.py

Fair baselines for WinEvidence (candidate space aligned):
1) BM25-window baseline:
   - Enumerate all contiguous windows of length 1..max_win_sents (default 3) from ptc_sents.jsonl (stride=1)
   - Rank windows by BM25 per CIViC evidence item (restricted within its PMID)
   - Tie-break: shorter window preferred (fewer sentences), then earlier start

2) Sentence baseline:
   - Same as above but only window length = 1 (each sentence is a candidate)
   - Span is always [sid, sid]

Output JSONL (one line per evidence):
{
  "eid": "...",
  "pmid": "...",
  "mode": "bm25_window" | "sentence",
  "query": "...",
  "topk": [
     {"rank":1, "score":..., "text":"...", "span":[sid_start,sid_end], "n_sents":L, "window_scope":"ABSTRACT|FULLTEXT|UNKNOWN", "source":"window|sentence"},
     ...
  ]
}

Usage:
python baseline_retrieval_bm25_and_sentence_v2.py ^
  --gold_csv "civic_09052025_合表共9032条.csv" ^
  --ptc_sents_jsonl "ptc_sents.jsonl" ^
  --mode bm25_window --topk 5 --out_jsonl "baseline_bm25_window_top5.jsonl"

python baseline_retrieval_bm25_and_sentence_v2.py ^
  --gold_csv "civic_09052025_合表共9032条.csv" ^
  --ptc_sents_jsonl "ptc_sents.jsonl" ^
  --mode sentence --topk 5 --out_jsonl "baseline_sentence_top5.jsonl"
"""

import argparse, math, re
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
try:
    import ujson
except ImportError:
    import json as ujson


# -----------------------------
# Tokenization
# -----------------------------
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")  # simple & robust

def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return [t.lower() for t in _TOKEN_RE.findall(text)]


# -----------------------------
# BM25 (self-contained)
# -----------------------------
class BM25:
    def __init__(self, docs_tokens: List[List[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = docs_tokens
        self.N = len(docs_tokens)

        self.doc_lens = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_lens.mean()) if self.N > 0 else 0.0

        df = Counter()
        for d in docs_tokens:
            for w in set(d):
                df[w] += 1
        self.df = df

        self.idf = {}
        for w, n in df.items():
            self.idf[w] = math.log(1.0 + (self.N - n + 0.5) / (n + 0.5))

        self.tfs = [Counter(d) for d in docs_tokens]

    def score(self, query_tokens: List[str]) -> np.ndarray:
        if self.N == 0:
            return np.array([], dtype=np.float32)

        scores = np.zeros(self.N, dtype=np.float32)
        for i in range(self.N):
            dl = self.doc_lens[i]
            denom_norm = self.k1 * (1 - self.b + self.b * (dl / (self.avgdl + 1e-9)))
            tf = self.tfs[i]
            s = 0.0
            for w in query_tokens:
                if w not in tf:
                    continue
                idf = self.idf.get(w, 0.0)
                f = tf[w]
                s += idf * (f * (self.k1 + 1.0)) / (f + denom_norm)
            scores[i] = s
        return scores


# -----------------------------
# CIViC gold parsing
# -----------------------------
def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def load_civic_gold(gold_csv_path: str) -> pd.DataFrame:
    gold = pd.read_csv(gold_csv_path, dtype=str, keep_default_na=False)

    # EID
    if "EID" in gold.columns:
        gold["eid"] = gold["EID"].astype(str)
    elif "evidence_id" in gold.columns:
        gold["eid"] = gold["evidence_id"].astype(str)
    else:
        gold["eid"] = gold.iloc[:, 0].astype(str)

    # PMID
    pmid_col = find_col(gold, ["PMID", "PubMed ID", "pubmed_id", "pmid", "source", "Source"])
    if pmid_col is None:
        raise RuntimeError("Cannot find PMID/source column in gold_csv.")
    gold["pmid"] = gold[pmid_col].astype(str).str.strip()

    gene_col = find_col(gold, ["Gene", "gene"])
    var_col  = find_col(gold, ["Variant", "variant", "Variant Name", "variant_name"])
    dis_col  = find_col(gold, ["Disease", "disease"])
    th_col   = find_col(gold, ["Therapy", "therapy", "Drug", "drug"])
    st_col   = find_col(gold, ["Statement", "statement", "Evidence Statement"])

    gold["gene"] = gold[gene_col].astype(str) if gene_col else ""
    gold["variant"] = gold[var_col].astype(str) if var_col else ""
    gold["disease"] = gold[dis_col].astype(str) if dis_col else ""
    gold["therapy"] = gold[th_col].astype(str) if th_col else ""
    gold["statement"] = gold[st_col].astype(str) if st_col else ""

    return gold[["eid", "pmid", "gene", "variant", "disease", "therapy", "statement"]]

def build_query(row: dict) -> str:
    """
    Baseline query: simple & fair.
    Use structured fields; include statement truncated.
    """
    parts = []
    for k in ["gene", "variant", "disease", "therapy"]:
        v = (row.get(k) or "").strip()
        if v:
            parts.append(v)
    st = (row.get("statement") or "").strip()
    if st:
        parts.append(st[:400])
    return " ".join(parts).strip()


# -----------------------------
# Load ptc_sents.jsonl and enumerate 1..K sentence windows
# -----------------------------
SID_RE = re.compile(r"^p(\d+)_s(\d+)$")

def sid_sort_key(sid: str):
    m = SID_RE.match(str(sid))
    if not m:
        return (10**9, 10**9, str(sid))
    return (int(m.group(1)), int(m.group(2)))

@dataclass
class CandWin:
    sid_start: str
    sid_end: str
    n_sents: int
    text: str
    window_scope: str
    start_idx: int  # for tie-break (earlier is better)

def load_ptc_sents_by_pmid(ptc_sents_jsonl: str,
                           drop_empty: bool = True,
                           min_sent_len: int = 1) -> Dict[str, List[dict]]:
    """
    Return pmid -> list of {sid, text, scope} sorted by sid.
    """
    tmp: Dict[str, Dict[str, dict]] = defaultdict(dict)  # pmid -> sid -> rec
    with open(ptc_sents_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = ujson.loads(line)
            pmid = str(obj.get("pmid") or "").strip()
            sid = str(obj.get("sid") or "").strip()
            text = str(obj.get("text") or "")
            scope = str(obj.get("scope") or obj.get("window_scope") or "UNKNOWN").strip().upper()

            if not pmid or not sid:
                continue
            if drop_empty and (not text.strip()):
                continue
            if len(text.strip()) < min_sent_len:
                continue

            # keep first occurrence
            if sid not in tmp[pmid]:
                tmp[pmid][sid] = {"sid": sid, "text": text, "scope": scope or "UNKNOWN"}

    out: Dict[str, List[dict]] = {}
    for pmid, sid2rec in tmp.items():
        ordered = sorted(sid2rec.keys(), key=sid_sort_key)
        out[pmid] = [sid2rec[sid] for sid in ordered]
    return out

def decide_scope(scopes: List[str]) -> str:
    scopes_u = [s for s in scopes if s]
    if any(s == "FULLTEXT" for s in scopes_u):
        return "FULLTEXT"
    if any(s == "ABSTRACT" for s in scopes_u):
        return "ABSTRACT"
    return scopes_u[0] if scopes_u else "UNKNOWN"

def enumerate_windows_for_pmid(sent_recs: List[dict],
                               max_win_sents: int = 3) -> List[CandWin]:
    """
    Enumerate stride=1 contiguous windows of length 1..max_win_sents.
    """
    n = len(sent_recs)
    if n == 0:
        return []

    wins: List[CandWin] = []
    for i in range(n):
        for L in range(1, max_win_sents + 1):
            j = i + L - 1
            if j >= n:
                break
            segs = [sent_recs[k]["text"].strip() for k in range(i, j + 1) if sent_recs[k]["text"].strip()]
            if not segs:
                continue
            text_join = " ".join(segs)
            sid_start = sent_recs[i]["sid"]
            sid_end = sent_recs[j]["sid"]
            scope = decide_scope([sent_recs[k].get("scope", "UNKNOWN") for k in range(i, j + 1)])
            wins.append(CandWin(
                sid_start=sid_start,
                sid_end=sid_end,
                n_sents=L,
                text=text_join,
                window_scope=scope,
                start_idx=i
            ))
    return wins


# -----------------------------
# Retrieval (aligned candidate space)
# -----------------------------
def rank_candidates_bm25(cands: List[CandWin], query: str, topk: int) -> List[dict]:
    if not cands:
        return []

    docs_tokens = [tokenize(c.text) for c in cands]
    bm25 = BM25(docs_tokens=docs_tokens)
    qtok = tokenize(query)
    scores = bm25.score(qtok)
    if scores.size == 0:
        return []

    # Tie-break: score desc, then n_sents asc, then start_idx asc
    order = np.argsort(-scores)  # primary sort
    # We need stable custom sorting: build tuples and sort in python
    idxs = list(order.tolist())
    idxs.sort(key=lambda i: (-float(scores[i]), int(cands[i].n_sents), int(cands[i].start_idx)))

    out = []
    for rank, i in enumerate(idxs[:topk], start=1):
        out.append({
            "rank": rank,
            "score": float(scores[i]),
            "text": cands[i].text,
            "span": [cands[i].sid_start, cands[i].sid_end],
            "n_sents": int(cands[i].n_sents),
            "window_scope": cands[i].window_scope or "UNKNOWN",
        })
    return out


# -----------------------------
# main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold_csv", required=True)
    ap.add_argument("--ptc_sents_jsonl", required=True)

    ap.add_argument("--mode", choices=["bm25_window", "sentence"], required=True)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out_jsonl", required=True)

    ap.add_argument("--max_win_sents", type=int, default=3, help="window length upper bound for bm25_window mode")
    ap.add_argument("--min_sent_len", type=int, default=1, help="drop too-short sentence rows in ptc_sents")
    ap.add_argument("--limit", type=int, default=0, help="debug: only run first N evidence; 0=all")
    args = ap.parse_args()

    gold = load_civic_gold(args.gold_csv)
    by_pmid_sents = load_ptc_sents_by_pmid(args.ptc_sents_jsonl, drop_empty=True, min_sent_len=args.min_sent_len)

    n_total = len(gold)
    n_run = args.limit if args.limit and args.limit > 0 else n_total

    print(f"[LOAD] gold evidence: {n_total}")
    print(f"[LOAD] ptc_sents pmids: {len(by_pmid_sents)}")
    print(f"[RUN ] mode={args.mode} topk={args.topk} evidence_to_run={n_run} max_win_sents={args.max_win_sents}")

    miss_pmid = 0
    wrote = 0

    # Cache: pmid -> enumerated candidate windows (so we don't rebuild for each evidence)
    cand_cache: Dict[Tuple[str, str], List[CandWin]] = {}

    with open(args.out_jsonl, "w", encoding="utf-8") as wf:
        for _, row in gold.head(n_run).iterrows():
            eid = str(row["eid"])
            pmid = str(row["pmid"]).strip()
            q = build_query(row.to_dict())

            sents = by_pmid_sents.get(pmid, [])
            if not sents:
                miss_pmid += 1
                rec = {"eid": eid, "pmid": pmid, "mode": args.mode, "query": q, "topk": [], "note": "NO_SENTS_FOR_PMID"}
                wf.write(ujson.dumps(rec, ensure_ascii=False) + "\n")
                wrote += 1
                continue

            # Candidate space
            if args.mode == "sentence":
                cache_key = (pmid, "L1")
                if cache_key not in cand_cache:
                    cand_cache[cache_key] = enumerate_windows_for_pmid(sents, max_win_sents=1)
                cands = cand_cache[cache_key]
                topk = rank_candidates_bm25(cands, q, args.topk)
                for it in topk:
                    it["source"] = "sentence"
            else:
                cache_key = (pmid, f"L{args.max_win_sents}")
                if cache_key not in cand_cache:
                    cand_cache[cache_key] = enumerate_windows_for_pmid(sents, max_win_sents=args.max_win_sents)
                cands = cand_cache[cache_key]
                topk = rank_candidates_bm25(cands, q, args.topk)
                for it in topk:
                    it["source"] = "window"

            rec = {"eid": eid, "pmid": pmid, "mode": args.mode, "query": q, "topk": topk}
            wf.write(ujson.dumps(rec, ensure_ascii=False) + "\n")
            wrote += 1

    print(f"[OK] wrote: {wrote} -> {args.out_jsonl}")
    print(f"[STAT] evidence with missing PMID sentences: {miss_pmid}")


if __name__ == "__main__":
    main()
