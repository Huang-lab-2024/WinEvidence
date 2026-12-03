# -*- coding: utf-8 -*-
"""
eval_rank.py  (sentence-level IoU, single gold window per EID)

Supports:
- pred_format=_link:
    one line per eid, with ranked_windows = [{pmid, window_span, ...}, ...]
- pred_format=baseline:
    one line per (eid, pmid), with topk = [{rank, span, pmid, ...}, ...]

Gold:
- one row per (eid, pmid), with curated window text (1~3 sentences)

This script:
1) uses ptc_sents.jsonl to build per-PMID ordered sid list and sid->index map
2) maps gold curated text -> gold_span by searching within that PMID sentences (1..max_gold_win)
3) evaluates ranked predictions via sentence-IoU, reports hit@1, hit@K, MRR
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Dict, List, Tuple, Optional

import pandas as pd

# ---------------------------
# sid sort
# ---------------------------
SID_RE = re.compile(r"^p(\d+)_s(\d+)$")

def sid_sort_key(sid: str):
    m = SID_RE.match(str(sid))
    if not m:
        return (10**9, 10**9, str(sid))
    return (int(m.group(1)), int(m.group(2)))

# ---------------------------
# text normalization + similarity
# ---------------------------
WS_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^a-z0-9]+")

def norm_text(s: str) -> str:
    s = (s or "").lower()
    s = s.replace("–", "-").replace("—", "-")
    s = WS_RE.sub(" ", s).strip()
    s2 = PUNCT_RE.sub(" ", s)
    s2 = WS_RE.sub(" ", s2).strip()
    return s2

def seq_ratio(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()

def jaccard_tokens(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    A = set(a.split())
    B = set(b.split())
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)

# ---------------------------
# Load PTC sentences -> per PMID ordered sid list
# ---------------------------
def load_ptc_sents_index(ptc_sents_jsonl_path: str):
    """
    Build:
      sid_list_by_pmid: {pmid: [sid,...] ordered}
      sid2idx_by_pmid:  {pmid: {sid: idx}}
      sent_text_by_pmid:{pmid: [text,...]} (same order)
    """
    sid2txt_by_pmid = defaultdict(dict)  # pmid -> {sid: text}

    with open(ptc_sents_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            pmid = str(obj.get("pmid") or "").strip()
            sid  = str(obj.get("sid") or "").strip()
            txt  = str(obj.get("text") or "")

            # drop empty sentences
            if not pmid or not sid or not txt.strip():
                continue

            # keep first
            if sid not in sid2txt_by_pmid[pmid]:
                sid2txt_by_pmid[pmid][sid] = txt

    sid_list_by_pmid = {}
    sid2idx_by_pmid = {}
    sent_text_by_pmid = {}

    for pmid, sid2txt in sid2txt_by_pmid.items():
        sids = sorted(list(sid2txt.keys()), key=sid_sort_key)
        sid_list_by_pmid[pmid] = sids
        sid2idx_by_pmid[pmid] = {sid: i for i, sid in enumerate(sids)}
        sent_text_by_pmid[pmid] = [sid2txt[sid] for sid in sids]

    return sid_list_by_pmid, sid2idx_by_pmid, sent_text_by_pmid

# ---------------------------
# Map gold window text -> best span (sid_start, sid_end)
# ---------------------------
def find_best_gold_span(
    pmid: str,
    gold_text: str,
    sent_texts: List[str],
    sid_list: List[str],
    max_win: int = 3,
    min_ratio: float = 0.50,
    min_jaccard: float = 0.25,
):
    """
    Find best matching contiguous span of length 1..max_win within this PMID.
    Returns (sid_start, sid_end, best_score, debug_dict) or (None,...)
    """
    gt = norm_text(gold_text)
    if not gt:
        return None, None, 0.0, {"reason": "empty_gold_text"}

    n = len(sent_texts)
    if n == 0:
        return None, None, 0.0, {"reason": "no_sents_for_pmid"}

    sent_norm = [norm_text(t) for t in sent_texts]

    best = None  # (score, i, j, why)
    for L in range(1, max_win + 1):
        for i in range(0, n - L + 1):
            j = i + L - 1
            joined = " ".join(sent_norm[i:j+1]).strip()
            if not joined:
                continue

            sub = 1.0 if (gt in joined or joined in gt) else 0.0
            r = seq_ratio(gt, joined)
            jac = jaccard_tokens(gt, joined)

            score = max(sub, 0.7 * r + 0.3 * jac)

            if best is None or score > best[0] + 1e-9:
                best = (score, i, j, {"sub": sub, "ratio": r, "jaccard": jac, "len": L})
            elif best is not None and abs(score - best[0]) <= 1e-9:
                # tie-breaker: shorter span preferred
                if L < best[3].get("len", 999):
                    best = (score, i, j, {"sub": sub, "ratio": r, "jaccard": jac, "len": L})

    if best is None:
        return None, None, 0.0, {"reason": "no_candidate"}

    score, i, j, why = best
    ok = (why["sub"] >= 1.0) or (why["ratio"] >= min_ratio) or (why["jaccard"] >= min_jaccard)
    if not ok:
        return None, None, float(score), {"reason": "below_threshold", **why}

    return sid_list[i], sid_list[j], float(score), {"reason": "ok", **why}

# ---------------------------
# Sentence-level IoU
# ---------------------------
def span_to_idxset(pmid: str, span, sid2idx_by_pmid):
    if not span or len(span) != 2:
        return set()
    a, b = span[0], span[1]
    m = sid2idx_by_pmid.get(pmid)
    if not m:
        return set()
    if a not in m or b not in m:
        return set()
    i, j = m[a], m[b]
    if i > j:
        i, j = j, i
    return set(range(i, j + 1))

def iou_sentence(pmid: str, pred_span, gold_span, sid2idx_by_pmid):
    A = span_to_idxset(pmid, pred_span, sid2idx_by_pmid)
    B = span_to_idxset(pmid, gold_span, sid2idx_by_pmid)
    if not A or not B:
        return 0.0
    inter = len(A & B)
    uni = len(A | B)
    return inter / uni if uni else 0.0

# ---------------------------
# Load predictions
# ---------------------------
def load_pred_civic(pred_jsonl_path: str) -> Dict[str, dict]:
    """
    civic_link_rank output:
      {eid, ranked_windows:[{pmid, window_span, ...}, ...]}
    """
    preds = {}
    with open(pred_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            eid = str(obj.get("eid") or "").strip()
            if not eid:
                continue
            preds[eid] = obj
    return preds

def load_pred_baseline(pred_jsonl_path: str) -> Dict[Tuple[str,str], List[dict]]:
    """
    baseline output (BM25 or sentence):
      {"eid":"EID1","pmid":"16081687","mode":"...","topk":[{rank, span, window_scope,...}, ...]}
    """
    preds = {}
    with open(pred_jsonl_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception as e:
                raise RuntimeError(f"[ERR] JSON parse failed at line {line_no}: {e}")

            eid = str(obj.get("eid") or "").strip()
            pmid = str(obj.get("pmid") or "").strip()
            topk = obj.get("topk") or []
            if not eid or not pmid:
                continue

            # normalize windows
            wins = []
            for w in topk:
                sp = w.get("span")
                if sp and isinstance(sp, list) and len(sp) == 2:
                    wins.append({
                        "pmid": pmid,              # baseline line-level pmid
                        "window_span": sp,
                        "rank": int(w.get("rank", 10**9)),
                        "score": w.get("score", None),
                        "window_scope": w.get("window_scope", ""),
                        "text": w.get("text", ""),
                        "source": w.get("source", "")
                    })
            wins.sort(key=lambda x: x["rank"])
            preds[(eid, pmid)] = wins

    return preds

# ---------------------------
# Column auto-detection for gold CSV
# ---------------------------
def detect_col(cols, candidates):
    cols_l = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_l:
            return cols_l[cand.lower()]
    return None

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold_csv", required=True)
    ap.add_argument("--pred_jsonl", required=True)
    ap.add_argument("--pred_format", choices=["civic_link", "baseline"], default="civic_link")

    ap.add_argument("--ptc_sents_jsonl", required=True)

    ap.add_argument("--top_k", type=int, default=5)
    ap.add_argument("--iou_thres", type=float, default=0.5)

    ap.add_argument("--eid_col", default="")
    ap.add_argument("--pmid_col", default="")
    ap.add_argument("--gold_text_col", default="")

    ap.add_argument("--max_gold_win", type=int, default=3)
    ap.add_argument("--min_ratio", type=float, default=0.50)
    ap.add_argument("--min_jaccard", type=float, default=0.25)

    ap.add_argument("--out_detail", default="")
    args = ap.parse_args()

    print("[INFO] loading ptc_sents index ...", file=sys.stderr)
    sid_list_by_pmid, sid2idx_by_pmid, sent_text_by_pmid = load_ptc_sents_index(args.ptc_sents_jsonl)

    print("[INFO] loading preds ...", file=sys.stderr)
    if args.pred_format == "civic_link":
        pred_civic = load_pred_civic(args.pred_jsonl)
        pred_base = None
    else:
        pred_base = load_pred_baseline(args.pred_jsonl)
        pred_civic = None

    print("[INFO] loading gold ...", file=sys.stderr)
    gold = pd.read_csv(args.gold_csv, dtype=str, keep_default_na=False)

    cols = list(gold.columns)
    eid_col = args.eid_col or detect_col(cols, ["eid", "evidence_id", "EID", "id"])
    pmid_col = args.pmid_col or detect_col(cols, ["pmid", "pmid_gold", "PubMed ID", "source"])
    txt_col = args.gold_text_col or detect_col(cols, [
        "gold_text", "gold_window", "window_text", "annotated_text", "selected_text",
        "curated_text", "text_window", "sentence_text", "span_text"
    ])

    if not eid_col:
        raise RuntimeError("Cannot find EID column in gold CSV. Please pass --eid_col.")
    if not pmid_col:
        raise RuntimeError("Cannot find PMID column in gold CSV. Please pass --pmid_col.")
    if not txt_col:
        raise RuntimeError("Cannot find gold window text column in gold CSV. Please pass --gold_text_col.")

    evaluated = 0
    no_pred = 0
    no_gold_span = 0
    hit1 = 0
    hitk = 0
    mrr_sum = 0.0
    detail_rows = []

    for _, row in gold.iterrows():
        eid = str(row.get(eid_col) or "").strip()
        pmid = str(row.get(pmid_col) or "").strip()
        gtxt = str(row.get(txt_col) or "")

        if not eid or not pmid:
            continue

        # map gold text -> gold span
        sent_texts = sent_text_by_pmid.get(pmid, [])
        sid_list = sid_list_by_pmid.get(pmid, [])

        gs, ge, gscore, gdbg = find_best_gold_span(
            pmid=pmid,
            gold_text=gtxt,
            sent_texts=sent_texts,
            sid_list=sid_list,
            max_win=args.max_gold_win,
            min_ratio=args.min_ratio,
            min_jaccard=args.min_jaccard
        )

        if not gs or not ge:
            no_gold_span += 1
            detail_rows.append({
                "eid": eid,
                "pmid": pmid,
                "status": "no_gold_span",
                "gold_match_score": gscore,
                "gold_debug": json.dumps(gdbg, ensure_ascii=False),
            })
            continue

        gold_span = [gs, ge]

        # get predictions (important: pmid filtering for civic)
        ranked = []
        if args.pred_format == "civic_link":
            pobj = pred_civic.get(eid) if pred_civic else None
            ranked_all = (pobj.get("ranked_windows") if pobj else None) or []
            ranked = [w for w in ranked_all if str(w.get("pmid") or "").strip() == pmid]
            ranked = ranked[: max(1, args.top_k)]
        else:
            ranked = (pred_base.get((eid, pmid)) if pred_base else None) or []
            ranked = ranked[: max(1, args.top_k)]

        evaluated += 1

        if not ranked:
            no_pred += 1
            detail_rows.append({
                "eid": eid,
                "pmid": pmid,
                "status": "no_prediction",
                "gold_span": json.dumps(gold_span),
                "gold_match_score": gscore,
                "gold_debug": json.dumps(gdbg, ensure_ascii=False),
            })
            continue

        first_match_rank = None
        best_iou = 0.0
        best_pred_span = None

        for i, w in enumerate(ranked, start=1):
            pspan = w.get("window_span") or w.get("span")
            if not pspan or len(pspan) != 2:
                continue
            iou = iou_sentence(pmid, pspan, gold_span, sid2idx_by_pmid)
            if iou > best_iou:
                best_iou = iou
                best_pred_span = pspan
            if iou >= args.iou_thres and first_match_rank is None:
                first_match_rank = i

        if first_match_rank is not None:
            hitk += 1
            mrr_sum += 1.0 / float(first_match_rank)
            if first_match_rank == 1:
                hit1 += 1
            status = f"match@{first_match_rank}"
        else:
            status = "miss"

        detail_rows.append({
            "eid": eid,
            "pmid": pmid,
            "status": status,
            "gold_span": json.dumps(gold_span),
            "gold_match_score": gscore,
            "gold_debug": json.dumps(gdbg, ensure_ascii=False),
            "best_iou": round(best_iou, 4),
            "best_pred_span": json.dumps(best_pred_span) if best_pred_span else "",
            "first_match_rank": int(first_match_rank) if first_match_rank else "",
        })

    print("\n========== Eval (sentence-IoU >= %.2f) ==========" % args.iou_thres)
    print("Evaluated:", evaluated)
    print("No prediction:", no_pred)
    print("No gold span:", no_gold_span)
    if evaluated > 0:
        print("hit@1: %.3f" % (hit1 / evaluated))
        print("hit@%d: %.3f" % (args.top_k, hitk / evaluated))
        print("MRR:  %.3f" % (mrr_sum / evaluated))
    else:
        print("hit@1: n/a")
        print("hit@K: n/a")
        print("MRR:  n/a")

    if args.out_detail:
        pd.DataFrame(detail_rows).to_csv(args.out_detail, index=False, encoding="utf-8-sig")
        print("[OK] wrote detail ->", args.out_detail)

if __name__ == "__main__":
    main()
