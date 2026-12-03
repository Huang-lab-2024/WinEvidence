# -*- coding: utf-8 -*-
"""
ptc_sents.py
------------
将 PubTator / PubTator Central (PTC) BioC-XML 转成“真正句子级”的 JSONL：
- 每个 sentence 一行（sid = p{passage_idx}_s{sent_idx}）
- start/end 为文档级(global)字符偏移（BioC passage offset + 句内偏移）
- anns：落在该句范围内的 annotation（span 仍输出 global 偏移，便于一致性）
- rel_ids：把 relation 绑定到句子（两种形式都支持）：
    A) <relation><node refid="ann_id">...  —— 若该句包含对应 ann_id 则绑定
    B) <relation><infon key="role1/role2">Type|Identifier —— 若该句同时包含 role1 和 role2 实体则绑定

重点修复：
- 以前常见问题：一个 passage 直接输出一条 “pX_s1”，导致 text 超长（整段=一句）
- 现在：对每个 passage 文本强制分句；对超长段落会兜底切分，保证单句粒度

用法：
python ptc_sents.py --bioc_xml bioc.xml --out ptc_sents.jsonl
可选：
  --fulltext_only            仅保留有 PMCID 的全文文献
  --min_sent_len 1           过滤过短句（默认 1）
  --max_sent_len 600         过滤过长句（默认 600；超长会先尝试拆分/硬切）
  --drop_heading_len 25      丢弃类似 “Introduction/Methods” 的小标题噪声（默认 25）
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from xml.etree import ElementTree as ET

try:
    import ujson
except Exception:
    ujson = None


def jdump(obj):
    if ujson is not None:
        return ujson.dumps(obj, ensure_ascii=False)
    return json.dumps(obj, ensure_ascii=False)


# -------------------- Sentence splitting --------------------
# 1) strict: .!? + whitespace + (Upper|Digit|()
SPLIT_STRICT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9(])')

# very light abbreviation guard for loose split
ABBR = {
    "e.g.", "i.e.", "et al.", "fig.", "figs.", "dr.", "mr.", "ms.", "prof.",
    "vs.", "no.", "ref.", "inc.", "ltd.", "jun.", "jan.", "feb.", "mar.", "apr.",
    "aug.", "sep.", "sept.", "oct.", "nov.", "dec."
}


def split_sentences(text: str, hard_max: int = 600):
    """
    Return list[str] sentences.
    Guarantees: no empty strings; tries to avoid "whole paragraph as one sentence".
    """
    text = (text or "").strip()
    if not text:
        return []

    # strict split first
    parts = [p.strip() for p in SPLIT_STRICT.split(text) if p.strip()]

    # if still one huge part, do a loose split on ". " with abbreviation guard
    if (len(parts) <= 1) and (len(text) > hard_max):
        tmp = []
        buf = ""
        i = 0
        while i < len(text):
            ch = text[i]
            buf += ch
            # split on ". " only
            if ch == "." and i + 1 < len(text) and text[i + 1] == " ":
                tail = buf.strip().lower()
                if any(tail.endswith(a) for a in ABBR):
                    i += 1
                    continue
                tmp.append(buf.strip())
                buf = ""
            i += 1
        if buf.strip():
            tmp.append(buf.strip())
        parts = [p for p in tmp if p]

    # hard cut remaining long ones to keep sentence granularity (prefer whitespace)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= hard_max:
            out.append(p)
            continue

        start = 0
        while start < len(p):
            end = min(len(p), start + hard_max)
            if end < len(p):
                ws = p.rfind(" ", start, end)
                if ws > start + max(60, hard_max // 2):
                    end = ws
            chunk = p[start:end].strip()
            if chunk:
                out.append(chunk)
            start = end

    return out


def sent_local_spans(passage_text: str, sents: list):
    """
    Map each sentence string back to (local_start, local_end) in passage_text.
    Uses rolling find to be stable.
    """
    spans = []
    cursor = 0
    t = passage_text or ""
    for s in sents:
        if not s:
            continue
        pos = t.find(s, cursor)
        if pos < 0:
            # fallback: search from 0; if still not found, approximate at cursor
            pos = t.find(s)
            if pos < 0:
                pos = cursor
        st = pos
        ed = pos + len(s)
        spans.append((st, ed))
        cursor = ed
    return spans


# -------------------- BioC helpers --------------------
def extract_doc_ids(doc):
    """
    Returns dict with pmid/pmcid/scope/doc_key...
    scope:
      - FULLTEXT if has PMCID (article-id_pmc)
      - ABSTRACT otherwise
    """
    primary_id = (doc.findtext("./id") or "").strip()

    pmc_num = ""
    pmid = ""

    for inf in doc.findall(".//infon"):
        k = (inf.attrib.get("key") or "").strip().lower()
        v = (inf.text or "").strip()
        if k == "article-id_pmc" and v:
            pmc_num = v
        elif k == "article-id_pmid" and v:
            pmid = v

    pmcid = ""
    if pmc_num:
        pmcid = pmc_num if pmc_num.upper().startswith("PMC") else ("PMC" + pmc_num)
        scope = "FULLTEXT"
    else:
        scope = "ABSTRACT"

    if not pmid:
        # in abstract-only BioC, <id> is often PMID
        if primary_id and re.fullmatch(r"\d+", primary_id):
            pmid = primary_id

    doc_key = pmid or pmcid or primary_id
    doc_key_type = "PMID" if pmid else ("PMCID" if pmcid else "PTC_ID")

    return {
        "pmid": pmid,
        "pmcid": pmcid,
        "primary_id": primary_id,
        "scope": scope,
        "doc_key": doc_key,
        "doc_key_type": doc_key_type,
    }


def passage_text(passage):
    # BioC usually has one <text>, but be tolerant
    txt = passage.findtext("./text")
    if txt is not None:
        return txt
    parts = []
    for child in passage:
        if child.tag == "text" and child.text:
            parts.append(child.text)
    return "".join(parts)


def normalize_ann_offsets(p_off: int, p_txt_len: int, ann_off: int, ann_len: int):
    """
    BioC annotation offset could be:
    - passage-local (0..len(p_txt))
    - doc-global (>= passage offset)
    We robustly map to global.
    Returns (global_start, global_end)
    """
    if ann_off is None:
        return None

    # likely global: falls into [p_off, p_off + len]
    if p_off <= ann_off <= (p_off + p_txt_len):
        gs = ann_off
        ge = ann_off + max(0, ann_len)
        return gs, ge

    # likely local: falls into [0, len]
    if 0 <= ann_off <= p_txt_len:
        gs = p_off + ann_off
        ge = gs + max(0, ann_len)
        return gs, ge

    # fallback: treat as global
    gs = ann_off
    ge = ann_off + max(0, ann_len)
    return gs, ge


def load_passage_annotations(passage, p_off: int, p_txt: str):
    """
    Collect annotations under this passage.
    Returns list of dict: {id,type,identifier,text,span:[gs,ge]}
    """
    anns = []
    p_len = len(p_txt or "")
    for a in passage.findall("./annotation"):
        aid = (a.attrib.get("id") or "").strip()
        typ = (a.findtext("./infon[@key='type']") or "").strip()
        ident = (a.findtext("./infon[@key='identifier']") or "").strip()
        txt = (a.findtext("./text") or "").strip()

        loc = a.find("./location")
        if loc is None:
            locs = a.findall("./location")
            loc = locs[0] if locs else None
        if loc is None:
            continue

        try:
            off = int(loc.attrib.get("offset", "0"))
            ln = int(loc.attrib.get("length", "0"))
        except Exception:
            continue

        gspan = normalize_ann_offsets(p_off, p_len, off, ln)
        if not gspan:
            continue
        gs, ge = gspan
        anns.append({
            "id": aid,
            "type": typ,
            "identifier": ident,
            "text": txt,
            "span": [gs, ge],
        })
    return anns


def parse_relations(doc):
    """
    Return list relations with both styles:
      - nodes: [{"refid","role"}...]
      - roles: [{"type","identifier"}...]
    """
    rels = []
    for r in doc.findall("./relation"):
        rid = (r.attrib.get("id") or "").strip()
        rtype = (r.findtext("./infon[@key='type']") or "").strip()
        score = (r.findtext("./infon[@key='score']") or "").strip()

        roles = []
        for inf in r.findall("./infon"):
            k = (inf.attrib.get("key") or "").strip().lower()
            v = (inf.text or "").strip()
            if k.startswith("role") and v:
                if "|" in v:
                    t, ident = v.split("|", 1)
                    roles.append({"type": t.strip(), "identifier": ident.strip()})
                else:
                    # keep as-is if missing type
                    roles.append({"type": "", "identifier": v.strip()})

        nodes = []
        for nd in r.findall("./node"):
            nodes.append({
                "refid": (nd.attrib.get("refid") or "").strip(),
                "role": (nd.attrib.get("role") or "").strip(),
            })

        rels.append({
            "id": rid,
            "rtype": rtype,
            "score": score,
            "roles": roles,
            "nodes": nodes,
        })
    return rels


def overlap(span_a, span_b):
    # span: [s,e) or [s,e] (we treat as half-open; fine for overlap check)
    return not (span_a[1] <= span_b[0] or span_b[1] <= span_a[0])


def attach_rel_ids_to_sentence(sentence_anns, rels):
    """
    Attach rel_ids to a sentence based on:
      A) nodes: if any node.refid in sentence ann ids, and at least 2 nodes hit => attach
      B) roles: if sentence contains both (type,identifier) of first two roles => attach
    """
    ann_ids = set()
    type_id_set = set()
    for a in sentence_anns:
        if a.get("id"):
            ann_ids.add(a["id"])
        t = (a.get("type") or "").strip()
        i = (a.get("identifier") or "").strip()
        if t and i:
            type_id_set.add((t, i))

    out = set()
    for r in rels:
        rid = r.get("id") or ""
        if not rid:
            continue

        nodes = r.get("nodes") or []
        if nodes:
            hit = sum(1 for nd in nodes if (nd.get("refid") or "") in ann_ids)
            if hit >= 2:
                out.add(rid)
                continue

        roles = r.get("roles") or []
        if len(roles) >= 2:
            t1 = (roles[0].get("type") or "").strip()
            i1 = (roles[0].get("identifier") or "").strip()
            t2 = (roles[1].get("type") or "").strip()
            i2 = (roles[1].get("identifier") or "").strip()
            if t1 and i1 and t2 and i2:
                if ((t1, i1) in type_id_set) and ((t2, i2) in type_id_set):
                    out.add(rid)

    return sorted(out)


# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bioc_xml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fulltext_only", action="store_true",
                    help="only keep documents with PMCID (article-id_pmc)")
    ap.add_argument("--min_sent_len", type=int, default=1)
    ap.add_argument("--max_sent_len", type=int, default=600,
                    help="target maximum sentence length; longer text will be further split/hard-cut")
    ap.add_argument("--drop_heading_len", type=int, default=25,
                    help="drop very short heading-like lines with no anns and no rels")
    args = ap.parse_args()

    try:
        tree = ET.parse(args.bioc_xml)
    except ET.ParseError as e:
        print(f"[ERROR] XML parse error: {e}", file=sys.stderr)
        sys.exit(2)

    root = tree.getroot()

    n_doc = 0
    n_sent = 0
    n_drop = 0

    with open(args.out, "w", encoding="utf-8") as fout:
        for doc in root.findall("./document"):
            ids = extract_doc_ids(doc)
            if args.fulltext_only and not ids.get("pmcid"):
                continue

            pmid = ids.get("pmid") or ""
            pmcid = ids.get("pmcid") or ""
            scope = ids.get("scope") or "UNKNOWN"

            rels = parse_relations(doc)

            # passage loop
            passages = doc.findall("./passage")
            for p_idx, p in enumerate(passages, start=1):
                # passage offset
                try:
                    p_off = int(p.findtext("./offset") or "0")
                except Exception:
                    p_off = 0

                p_txt = passage_text(p) or ""
                if not p_txt.strip():
                    continue

                # split into true sentences
                sents = split_sentences(p_txt, hard_max=args.max_sent_len)
                if not sents:
                    continue
                spans = sent_local_spans(p_txt, sents)

                # collect anns for this passage once
                anns_all = load_passage_annotations(p, p_off, p_txt)

                for s_idx, ((ls, le), s_text) in enumerate(zip(spans, sents), start=1):
                    s_text = (s_text or "").strip()
                    if not s_text:
                        continue

                    # local -> global
                    gs = p_off + ls
                    ge = p_off + le
                    if ge < gs:
                        continue

                    # attach anns that overlap this sentence span (global)
                    s_span = [gs, ge]
                    s_anns = []
                    for a in anns_all:
                        if overlap(s_span, a["span"]):
                            s_anns.append(a)

                    rel_ids = attach_rel_ids_to_sentence(s_anns, rels)

                    # drop heading-like noise (e.g., "Introduction") if no signals
                    if (len(s_text) <= args.drop_heading_len) and (not s_anns) and (not rel_ids):
                        n_drop += 1
                        continue

                    if len(s_text) < args.min_sent_len:
                        n_drop += 1
                        continue

                    sid = f"p{p_idx}_s{s_idx}"
                    rec = {
                        "pmid": pmid,
                        "pmcid": pmcid,
                        "scope": scope,      # "FULLTEXT" / "ABSTRACT"
                        "sid": sid,
                        "start": gs,
                        "end": ge,
                        "text": s_text,
                        "anns": s_anns,      # spans are global
                        "rel_ids": rel_ids,
                    }
                    fout.write(jdump(rec) + "\n")
                    n_sent += 1

            n_doc += 1

    print(f"[OK] docs:{n_doc} sents:{n_sent} dropped:{n_drop} -> {args.out}")


if __name__ == "__main__":
    main()
