# -*- coding: utf-8 -*-
"""
link_entity_new_pubtator_v2.py
----------------------------------
增强版 PubTator 实体对齐脚本（在 v1 基础上“加法”增强）
新增功能：
1) 基因邻域事件型变异识别（amplification / deletion / expression / loss / frameshift / methylation / mutation）
2) 基因融合识别（GeneA::GeneB / GeneA-GeneB / GeneA/GeneB / GeneA\GeneB）
保持原有 PubTator / AC / 正则 / ClinVar alias / 多进程逻辑不变
"""

import os, sys, argparse, json
try:
    import ujson
except ImportError:
    ujson = json
from collections import defaultdict
import regex as re

# -------------------- 依赖：优先 aho，回退 flash --------------------
USE_AHO = False
USE_FLASH = False
try:
    import ahocorasick  # type: ignore
    USE_AHO = True
except Exception:
    try:
        from flashtext import KeywordProcessor  # type: ignore
        USE_FLASH = True
    except Exception:
        pass

try:
    import multiprocessing as mp
except Exception:
    mp = None

# -------------------- 全局配置/容器 --------------------
G_CFG = {
    "MIN_ALIAS_LEN": 3,
    "SHORT_STOP": {"in","on","as","an","or","and","to","of","at","by","is","it"},
    "USE_RAS": True,
    "WITH_DRUG": True,
    "USE_VAR_ALIAS": True,
    # 新增：邻域窗口（字符数）
    "KEYWORD_WINDOW": 60,
}
G_AUTOMATA = {
    "gene": None,
    "disease": None,
    "drug_name": None,
    "drug_class": None,
    "var_alias": None,
}
G_REGEX = {}
G_META = {
    "gene_alias": {},
    "disease_alias": {},
    "drug_regex": [],
}

AMBIG_GENE_WORDS = {
    # 极易与英文常用词冲突的短 alias（小写形态）
    "was","met","kit","map","act","gas","not","are","her","his","one","two","red","cat","set","gap","rag","fat",
    "max","min","sum","per","nor","and","or","in","on","as","at","by","for","of","to","it","is"
}

# -------------------- I/O & 规范化 --------------------
def load_json_any(path):
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip()
    try:
        return ujson.loads(txt)
    except Exception:
        return json.loads(txt)

def normalize_space(s: str) -> str:
    if not s: return ""
    s = s.replace("–","-").replace("—","-")
    s = re.sub(r"\s+", " ", s.strip())
    return s

def _norm_simple(s: str) -> str:
    return normalize_space((s or "").lower())

# -------------------- RAS 规范化（H-ras -> HRAS 等） --------------------
RAS_FIX_RE = re.compile(r"(?i)\b([HKN])[-\s]?ras\b")
def ras_norm(txt: str) -> str:
    return RAS_FIX_RE.sub(lambda m: (m.group(1) + "RAS"), txt)

# -------------------- 词典加载 --------------------
def load_gene_alias(p):
    """alias(lower) -> {gene:'JAK2', hgnc_id:'HGNC:...'}"""
    m = load_json_any(p)
    return {k.lower(): v for k, v in m.items()}

def load_disease_alias(p):
    """alias(lower) -> {name:'primary myelofibrosis', id:'MONDO:...'}"""
    m = load_json_any(p)
    return {k.lower(): v for k, v in m.items()}

# ---------- ClinVar 别名：展开 + 规范化，适配 AC/Flash ----------
AA3_MAP = {
 "ala":"A","arg":"R","asn":"N","asp":"D","cys":"C","gln":"Q","glu":"E","gly":"G",
 "his":"H","ile":"I","leu":"L","lys":"K","met":"M","phe":"F","pro":"P","ser":"S",
 "thr":"T","trp":"W","tyr":"Y","val":"V","ter":"*","stop":"*"
}
def _aa3_to_aa1(tok: str) -> str:
    t = (tok or "").strip().lower()
    return AA3_MAP.get(t[:3], "")

def variant_key(v: str) -> str:
    """
    统一到大写、便于比对的“主键”：
      - p. 前缀标准化；三字母 -> 一字母；类别型（EXON_DEL/AMPLIFICATION/…）规范。
      - 裸位点 V617F -> P.V617F
    """
    if not v: return ""
    s = (v or "").strip().replace("–","-").replace("—","-")
    s = re.sub(r"\s+"," ", s)

    # 类别型标准化（原有 + 轻度扩展）
    s = re.sub(r"(?i)\bexon\s*([0-9]{1,3})\s*(?:deletion|del)\b", r"EXON_DEL \1", s)
    s = re.sub(r"(?i)\b(copy(?: |-)?number gain|amp(?:lification)?|overexpression)\b", "AMPLIFICATION", s)
    # 新增：keyword 族（保持简单大写 canon；更细的上/下调在邻域检测里处理）
    s = re.sub(r"(?i)\bunderexpression\b", "UNDEREXPRESSION", s)
    s = re.sub(r"(?i)\boverexpression\b", "OVEREXPRESSION", s)
    s = re.sub(r"(?i)\bframes?\s*shift\b", "FRAMESHIFT", s)
    s = re.sub(r"(?i)\b(loss[-\s]?of[-\s]?function|functional\s+loss|lof)\b", "LOSS_OF_FUNCTION", s)
    s = re.sub(r"(?i)\bdelet(?:ion|ed)\b", "DELETION", s)
    #s = re.sub(r"(?i)\bmethylation|methylated|hyper|hypomethylation\b", "METHYLATION", s)
    s = re.sub( r"(?i)\b(?:methylation|methylated|hypermethylation|hypomethylation)\b", "METHYLATION",  s)
    s = re.sub(r"(?i)\bmutation(s)?\b", "MUTATION", s)

    # 统一 p.
    s = re.sub(r"(?i)^p\.\s*", "p.", s)

    # 三字母 -> 一字母
    m = re.match(r"(?i)^(?:p\.)?([A-Z][a-z]{2})\s*(\d{1,6})\s*([A-Z][a-z]{2}|Ter|Stop)$", s)
    if m:
        a1 = _aa3_to_aa1(m.group(1))
        a2 = _aa3_to_aa1(m.group(3))
        if a1 and a2:
            return f"P.{a1}{m.group(2)}{a2}".upper()

    # 一字母（p.V617F / V617F）
    m = re.match(r"(?i)^(?:p\.)?([A-Z])\s*(\d{1,6})\s*([A-Z\*])$", s)
    if m:
        return f"P.{m.group(1)}{m.group(2)}{m.group(3)}".upper()

    return s.upper()

def _expand_alias_keys(raw: str):
    """
    为一条 ClinVar alias 生成一组用于匹配的 key（lower）：
    - 原样（lower）；
    - 加/去 'p.' 的版本；
    - 三字母 -> 一字母（含加/去 'p.'）
    """
    out = set()
    a = _norm_simple(raw)
    if not a:
        return out

    out.add(a)

    # 带/不带 p.
    if a.startswith("p."):
        out.add(a[2:])
    else:
        out.add("p."+a)

    # 三字母 -> 一字母
    m = re.match(r"^(?:p\.)?([a-z]{3})\s*(\d{1,6})\s*([a-z]{3}|ter|stop)$", a, re.I)
    if m:
        a1 = _aa3_to_aa1(m.group(1))
        a2 = _aa3_to_aa1(m.group(3))
        pos = m.group(2)
        if a1 and a2:
            out.update({f"{a1}{pos}{a2}".lower(), f"p.{a1}{pos}{a2}".lower()})
    return out

def invert_variant_alias(p):
    """
    读取 variant_alias.json，构建：alias_lower -> {canon, class, gene}
    - canon 用 variant_key(hgvs_main 或 alias) 统一；
    - alias 做多键展开，FlashText/Aho 通用。
    """
    m = load_json_any(p)
    inv = {}
    miss_canon = 0
    for _key, rec in m.items():
        canon_raw = (rec.get("hgvs_main") or "").strip()
        canon_key = variant_key(canon_raw) if canon_raw else ""
        if not canon_key:
            for a in rec.get("aliases", []):
                ck = variant_key(a)
                if ck:
                    canon_key = ck
                    break
        if not canon_key:
            miss_canon += 1

        for a in [canon_raw] + list(rec.get("aliases", [])):
            for k in _expand_alias_keys(a):
                inv[k] = {
                    "canon": canon_key or variant_key(a),
                    "class": "substitution" if re.match(r"^(?:p\.)?[A-Z]\d{1,6}[A-Z\*]$", k, re.I) else "",
                    "gene": (rec.get("gene") or "").strip(),
                    "src": "var_alias"
                }
    if miss_canon:
        print(f"[WARN] variant_alias entries without resolvable canon: {miss_canon}", flush=True)
    return inv

def load_drug_lex(p):
    if not p:
        return [], [], []
    d = load_json_any(p)
    names   = sorted({(x or "").lower() for x in d.get("drugs", []) if x}, key=len, reverse=True)
    classes = sorted({(x or "").lower() for x in d.get("class_terms", []) if x}, key=len, reverse=True)
    rgxs    = [re.compile(r, re.I) for r in d.get("regex", [])]
    return names, classes, rgxs

# -------------------- AC / FlashText 封装 --------------------
def _add_keyword(proc, kw, value_dict):
    if USE_AHO:
        proc.add_word(kw, value_dict)  # Aho 支持任意对象
    else:
        proc.add_keyword(kw, json.dumps(value_dict, ensure_ascii=False))

def build_proc_from_aliasmap(alias_map, kind, min_len=3, short_stop=None):
    short_stop = short_stop or set()
    if USE_AHO:
        A = ahocorasick.Automaton()
    else:
        A = KeywordProcessor(case_sensitive=False)

    added = 0
    for alias_lc, info in alias_map.items():
        if not alias_lc:
            continue
        if len(alias_lc) < min_len:
            continue
        if alias_lc in short_stop:
            continue
        value = dict(info)
        value["_kind"] = kind
        value["_alias"] = alias_lc
        value["_alias_len"] = len(alias_lc)
        _add_keyword(A, alias_lc, value)
        added += 1

    if USE_AHO:
        A.make_automaton()
    return A, added

def build_proc_from_list(words, kind, min_len=3, short_stop=None):
    alias_map = { (w or "").lower(): {"token": (w or "").lower()} for w in words if w }
    return build_proc_from_aliasmap(alias_map, kind, min_len, short_stop)

def _iter_hits(proc, text_lc):
    """
    统一产出：yield (start, end, value_dict) 其中 end 为 Python 半开区间。
    - Aho: end 是包含式 -> 需 +1；start 用我们保存的 _alias_len。
    - FlashText: 从返回的 kw 反序列化出 value_dict。
    """
    if USE_AHO:
        for end_inclusive, value in proc.iter(text_lc):
            mlen = value.get("_alias_len", 0) or len(value.get("_alias", ""))
            start = end_inclusive - mlen + 1
            end = end_inclusive + 1
            if start < 0:
                continue
            yield start, end, value
    else:
        for payload, start, end in proc.extract_keywords(text_lc, span_info=True):
            try:
                value = json.loads(payload)
            except Exception:
                value = {"_alias": payload}
            if "_alias_len" not in value:
                value["_alias_len"] = end - start
            yield start, end, value

def _is_wordchar(ch: str) -> bool:
    return ch.isalnum()

def _boundary_ok(low_txt, s, e):
    if s > 0 and _is_wordchar(low_txt[s-1]):
        return False
    if e < len(low_txt) and _is_wordchar(low_txt[e:e+1]):
        return False
    return True

# -------------------- 变异正则（含 L1/L2） --------------------
AA3 = {"Ala":"A","Arg":"R","Asn":"N","Asp":"D","Cys":"C","Gln":"Q","Glu":"E","Gly":"G",
       "His":"H","Ile":"I","Leu":"L","Lys":"K","Met":"M","Phe":"F","Pro":"P","Ser":"S",
       "Thr":"T","Trp":"W","Tyr":"Y","Val":"V","Ter":"*","Stop":"*"}

def _compile_variant_regex():
    G_REGEX["RE_P1"]   = re.compile(r"\bp\.([A-Z])(\d{1,6})([A-Z\*=\?])\b")
    G_REGEX["RE_P3"]   = re.compile(r"\bp\.([A-Z][a-z]{2})\s*(\d{1,6})\s*([A-Z][a-z]{2}|Ter|Stop)\b")
    G_REGEX["RE_DEL"]  = re.compile(r"\bp\.([A-Z])(\d{2,6})[_-]([A-Z])(\d{2,6})del\b", re.I)
    G_REGEX["RE_EXON"] = re.compile(r"\bexon\s*(\d{1,3})\s*(?:delet(?:ion|ed)|del)\b", re.I)
    G_REGEX["RE_CNV"]  = re.compile(r"\b(?:amplification|copy(?: |-)?number gain|amp|overexpression)\b", re.I)
    G_REGEX["RE_BARE"] = re.compile(r"\b([A-Z])(\d{1,6})([A-Z\*])\b")
    G_REGEX["RE_3AA"]  = re.compile(r"\b([A-Z][a-z]{2})\s*(\d{1,6})\s*([A-Z][a-z]{2}|Ter|Stop)\b")
    G_REGEX["RE_CODON_TO"] = re.compile(r"\b(?:at\s+)?codon\s*(\d{1,6})\s*(?:([A-Z][a-z]{2}|[A-Z])\s*(?:to|→|->|>|/)\s*([A-Z][a-z]{2}|[A-Z]|Ter|Stop))\b", re.I)
    G_REGEX["RE_SITE_FAM"] = re.compile(r"\b([VRGQEHILKMFYWSPTNCAD])(\d{1,6})\b")
    G_REGEX["RE_CODON_AA"] = re.compile(r"\b(?:KRAS|NRAS|HRAS|TP53|IDH1|IDH2|EGFR|BRAF|KIT|FLT3|PIK3CA|ALK|RET|ROS1|NTRK[123]?|MET)\s+codon\s+(\d{1,6})\s+([A-Z][a-z]{2}|[A-Z])\b", re.I)

    # 基因紧贴位点/连字符：JAK2V617F / BRAF-V600E / KRAS G12D 等
    G_REGEX["RE_GENE_BARE"] = re.compile(r"\b([A-Z0-9]{2,10})\s*[-]?\s*([A-Z])(\d{1,6})([A-Z\*])\b")

    # 融合（严格 + 宽松）
    G_REGEX["RE_FUSION_STRICT"] = re.compile(r"\b([A-Z0-9]{2,15})\s*(?:-|–|—|::|\/|\\)\s*([A-Z0-9]{2,15})\b")
    G_REGEX["RE_FUSION_LOOSE"]  = re.compile(r"\b([A-Z0-9]{2,15})\s+(?:fuses\s+with|fusion\s+with|partners\s+with)\s+([A-Z0-9]{2,15})\b", re.I)

    # c. 情形（tmVar/cDNA）
    G_REGEX["RE_CDNA_SNVS"]    = re.compile(r"\bc\.\s*\d+[ATCGNatcgn]>\s*[ATCGNatcgn]\b", re.I)      # c.292T>C
    G_REGEX["RE_CDNA_SPLICE"]  = re.compile(r"\bc\.\s*\d+\s*[+-]\s*\d+\s*[ATCGNatcgn]>\s*[ATCGNatcgn]\b", re.I)  # c.340+2T>C
    G_REGEX["RE_CDNA_UTR"]     = re.compile(r"\bc\.\s*\*\s*\d+\s*[ATCGNatcgn]>\s*[ATCGNatcgn]\b", re.I)          # c.*294G>A
    G_REGEX["RE_CDNA_DELINS"]  = re.compile(r"\bc\.\s*\d+_\d+\s*(?:del|dup|ins)[A-Za-z0-9]*\b", re.I)            # c.189_192del

# ---- 规约工具 ----
def aa3_to_aa1(tok: str) -> str:
    if tok in ("Ter","Stop"): return "*"
    return AA3.get(tok[:3], "")

def dedup_spans_by_longest(hits):
    if not hits: return []
    cls_rank = {"substitution":3,"protein_delspan":3,"fusion":3,"exon_del":2,"cnv_amp":2,"site_family":1,"cdna":2,"keyword_event":2,"other":1}
    def key(h):
        s,e = h["span"]
        return (-(e-s), -cls_rank.get(h.get("class","other"),1), s)
    arr = sorted(hits, key=key)
    kept, used = [], []
    for h in arr:
        s,e = h["span"]
        overlap = False
        for (ss,ee) in used:
            if not (e<=ss or s>=ee):
                inter = min(e,ee)-max(s,ss)
                if inter>0 and inter>=0.7*min(e-s, ee-ss):
                    overlap=True; break
        if not overlap:
            kept.append(h); used.append((s,e))
    kept.sort(key=lambda x: x["span"][0])
    return kept

def _c_key(c_str: str) -> str:
    s = re.sub(r"\s+", "", (c_str or ""))
    s = s.replace("–","-").replace("—","-")
    if not s.lower().startswith("c."):
        s = "c." + s
    return s.upper().replace("C.", "C.")

# ---- 基于文本的变异识别（原版）----
def find_variants_regex(txt, gene_candidates=None):
    RE = G_REGEX
    hits=[]
    t = txt

    # L1
    for m in RE["RE_P1"].finditer(t):
        a1,pos,a2 = m.groups()
        hits.append({"text": t[m.start():m.end()], "canon": f"p.{a1}{pos}{a2}", "class":"substitution", "level":"L1", "span":[m.start(), m.end()]})
    for m in RE["RE_P3"].finditer(t):
        a1 = aa3_to_aa1(m.group(1)); a2 = aa3_to_aa1(m.group(3))
        if a1 and a2:
            hits.append({"text": t[m.start():m.end()], "canon": f"p.{a1}{m.group(2)}{a2}", "class":"substitution", "level":"L1", "span":[m.start(), m.end()]})
    for m in RE["RE_DEL"].finditer(t):
        hits.append({"text": t[m.start():m.end()], "canon": "p."+t[m.start()+2:m.end()], "class":"protein_delspan", "level":"L1", "span":[m.start(), m.end()]})

    # 基因+位点
    gene_set = {g["canon"].upper() for g in (gene_candidates or []) if g.get("canon")}
    for m in RE["RE_GENE_BARE"].finditer(t):
        g, a1, pos, a2 = m.groups()
        G = (g or "").upper()
        if not gene_set or (G in gene_set):
            hits.append({
                "text": t[m.start():m.end()],
                "canon": f"p.{a1}{pos}{a2}",
                "class": "substitution",
                "level": "L1",
                "span": [m.start(), m.end()],
                "gene": G
            })

    # 融合（严格）
    for m in RE["RE_FUSION_STRICT"].finditer(t):
        A, B = (m.group(1) or "").upper(), (m.group(2) or "").upper()
        if len(A) >= 2 and len(B) >= 2:
            if (not gene_candidates) or ({A, B} & {x["canon"].upper() for x in (gene_candidates or [])}):
                hits.append({"text": t[m.start():m.end()], "canon": f"{A}::{B}", "class":"fusion", "level":"L1", "span":[m.start(), m.end()], "geneA":A, "geneB":B})

    # L2
    for m in RE["RE_EXON"].finditer(t):
        hits.append({"text": t[m.start():m.end()], "canon": f"EXON_DEL {m.group(1)}", "class":"exon_del", "level":"L2", "span":[m.start(), m.end()]})
    for m in RE["RE_CNV"].finditer(t):
        hits.append({"text": t[m.start():m.end()], "canon": "AMPLIFICATION", "class":"cnv_amp", "level":"L2", "span":[m.start(), m.end()]})
    for m in RE["RE_BARE"].finditer(t):
        a1,pos,a2 = m.groups()
        hits.append({"text": t[m.start():m.end()], "canon": f"p.{a1}{pos}{a2}", "class":"substitution", "level":"L1", "span":[m.start(), m.end()]})
    for m in RE["RE_3AA"].finditer(t):
        a1 = aa3_to_aa1(m.group(1)); a2 = aa3_to_aa1(m.group(3))
        if a1 and a2:
            hits.append({"text": t[m.start():m.end()], "canon": f"p.{a1}{m.group(2)}{a2}", "class":"substitution", "level":"L1", "span":[m.start(), m.end()]})
    for m in RE["RE_CODON_TO"].finditer(t):
        pos, aa_from, aa_to = m.group(1), m.group(2), m.group(3)
        a1 = aa3_to_aa1(aa_from) if aa_from and len(aa_from)>1 else (aa_from or "")
        a2 = aa3_to_aa1(aa_to)   if aa_to   and len(aa_to)>1   else (aa_to   or "")
        if a1 and a2:
            hits.append({"text": t[m.start():m.end()], "canon": f"p.{a1}{pos}{a2}", "class":"substitution", "level":"L2", "span":[m.start(), m.end()]})
    for m in RE["RE_SITE_FAM"].finditer(t):
        aa, pos = m.groups()
        hits.append({"text": t[m.start():m.end()], "canon": f"{aa}{pos}", "class":"site_family", "level":"L2", "span":[m.start(), m.end()]})
    for m in RE["RE_CODON_AA"].finditer(t):
        pos, aa = m.groups()
        a1 = aa3_to_aa1(aa) if len(aa)>1 else aa
        if a1:
            hits.append({"text": t[m.start():m.end()], "canon": f"p.{a1}{pos}{a1}", "class":"other", "level":"L2", "span":[m.start(), m.end()]})

    # cDNA 族
    for rgx in (RE["RE_CDNA_SNVS"], RE["RE_CDNA_SPLICE"], RE["RE_CDNA_UTR"], RE["RE_CDNA_DELINS"]):
        for m in rgx.finditer(t):
            frag = t[m.start():m.end()]
            hits.append({
                "text": frag,
                "canon": _c_key(frag),
                "class": "cdna",
                "level": "L1",
                "span": [m.start(), m.end()],
            })

    return dedup_spans_by_longest(hits)

def var_alias_hits(proc, low_txt, orig_txt):
    out=[]
    for s,e,val in _iter_hits(proc, low_txt):
        if not _boundary_ok(low_txt, s, e):
            continue
        canon = val.get("canon") or orig_txt[s:e]
        out.append({"text": orig_txt[s:e], "canon": canon, "class": val.get("class",""), "level":"", "span":[s,e], "src":"var_alias"})
    return dedup_spans_by_longest(out)

# -------------------- 表面形态过滤：防把常用词当基因 --------------------
def looks_like_gene_surface(raw_text: str, alias_key_lc: str) -> bool:
    s = raw_text or ""
    if not s:
        return False
    # 含数字或连字符：大概率是基因（JAK2, H-RAS）
    if any(ch.isdigit() for ch in s) or '-' in s or '–' in s or '—' in s:
        return True
    # 仅字母短 token：<=3 必须全大写
    if s.isalpha() and len(s) <= 3:
        return s.isupper()
    # 高歧义词：非全大写就拒绝
    if alias_key_lc in AMBIG_GENE_WORDS and not s.isupper():
        return False
    return True

# -------------------- PubTator 标注融合 --------------------
def _pubtator_extract_hgvs_from_identifier(ident: str) -> dict:
    """
    从 ProteinMutation.identifier 中尽量抽出 HGVS：
    支持形态：
      - "HGVS:p.T315I" / "HGVS:c.340+2T>C" / "HGVS:p.|HGVS:c."
      - 纯 "p.T315I" 或 "c.189_192del"（少见）
    返回：{"p": "P.T315I"} 或 {"c": "C.189_192DEL"}（已规范到 P./C. 键）
    """
    out = {}
    s = (ident or "").strip()
    if not s:
        return out
    # 捕获 HGVS:p. / HGVS:c.
    for tag, keyf in (("HGVS:p.", "p"), ("HGVS:c.", "c")):
        if tag in s:
            frag = s.split(tag, 1)[1].split(';',1)[0].strip()
            if keyf == "p":
                out["p"] = variant_key("p."+frag)
            else:
                out["c"] = _c_key("c."+frag)
    # 兜底：纯 p./c.
    if not out:
        m = re.search(r"(?i)\bp\.[A-Za-z\*][A-Za-z0-9_\-]*\b", s)
        if m:
            out["p"] = variant_key(m.group(0))
        m = re.search(r"(?i)\bc\.[A-Za-z0-9_\*\+\-><]+", s)
        if m:
            out["c"] = _c_key(m.group(0))
    return out

def pubtator_hits_from_anns(anns, txt, gene_alias, disease_alias):
    """
    把一条句子的 PubTator 标注（anns）转换为四类 hits。
    - Gene：用别名表规范，过滤形态（looks_like_gene_surface）
    - Disease：用别名表规范
    - ProteinMutation：优先抽 HGVS（P./C.），否则用文本做 variant_key
    - Chemical：直接作为 drug 命中（type='name'）
    """
    gene_hits, disease_hits, variant_hits, drug_hits = [], [], [], []
    low = txt.lower()

    for a in anns or []:
        typ = (a.get("type") or "").strip()
        surface = a.get("text") or ""
        span = a.get("span") or None
        ident = a.get("identifier") or ""

        # 统一 span 形态
        if isinstance(span, list) and len(span) == 2:
            s0, e0 = span[0], span[1]
        else:
            s0, e0 = None, None

        if typ == "Gene":
            alias = surface.lower().strip()
            if not alias:
                continue
            if not looks_like_gene_surface(surface, alias):
                continue
            meta = gene_alias.get(alias, {})
            canon = meta.get("gene","")
            if not canon:
                # 别名表无此 key -> 允许把原文大写视为基因（降低召回损失）
                canon = surface.strip().upper()
            gene_hits.append({
                "text": surface,
                "canon": canon,
                "hgnc_id": meta.get("hgnc_id",""),
                "span": [s0, e0] if s0 is not None else None,
                "src": "pubtator"
            })

        elif typ == "Disease":
            alias = surface.lower().strip()
            meta = disease_alias.get(alias, {})
            name = meta.get("name","") or surface.strip()
            disease_hits.append({
                "text": surface,
                "canon": name,
                "mondo_id": meta.get("id",""),
                "span": [s0, e0] if s0 is not None else None,
                "src": "pubtator"
            })

        elif typ in ("ProteinMutation","Mutation","SNP","GeneticVariation"):
            hg = _pubtator_extract_hgvs_from_identifier(ident)
            # 优先 p.；再 c.；都没有就从 surface 兜底
            if "p" in hg:
                variant_hits.append({
                    "text": surface or hg["p"],
                    "canon": hg["p"].replace("P.","p."),
                    "class": "substitution",
                    "level": "L1",
                    "span": [s0, e0] if s0 is not None else None,
                    "src": "pubtator"
                })
            if "c" in hg:
                variant_hits.append({
                    "text": surface or hg["c"],
                    "canon": hg["c"].replace("C.","C."),
                    "class": "cdna",
                    "level": "L1",
                    "span": [s0, e0] if s0 is not None else None,
                    "src": "pubtator"
                })
            if not hg:
                vk = variant_key(surface)
                if vk:
                    level = "L1" if vk.startswith("P.") else "L1"
                    klass = "substitution" if vk.startswith("P.") else "cdna"
                    variant_hits.append({
                        "text": surface,
                        "canon": vk.replace("P.","p.").replace("C.","C."),
                        "class": klass,
                        "level": level,
                        "span": [s0, e0] if s0 is not None else None,
                        "src": "pubtator"
                    })

        elif typ == "Chemical":
            drug_hits.append({
                "text": surface,
                "type": "name",
                "token": surface.lower(),
                "span": [s0, e0] if s0 is not None else None,
                "src": "pubtator"
            })

    return gene_hits, disease_hits, variant_hits, drug_hits

def merge_hits_pref_pub(pub_hits, extra_hits):
    """
    优先保留 PubTator 的命中：先收集 pub_hits 的 span，
    然后仅加入与这些 span 重叠 < 70% 的 extra_hits。 PubTator 里一条 p.V617F，regex 匹配到更长的 JAK2V617F 时，由于高度重叠，regex 版本会被舍弃。
    """
    if not pub_hits:
        return dedup_spans_by_longest(extra_hits)
    used = []
    out = []
    for h in pub_hits:
        if h.get("span") and isinstance(h["span"], list) and len(h["span"])==2 and None not in h["span"]:
            used.append(tuple(h["span"]))
        out.append(h)

    for h in extra_hits:
        s,e = None, None
        if h.get("span") and isinstance(h["span"], list) and len(h["span"])==2 and None not in h["span"]:
            s,e = h["span"]
        keep = True
        if s is not None:
            for (ss,ee) in used:
                inter = max(0, min(e,ee) - max(s,ss))
                if inter > 0 and inter >= 0.7*min(e-s, ee-ss):
                    keep = False
                    break
        if keep:
            out.append(h)
    return dedup_spans_by_longest(out)

# -------------------- 新增：基因邻域关键字变异 & 融合合成 --------------------
_KEYWORD_PATTS = {
    # 事件型变异关键字，按语义映射为 canon
    "AMPLIFICATION": r"\b(amplification|amplified|copy\s*number\s*gain|cnv\s*gain)\b",
    "OVEREXPRESSION": r"\b(overexpression|upregulated|up[-\s]?regulation)\b",
    "UNDEREXPRESSION": r"\b(underexpression|downregulated|down[-\s]?regulation)\b",
    "DELETION": r"\b(deletion|deleted|homozygous\s+deletion|hemizygous\s+deletion)\b",
    "LOSS_OF_FUNCTION": r"\b(loss[-\s]?of[-\s]?function|functional\s+loss|lof)\b",
    "FRAMESHIFT": r"\b(frameshift|frame\s*shift)\b",
    "METHYLATION": r"\b(hypermethylation|hypomethylation|methylation|methylated)\b",
    "MUTATION": r"\b(mutation|mutations|mutant|substitution)\b",
}

_FUSION_RE = re.compile(r"\b([A-Z0-9]{2,15})\s*(?:-|–|—|::|/|\\)\s*([A-Z0-9]{2,15})\b")
_FUSION_LOOSE_RE = re.compile(r"\b([A-Z0-9]{2,15})\s+(?:fuses\s+with|fusion\s+with|partners\s+with)\s+([A-Z0-9]{2,15})\b", re.I)

def _synthesize_keyword_variants_from_text(doc_text, gene_spans, window_chars=60):
    """在每个基因左右 window 内寻找事件型变异关键字。"""
    L = []
    if not gene_spans:
        return L
    text_len = len(doc_text)
    for g in gene_spans:
        if not g.get("span"):
            continue
        gs, ge = g["span"]
        left, right = max(0, gs - window_chars), min(text_len, ge + window_chars)
        ctx = doc_text[left:right]
        for canon, patt in _KEYWORD_PATTS.items():
            for m in re.finditer(patt, ctx, flags=re.I):
                s, e = left + m.start(), left + m.end()
                L.append({
                    "text": doc_text[s:e],
                    "canon": canon,                       # 与 downstream 约定：大写类别 canon
                    "class": "keyword_event",
                    "level": "L2",
                    "span": [s, e],
                    "gene": g.get("canon", g.get("text","")).upper(),
                    "src": "keyword"
                })
    return dedup_spans_by_longest(L)

def _synthesize_fusions_from_text(doc_text, gene_spans):
    """结合严格与宽松规则识别融合；若两端基因都在 gene_spans 命中，置信度更高。"""
    L = []
    gene_names = {g.get("canon","").upper() for g in (gene_spans or []) if g.get("canon")}
    # 严格图样
    for m in _FUSION_RE.finditer(doc_text):
        g1, g2 = m.group(1).upper(), m.group(2).upper()
        if (not gene_names) or ({g1, g2} & gene_names):
            L.append({
                "text": doc_text[m.start():m.end()],
                "canon": f"{g1}::{g2}",
                "class": "fusion",
                "level": "L2",
                "span": [m.start(), m.end()],
                "geneA": g1,
                "geneB": g2,
                "src": "fusion_rule"
            })
    # 宽松短语
    for m in _FUSION_LOOSE_RE.finditer(doc_text):
        g1, g2 = m.group(1).upper(), m.group(2).upper()
        if (not gene_names) or ({g1, g2} & gene_names):
            L.append({
                "text": doc_text[m.start():m.end()],
                "canon": f"{g1}::{g2}",
                "class": "fusion",
                "level": "L2",
                "span": [m.start(), m.end()],
                "geneA": g1,
                "geneB": g2,
                "src": "fusion_rule"
            })
    return dedup_spans_by_longest(L)

# -------------------- worker 初始化（每个子进程） --------------------
def worker_init(genes_path, variants_path, diseases_path, drugs_path,
                min_alias_len, use_ras_norm, with_drug, use_var_alias):
    # 重新导入必要的模块（关键修复！）
    global USE_AHO, USE_FLASH, KeywordProcessor, ahocorasick
    USE_AHO = False
    USE_FLASH = False
    try:
        import ahocorasick  # type: ignore
        USE_AHO = True
    except Exception:
        try:
            from flashtext import KeywordProcessor  # type: ignore
            USE_FLASH = True
        except Exception:
            pass
    
    # 配置
    G_CFG["MIN_ALIAS_LEN"]  = int(min_alias_len)
    G_CFG["USE_RAS"]        = bool(use_ras_norm)
    G_CFG["WITH_DRUG"]      = bool(with_drug)
    G_CFG["USE_VAR_ALIAS"]  = bool(use_var_alias)

    # 词典
    gene_alias    = load_gene_alias(genes_path)
    disease_alias = load_disease_alias(diseases_path)

    var_inv = {}
    if use_var_alias and variants_path:
        try:
            var_inv = invert_variant_alias(variants_path)
        except Exception as e:
            print(f"[WARN] var_alias disabled due to error: {e}", file=sys.stderr)
            G_CFG["USE_VAR_ALIAS"] = False

    drug_names, drug_classes, drug_rgxs = ([], [], [])
    if drugs_path:
        drug_names, drug_classes, drug_rgxs = load_drug_lex(drugs_path)

    # AC/Flash
    G_AUTOMATA["gene"], _ = build_proc_from_aliasmap(gene_alias, "gene",
                                                     min_len=G_CFG["MIN_ALIAS_LEN"],
                                                     short_stop=G_CFG["SHORT_STOP"])
    G_AUTOMATA["disease"], _ = build_proc_from_aliasmap(disease_alias, "disease",
                                                        min_len=G_CFG["MIN_ALIAS_LEN"],
                                                        short_stop=G_CFG["SHORT_STOP"])
    if drug_names:
        names_map = {w.lower(): {"alias": w.lower()} for w in drug_names}
        G_AUTOMATA["drug_name"], _  = build_proc_from_aliasmap(names_map, "drug_name",
                                                               min_len=G_CFG["MIN_ALIAS_LEN"])
    if drug_classes:
        class_map = {w.lower(): {"alias": w.lower()} for w in drug_classes}
        G_AUTOMATA["drug_class"], _ = build_proc_from_aliasmap(class_map, "drug_class",
                                                               min_len=G_CFG["MIN_ALIAS_LEN"])
    if var_inv and G_CFG["USE_VAR_ALIAS"]:
        G_AUTOMATA["var_alias"], _  = build_proc_from_aliasmap(var_inv, "var_alias",
                                                               min_len=max(2, G_CFG["MIN_ALIAS_LEN"]))

    # 变异正则
    _compile_variant_regex()

    # 保存元数据
    G_META["gene_alias"]    = gene_alias
    G_META["disease_alias"] = disease_alias
    G_META["drug_regex"]    = drug_rgxs

    # 打印一次统计（方便排查）
    print(f"[INIT] aho={USE_AHO} flash={USE_FLASH} | var_alias={'on' if G_CFG['USE_VAR_ALIAS'] else 'off'}", flush=True)
    print(f"[INIT] genes:{len(gene_alias)} diseases:{len(disease_alias)} "
          f"drug_names:{len(drug_names)} drug_classes:{len(drug_classes)} "
          f"min_len:{G_CFG['MIN_ALIAS_LEN']} ras:{G_CFG['USE_RAS']} drug:{G_CFG['WITH_DRUG']}",
          flush=True)
    if var_inv:
        print(f"[INIT] var_alias_size:{len(var_inv)}", flush=True)

# -------------------- 单句处理 --------------------
def process_one_line(line):
    line=line.strip()
    if not line: return None
    obj = ujson.loads(line)
    txt_raw = obj.get("text","") or ""
    txt = normalize_space(txt_raw)
    if G_CFG.get("USE_RAS", True):
        txt = ras_norm(txt)
    low = txt.lower()

    # 1) 先从 PubTator 标注抽取（若有）
    anns = obj.get("anns") or obj.get("annotations") or []
    gene_hits_pub, disease_hits_pub, variant_hits_pub, drug_hits_pub = \
        pubtator_hits_from_anns(anns, txt, G_META["gene_alias"], G_META["disease_alias"])

    # 2) 再用 AC/正则补充
    # 基因（AC）
    gene_hits_extra=[]
    proc = G_AUTOMATA.get("gene")
    if proc:
        for s,e,val in _iter_hits(proc, low):
            if not _boundary_ok(low, s, e):
                continue
            raw_surface = txt[s:e]
            alias = val.get("_alias","")
            if not looks_like_gene_surface(raw_surface, alias):
                continue
            meta = G_META["gene_alias"].get(alias, {})
            canon = meta.get("gene","")
            if not canon:
                continue  # 避免把“cell”等当基因
            gene_hits_extra.append({
                "text": txt[s:e],
                "canon": canon,
                "hgnc_id": meta.get("hgnc_id",""),
                "span": [s,e],
                "src": "ac"
            })
    # 疾病（AC）
    disease_hits_extra=[]
    proc = G_AUTOMATA.get("disease")
    if proc:
        for s,e,val in _iter_hits(proc, low):
            if not _boundary_ok(low, s, e):
                continue
            meta = G_META["disease_alias"].get(val.get("_alias",""), {})
            name = meta.get("name","")
            if not name:
                continue
            disease_hits_extra.append({
                "text": txt[s:e],
                "canon": name,
                "mondo_id": meta.get("id",""),
                "span": [s,e],
                "src": "ac"
            })

    # 变异：规则 + ClinVar 别名
    # 注意：传入 gene 候选用于基因-位点粘连/融合过滤
    variant_hits_extra_regex = find_variants_regex(txt, gene_candidates=(gene_hits_pub or gene_hits_extra))
    for h in variant_hits_extra_regex:
        h["src"] = h.get("src","regex") or "regex"
    variant_hits_extra_alias=[]
    proc = G_AUTOMATA.get("var_alias")
    if proc and G_CFG.get("USE_VAR_ALIAS", True):
        variant_hits_extra_alias = var_alias_hits(proc, low, txt)

    # 药物
    drug_hits_extra=[]
    if G_CFG.get("WITH_DRUG", True):
        proc = G_AUTOMATA.get("drug_name")
        if proc:
            for s,e,val in _iter_hits(proc, low):
                if not _boundary_ok(low, s, e):
                    continue
                drug_hits_extra.append({"text": txt[s:e], "type":"name", "token": val.get("_alias",""), "span":[s,e], "src":"ac"})
        proc = G_AUTOMATA.get("drug_class")
        if proc:
            for s,e,val in _iter_hits(proc, low):
                if not _boundary_ok(low, s, e):
                    continue
                drug_hits_extra.append({"text": txt[s:e], "type":"class", "token": val.get("_alias",""), "span":[s,e], "src":"ac"})
        for rg in G_META.get("drug_regex", []):
            for m in rg.finditer(txt):
                drug_hits_extra.append({"text": m.group(0), "type":"regex", "token": rg.pattern, "span":[m.start(), m.end()], "src":"regex"})
        drug_hits_extra = dedup_spans_by_longest(drug_hits_extra)

    # 3) 合并：PubTator 优先
    gene_hits     = merge_hits_pref_pub(gene_hits_pub, gene_hits_extra)
    disease_hits  = merge_hits_pref_pub(disease_hits_pub, disease_hits_extra)
    variant_hits  = merge_hits_pref_pub(variant_hits_pub, (variant_hits_extra_regex + variant_hits_extra_alias))
    drug_hits     = merge_hits_pref_pub(drug_hits_pub, drug_hits_extra)

    # -------------------- (新增) 基因邻域 keyword 变异 + 融合注入 --------------------
    # 使用最终 gene_hits（已融合 pub/ac）
    if gene_hits:
        # 事件型关键词（在基因邻域 window 内）
        kw_events = _synthesize_keyword_variants_from_text(
            doc_text=txt,
            gene_spans=[g for g in gene_hits if g.get("span") and None not in g["span"]],
            window_chars=G_CFG.get("KEYWORD_WINDOW", 60)
        )
        # 融合
        fus_events = _synthesize_fusions_from_text(
            doc_text=txt,
            gene_spans=[g for g in gene_hits if g.get("span") and None not in g["span"]]
        )
        variant_hits = dedup_spans_by_longest(variant_hits + kw_events + fus_events)

    obj.update({
        "gene_hits": gene_hits,
        "variant_hits": variant_hits,
        "disease_hits": disease_hits,
        "drug_hits": drug_hits
    })
    return ujson.dumps(obj, ensure_ascii=False)

# -------------------- 批处理 --------------------
def process_block(lines):
    out=[]
    for ln in lines:
        try:
            rec = process_one_line(ln)
            if rec: out.append(rec)
        except Exception:
            continue
    return out

# -------------------- 主函数 --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sents", required=True)
    ap.add_argument("--genes", required=True)
    ap.add_argument("--variants", default="")
    ap.add_argument("--diseases", required=True)
    ap.add_argument("--drugs", default="")
    ap.add_argument("--out", required=True)

    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--chunk_size", type=int, default=5000)
    ap.add_argument("--min_alias_len", type=int, default=3)
    ap.add_argument("--no_ras_norm", action="store_true")
    ap.add_argument("--no_drug", action="store_true")
    ap.add_argument("--no_var_alias", action="store_true")
    ap.add_argument("--no_mp", action="store_true", help="强制单进程，便于调试")

    # 新增：可调邻域窗口
    ap.add_argument("--keyword_window", type=int, default=60, help="基因邻域关键词窗口（字符）")
    args = ap.parse_args()

    G_CFG["KEYWORD_WINDOW"] = max(10, int(args.keyword_window))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    lines=[]
    with open(args.sents, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                lines.append(line)
    N = len(lines)
    if N == 0:
        print("[WARN] no input lines.")
        open(args.out, "w", encoding="utf-8").close()
        return

    if args.no_mp or (not mp) or args.workers <= 1:
        worker_init(args.genes, args.variants, args.diseases, args.drugs,
                    args.min_alias_len, (not args.no_ras_norm), (not args.no_drug), (not args.no_var_alias))
        with open(args.out, "w", encoding="utf-8") as fout:
            total=0
            for i in range(0, N, args.chunk_size):
                blk = lines[i:i+args.chunk_size]
                res = process_block(blk)
                for rec in res:
                    fout.write(rec + "\n")
                    total += 1
                print(f"[{i+len(blk)}/{N}] processed; wrote ~{total} lines", flush=True)
        print(f"[OK] linked {N} sentences -> {args.out}")
        return

    # 多进程（Windows/macOS: spawn）
    ctx = mp.get_context("spawn")
    blocks = [lines[i:i+args.chunk_size] for i in range(0, N, args.chunk_size)]
    with ctx.Pool(
        processes=args.workers,
        initializer=worker_init,
        initargs=(
            args.genes, args.variants, args.diseases, args.drugs,
            args.min_alias_len, (not args.no_ras_norm), (not args.no_drug), (not args.no_var_alias)
        )
    ) as pool, open(args.out, "w", encoding="utf-8") as fout:
        total_out = 0
        for bi, res in enumerate(pool.imap_unordered(process_block, blocks), 1):
            for rec in res:
                fout.write(rec + "\n")
                total_out += 1
            if bi % 5 == 0:
                print(f"[{bi}/{len(blocks)}] processed; wrote ~{total_out} lines", flush=True)
    print(f"[OK] linked {N} sentences -> {args.out}")

if __name__ == "__main__":
    print(f"[DEBUG] running {os.path.abspath(__file__)}", flush=True)
    main()
