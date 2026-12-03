import re
from dataclasses import dataclass


def norm(text):
    return re.sub(r"\s+", " ", str(text or "").strip()).lower().replace("–", "-").replace("—", "-")


AA3 = {"ala":"a", "arg":"r", "asn":"n", "asp":"d", "cys":"c", "gln":"q", "glu":"e", "gly":"g", "his":"h", "ile":"i", "leu":"l", "lys":"k", "met":"m", "phe":"f", "pro":"p", "ser":"s", "thr":"t", "trp":"w", "tyr":"y", "val":"v"}


def canonical_variant(value, aliases=None):
    s = norm(value)
    if aliases:
        s = norm(aliases.get(s, s))
    s = re.sub(r"^[a-z0-9-]{2,15}[\s:(-]+(?=(?:p\.)?[a-z]\d|(?:p\.)?[a-z]{3}\d|exon|fusion|amplification|deletion)", "", s)
    m = re.search(r"(?:p\.)?([a-z]{3})(\d{1,6})([a-z]{3}|ter|stop)", s)
    if m and m.group(1) in AA3:
        end = "*" if m.group(3) in {"ter", "stop"} else AA3.get(m.group(3), "")
        if end:
            return {"class": "protein", "position": m.group(2), "ref": AA3[m.group(1)], "alt": end}
    m = re.search(r"(?:p\.)?([a-z])(\d{1,6})([a-z*])", s)
    if m:
        return {"class": "protein", "position": m.group(2), "ref": m.group(1), "alt": m.group(3)}
    m = re.search(r"(?:(?P<reference>[a-z]{2}_\d+(?:\.\d+)?):)?(?P<level>[cgmn])\.(?P<position>[\d*+-]+)(?P<ref>[acgtn]+)>(?P<alt>[acgtn]+)", s)
    if m:
        return {"class": "nucleotide", "level": m.group("level"), "position": m.group("position"), "ref": m.group("ref"), "alt": m.group("alt"), "reference": m.group("reference") or ""}
    m = re.search(r"(?:(?P<reference>[a-z]{2}_\d+(?:\.\d+)?):)?(?P<level>[cgmn])\.(?P<interval>[\d*+-]+(?:_[\d*+-]+)?)(?P<operation>delins|del|dup|ins)(?P<sequence>[acgtn]*)", s)
    if m:
        return {"class": "nucleotide_event", "level": m.group("level"), "interval": m.group("interval"), "operation": m.group("operation"), "sequence": m.group("sequence") or "", "reference": m.group("reference") or ""}
    m = re.search(r"exon\s*(\d{1,3})", s)
    if m:
        event = "deletion" if re.search(r"delet|\bdel\b", s) else "exon"
        return {"class": event, "exon": m.group(1)}
    if re.search(r"fusion|rearrang|translocat|::", s):
        genes = re.findall(r"\b[A-Z0-9]{2,15}\b", str(value or ""))
        return {"class": "fusion", "partners": sorted(set(g.upper() for g in genes[:2]))}
    for cls, pattern in (("amplification", r"amplification|copy[- ]?number gain|overexpression"), ("deletion", r"deletion|\bdel\b"), ("duplication", r"duplication|\bdup\b"), ("frameshift", r"frameshift|\bfs\b"), ("splice", r"splice")):
        if re.search(pattern, s):
            return {"class": cls}
    return {"class": "generic" if re.search(r"mutation|alteration|variant", s) else "unknown", "raw": s}


def variants_from_window(window, aliases=None):
    if "_variant_features" in window:
        return window["_variant_features"]
    values = window.get("_variants_k") or window.get("variants") or window.get("variant_hits") or []
    out = []
    for value in values:
        if isinstance(value, dict):
            value = value.get("canon") or value.get("text") or ""
        if value:
            out.append(canonical_variant(value, aliases))
    return out


def variant_score(window, target, aliases=None):
    wanted = canonical_variant(target, aliases)
    seen = variants_from_window(window, aliases)
    if not seen:
        return 0, {"match_level": "none", "target_norm": wanted, "observed_norm": []}
    detailed_classes = {"protein", "nucleotide", "nucleotide_event"}
    for got in seen:
        if wanted == got and wanted.get("class") in detailed_classes:
            return 30, {"match_level": "L1_exact", "target_norm": wanted, "observed_norm": got, "matched_attributes": sorted(wanted)}
    for got in seen:
        if wanted.get("class") != got.get("class") or wanted.get("class") in {"generic", "unknown"}:
            continue
        attrs = [key for key in ("position", "ref", "alt", "exon", "partners") if key in wanted]
        if attrs and all(wanted.get(key) == got.get(key) for key in attrs):
            return 20, {"match_level": "L2_attributes", "target_norm": wanted, "observed_norm": got, "matched_attributes": attrs}
        # Event-only variants (amplification, deletion, splice, frameshift, etc.)
        # carry useful but weaker evidence when only the class can be aligned.
        if not attrs:
            return 15, {"match_level": "class_only", "target_norm": wanted, "observed_norm": got, "matched_attributes": ["class"]}
    conflicts = [x for x in seen if x.get("class") == wanted.get("class") and x != wanted]
    generic = [x for x in seen if x.get("class") == "generic"]
    if conflicts:
        return 0, {"match_level": "conflict", "target_norm": wanted, "observed_norm": seen, "conflicts": conflicts}
    if generic:
        return 10, {"match_level": "generic_signal", "target_norm": wanted, "observed_norm": seen, "target_matched": False, "conflicts": []}
    return 0, {"match_level": "unmatched", "target_norm": wanted, "observed_norm": seen, "target_matched": False, "conflicts": []}


def variant_rerank(window, target, aliases=None):
    """Small second-stage adjustment after non-variant relevance retrieval.

    Generic variant language never changes the numeric score; it is retained as
    a final tie-break signal. Explicit conflicts receive a small penalty.
    """
    _, reason = variant_score(window, target, aliases)
    level = reason["match_level"]
    adjustment = {"L1_exact": 12, "L2_attributes": 6, "class_only": 3, "conflict": -5}.get(level, 0)
    context = 1 if level == "generic_signal" else 0
    return adjustment, context, reason


def variant_target_group(target, aliases=None):
    parsed = canonical_variant(target, aliases)
    s = str(target or "").strip()
    if re.search(r"(?i)::|/|_|delins|del|dup|ins|fs", s):
        return "structured_complex"
    if parsed.get("class") == "protein" and re.search(r"(?i)\([cgmn]\.", s):
        return "structured_complex"
    if parsed.get("class") in {"protein", "nucleotide"}:
        return "exact_normalized"
    if parsed.get("class") == "nucleotide_event" or re.search(r"(?i)fs|dup|ins|::|/", s):
        return "structured_complex"
    if re.search(r"(?i)amplification|deletion|fusion|rearrang|splice|frameshift|expression|loss[- ]?of[- ]?function|exon", s):
        return "event_level"
    return "unresolved"


def gated_variant_rerank(window, target, aliases=None):
    """Confidence-gated reranking for heterogeneous CIViC variants."""
    adjustment, context, reason = variant_rerank(window, target, aliases)
    group = variant_target_group(target, aliases)
    level = reason["match_level"]
    if group == "exact_normalized":
        # Canonical substitutions are reliably parsed; generic language still
        # has no numeric value but may break an otherwise exact tie.
        return adjustment, context, reason, group, "high"
    if group == "structured_complex":
        # Only an actually aligned complex expression is trusted. Generic
        # mutation language and parser-derived conflicts are ignored.
        if level in {"L1_exact", "L2_attributes"}:
            return adjustment, 0, reason, group, "high"
        return 0, 0, reason, group, "low"
    if group == "event_level":
        if level == "class_only":
            return 3, 0, reason, group, "medium"
        return 0, 0, reason, group, "low"
    return 0, 0, reason, group, "low"


CUES = {
    "PREDICT": r"respond|response|sensitiv|resistan|benefit|efficac|treated with",
    "PROGNOS": r"survival|progression[- ]?free|hazard ratio|prognos|outcome",
    "DIAGNO": r"diagnos|specificity|sensitivity|\bauc\b|\broc\b|predictive value",
    "PREDISPOS": r"germline|familial|inherited|penetrance|odds ratio|susceptib|risk",
    "FUNCTION": r"gain[- ]?of[- ]?function|loss[- ]?of[- ]?function|transform|activity|phosphorylation",
    "ONCOGEN": r"oncogen|transform|tumorigen|driver",
}
NEGATION = re.compile(r"\b(?:not|no|neither|without|failed to|lack(?:ed|s)?)\b", re.I)


def evidence_score(text, evidence_type, anchors):
    value = str(text or "")
    bucket = next((k for k in CUES if str(evidence_type or "").upper().startswith(k)), None)
    if not bucket:
        return 0, {"match_level": "unsupported_type"}
    matches = list(re.finditer(CUES[bucket], value, re.I))
    anchors = [a for a in (norm(x) for x in anchors) if len(a) > 1 and a in norm(value)]
    if not matches or not anchors:
        return 0, {"match_level": "no_relation", "cue": None, "anchors": anchors}
    sentences = re.split(r"(?<=[.!?])\s+", value)
    for sentence in sentences:
        match = re.search(CUES[bucket], sentence, re.I)
        local = [a for a in anchors if a in norm(sentence)]
        if match and local:
            neg = bool(NEGATION.search(sentence[max(0, match.start()-35):match.end()+35]))
            return (-10 if neg else 30), {"match_level": "same_sentence", "cue": match.group(0), "anchors": local, "negated": neg}
    return 15, {"match_level": "window_relation", "cue": matches[0].group(0), "anchors": anchors, "negated": False}


def therapy_score(window, therapy, lexicon=None):
    target = norm(therapy)
    if not target or target == "nan":
        return 0, {"present": False, "match_level": "not_applicable"}
    candidates = [target]
    candidates += [norm(x) for x in re.split(r"[+,/;&]|\band\b|\bwith\b|\bplus\b", target) if norm(x)]
    if lexicon:
        candidates = [lexicon.get(x, x) if isinstance(lexicon, dict) else x for x in candidates]
    observed = window.get("_drugs_u") or window.get("drugs") or []
    observed = {norm(x.get("canon") or x.get("text")) if isinstance(x, dict) else norm(x) for x in observed}
    if lexicon:
        observed = {lexicon.get(x, x) if isinstance(lexicon, dict) else x for x in observed}
    hit = sorted(set(candidates) & observed)
    return (20 if hit else 0), {"present": True, "match_level": "exact" if hit else "none", "matched": hit, "target_norm": candidates}
