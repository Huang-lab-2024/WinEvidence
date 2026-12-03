import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def build_windows(sentences_path, mentions_path, output_path):
    mentions = {(str(row["pmid"]), str(row["sid"])): row for row in read_jsonl(mentions_path)}
    articles = defaultdict(list)
    seen = set()
    for row in read_jsonl(sentences_path):
        pmid, sid = str(row.get("pmid") or ""), str(row.get("sid") or "")
        if not pmid or not sid or (pmid, sid) in seen:
            continue
        seen.add((pmid, sid))
        articles[pmid].append((row, mentions.get((pmid, sid), {})))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as output:
        for pmid, rows in articles.items():
            for start, (sentence, _) in enumerate(rows):
                scope = str(sentence.get("scope") or "UNKNOWN").upper()
                for length in (1, 2, 3):
                    chunk = rows[start:start + length]
                    if len(chunk) != length or any(str(s.get("scope") or "UNKNOWN").upper() != scope for s, _ in chunk):
                        break
                    entities = {}
                    for field, target in (("gene_hits", "genes"), ("variant_hits", "variants"), ("disease_hits", "diseases"), ("drug_hits", "drugs")):
                        values = [hit for _, mention in chunk for hit in mention.get(field, []) or []]
                        if field == "variant_hits":
                            entities[target] = values
                        else:
                            entities[target] = list(dict.fromkeys(str(hit.get("canon") or hit.get("text") or "") for hit in values if hit.get("canon") or hit.get("text")))
                    record = {
                        "pmid": pmid,
                        "span": [str(chunk[0][0]["sid"]), str(chunk[-1][0]["sid"])],
                        "n_sents": length,
                        "text_join": " ".join(str(s.get("text") or "") for s, _ in chunk),
                        "window_scope": scope,
                        **entities,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sents", required=True)
    parser.add_argument("--mentions", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(f"Candidate windows: {build_windows(args.sents, args.mentions, args.out)}")


if __name__ == "__main__":
    main()
