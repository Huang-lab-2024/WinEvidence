"""Zero-shot BGE cross-encoder on the frozen comparator queries and windows."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from baseline_dense_biomedical_retrieval import enumerate_windows, load_sentences_by_pmid
from baseline_medcpt_retrieval import rank


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--eval_csv', required=True)
    p.add_argument('--query_source', required=True)
    p.add_argument('--sentences', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--threads', type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    ids = {r['eid'] for r in csv.DictReader(open(args.eval_csv, encoding='utf-8-sig')) if r['status'] != 'no_gold_span'}
    queries = {}
    for line in open(args.query_source, encoding='utf-8'):
        r = json.loads(line)
        if r['eid'] in ids:
            queries[r['eid']] = r
    assert set(queries) == ids, 'Missing frozen queries'
    done = set()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        done = {json.loads(line)['eid'] for line in open(out, encoding='utf-8') if line.strip()}
    todo = [queries[e] for e in sorted(ids) if e not in done]
    if args.limit:
        todo = todo[:args.limit]
    sentences = load_sentences_by_pmid(args.sentences)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True).float().eval()
    started = time.perf_counter()
    with out.open('a', encoding='utf-8') as writer:
        for no, row in enumerate(todo, 1):
            t0 = time.perf_counter()
            windows = enumerate_windows(sentences.get(row['pmid'], []), 3)
            scores = []
            for start in range(0, len(windows), args.batch_size):
                pairs = [[row['query'], w.text] for w in windows[start:start+args.batch_size]]
                inputs = tokenizer(pairs, padding=True, truncation=True, max_length=512, return_tensors='pt')
                with torch.inference_mode():
                    scores.extend(model(**inputs).logits.reshape(-1).float().tolist())
            top = rank(np.asarray(scores), windows, 5) if windows else []
            for item in top:
                item['source'] = 'bge_crossencoder'
            record = {'eid': row['eid'], 'pmid': row['pmid'], 'query': row['query'],
                      'mode': 'bge_crossencoder', 'model': 'BAAI/bge-reranker-large',
                      'candidate_count': len(windows), 'max_length': 512, 'topk': top,
                      'elapsed_seconds': time.perf_counter()-t0}
            writer.write(json.dumps(record, ensure_ascii=False)+'\n'); writer.flush()
            print(f"{no}/{len(todo)} {row['eid']} windows={len(windows)} seconds={record['elapsed_seconds']:.1f}", flush=True)
    print(f'Total seconds: {time.perf_counter()-started:.1f}', flush=True)


if __name__ == '__main__':
    main()
