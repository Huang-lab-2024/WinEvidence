"""Download the official BGE safetensors weights with visible progress."""
import hashlib
import time
from pathlib import Path
import requests

target = Path(__file__).resolve().parents[2] / 'models' / 'bge-reranker-large' / 'model.safetensors'
partial = target.with_suffix('.partial')
url = 'https://huggingface.co/BAAI/bge-reranker-large/resolve/main/model.safetensors?download=true'
started = time.perf_counter()
with requests.get(url, stream=True, timeout=(20, 120)) as response:
    response.raise_for_status()
    total = int(response.headers['Content-Length'])
    count = 0
    with partial.open('wb') as f:
        for chunk in response.iter_content(8 * 1024 * 1024):
            f.write(chunk); count += len(chunk)
            print(f'{count/1e6:.0f}/{total/1e6:.0f} MB elapsed={time.perf_counter()-started:.0f}s', flush=True)
assert count == total
digest = hashlib.sha256()
with partial.open('rb') as f:
    for chunk in iter(lambda: f.read(8*1024*1024), b''):
        digest.update(chunk)
assert digest.hexdigest() == 'c5ae4e262c60ed2fb507ec587358285377ec36ee0a2e6da029f0534272b06d36'
partial.replace(target)
print('Verified official weight SHA256', flush=True)
