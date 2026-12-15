"""Download the six public decimal CICIoV2024 tables and verify source and content digests."""
import hashlib,io,json,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
def fetch(item):
    r=requests.get(item['url'],timeout=90);r.raise_for_status();b=r.content
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==item['git_blob_sha1']
    if item['url'].lower().endswith('.zip'):
        with zipfile.ZipFile(io.BytesIO(b)) as z:b=z.read(next(n for n in z.namelist() if n.lower().endswith('benign.csv')))
    assert hashlib.sha256(b).hexdigest()==item['sha256']
    dest=ROOT/'data'/'ciciov';dest.mkdir(exist_ok=True,parents=True)
    (dest/item['file']).write_bytes(b)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:list(p.map(fetch,json.loads((ROOT/'sources'/'ciciov.json').read_text())))
