import concurrent.futures, hashlib, io, json, time, zipfile
from pathlib import Path
import requests
p=Path(__file__).resolve().parent/"data"
p.mkdir(exist_ok=True)
root="https://api.github.com/repos/sali446/CICIoV2024/contents"
def get(url):
    for attempt in range(4):
        r=requests.get(url,timeout=60)
        if r.ok: return r
        time.sleep(1+attempt)
    r.raise_for_status()
items=[i for i in get(root).json() if i["name"].startswith("decimal_") and (i["name"].endswith(".csv") or i["name"].endswith(".csv.zip"))]
assert len(items)==6
def fetch(i):
    b=get(i["download_url"]).content
    assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==i["sha"]
    n=i["name"]
    if n.endswith(".zip"):
        z=zipfile.ZipFile(io.BytesIO(b))
        b=z.read(next(k for k in z.namelist() if k.lower().endswith("benign.csv")))
        n=n[:-4]
    (p/n).write_bytes(b)
    print(n, len(b),b[:180],flush=True)
    return {"file":n,"git_blob_sha1":i["sha"],"url":i["download_url"],"sha256":hashlib.sha256(b).hexdigest()}
expected={f["file"]: f for f in json.loads((Path(__file__).resolve().parent/"source_manifest.json").read_text())}
m=list(concurrent.futures.ThreadPoolExecutor(3).map(fetch,items))
assert all(f["sha256"]==expected[f["file"]]["sha256"] and f["git_blob_sha1"]==expected[f["file"]]["git_blob_sha1"] for f in m), "Source checksum mismatch"
(p/"source_manifest.json").write_text(json.dumps(m,indent=2))
