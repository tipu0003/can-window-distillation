"""Fetch research traffic tables, retain exact byte ranges and versioned provenance."""
import hashlib, json, re, zipfile, time
from pathlib import Path
from urllib.parse import quote, unquote
from concurrent.futures import ThreadPoolExecutor
import requests
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'
D.mkdir(exist_ok=True)
def get(url,**kwargs):
    for attempt in range(4):
        try:
            r=requests.get(url,timeout=(18,90),**kwargs);r.raise_for_status();return r
        except requests.RequestException:
            if attempt==3:raise
            time.sleep(2**attempt)
def obtain(spec):
    name,path,url,limit=spec
    dest=D/name
    if limit:
        with get(url,headers={'Range':f'bytes=0-{limit-1}','Accept-Encoding':'identity'},stream=True) as r:
            data=bytearray()
            for chunk in r.iter_content(1<<18):
                data.extend(chunk)
                if len(data)>=limit:break
            raw=bytes(data[:limit])
            raw=raw[:raw.rfind(b'\n')+1]
    else:
        raw=get(url).content
    assert len(raw)>128 and b',' in raw[:600] and b'<html' not in raw[:200].lower(),(name,raw[:50])
    dest.write_bytes(raw)
    print(name,len(raw),raw.count(b'\n'),flush=True)
    return dict(name=name,source=path,url=url,bytes=len(raw),requested_prefix_bytes=limit,sha256=hashlib.sha256(raw).hexdigest())
def network_sources():
    repo='bencorn/CIC-IoT-2023'
    rev='dac6afc7c1f6242202abf6059932e4c4d166e662'
    j=get(f'https://huggingface.co/api/datasets/{repo}/revision/{rev}').json()
    names=[s['rfilename'] for s in j['siblings'] if s['rfilename'].startswith('CSV/CSV/') and s['rfilename'].endswith('.pcap.csv')]
    groups={}
    for n in sorted(names):groups.setdefault(n.split('/')[2],[]).append(n)
    use=[n for g,files in groups.items() for n in (files if g=='Benign_Final' else files[:1])]
    print('CIC source groups',list(groups),flush=True)
    spec=[('iot_'+n.split('/')[-1],n,'https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/'+quote(n),33554432 if 'Benign_Final' in n else 4194304) for n in use]
    # Complete files, subsequently identified by published partition sizes.
    for n in ('train.csv','test.csv'):
        repo2='Mireu-Lab/UNSW-NB15';rev2='3eb02c4a0a29866b7abcb5ef77c45cf4fcc8f6b0'
        spec.append(('unsw_'+n,n,f'https://huggingface.co/datasets/{repo2}/resolve/{rev2}/{n}',0))
    with ThreadPoolExecutor(6) as ex: rows=list(ex.map(obtain,spec))
    (D/'network_sources.json').write_text(json.dumps(rows,indent=2))
def hcrl():
    from bs4 import BeautifulSoup
    url='https://ocslab.hksecurity.net/Datasets/car-hacking-dataset'
    a=BeautifulSoup(get(url).text,'html.parser')
    links=[unquote(v.get('href','')) for v in a.find_all('a') if 'dropbox.com' in unquote(v.get('href',''))]
    print('Provider data link',links,flush=True)
    if links:
        link=re.search(r'https://(?:www\.)?dropbox\.com/[^& ]+',links[0]).group()
        # A Google redirect can encode the original query string, including the sharing key.
        from urllib.parse import urlsplit,parse_qs,urlunsplit,urlencode
        outer=a.find('a',href=lambda u:u and 'dropbox.com' in unquote(u)).get('href')
        candidate=parse_qs(urlsplit(outer).query).get('q',[outer])[0]
        u=urlsplit(candidate);q=parse_qs(u.query);q['dl']=['1']
        link=urlunsplit((u.scheme,u.netloc,u.path,urlencode(q,doseq=True),''))
        print('Retrieving published archive',link,flush=True)
        out=D/'hcrl_provider.zip'
        with get(link,stream=True) as r,out.open('wb') as f:
            for b in r.iter_content(1<<20):f.write(b)
        with zipfile.ZipFile(out) as z:
            print('ARCHIVE',[(n.filename,n.file_size) for n in z.infolist()],flush=True)
        (D/'hcrl_url.txt').write_text(link)
if __name__=='__main__':
    import sys
    {'network':network_sources,'hcrl':hcrl}[sys.argv[1]]()
