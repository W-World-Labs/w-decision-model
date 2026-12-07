"""Fetch pinned governance corpora; alternate mirrors/ontology versions are not duplicated."""
import argparse
import concurrent.futures
import hashlib
import gzip
import json
from pathlib import Path
import shutil
import time
import urllib.request
from huggingface_hub import snapshot_download, hf_hub_download

HF_SOURCES={
 'fineweb':('HuggingFaceFW/fineweb-edu-llama3-annotations','72df4c92fb1b48beceb16016e8f695ec40a6c3a5',['data/*.parquet','README.md']),
 'cci':('BAAI/CCI3-HQ-Annotation-Benchmark','4684f32b9f8596bc467c2d40e86efa322130b4bb',['data.jsonl','README.md']),
 'pii':('gretelai/synthetic_pii_finance_multilingual','7b844d16738527a04264f50214cb426a4cea0897',['data/train-*.parquet','data/test-*.parquet','README.md'])}
REDOC='ccfb54f5ddf5836027c87badda10f6dfc56efaac'


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--pilot-raw',type=Path,required=True);args=p.parse_args();root=args.output;root.mkdir(parents=True,exist_ok=True)
 sources=[]
 for name,(repo,rev,patterns) in HF_SOURCES.items():
  snapshot_download(repo,repo_type='dataset',revision=rev,allow_patterns=patterns,local_dir=root/name)
  sources.append(dict(name=name,repo=repo,revision=rev,patterns=patterns))
 ontology_revision='7985b4e0371e6c61a756feb41b7b27becf71c666'
 ontology=hf_hub_download('thunlp/docred','data/rel_info.json.gz',repo_type='dataset',revision=ontology_revision)
 (root/'redoc').mkdir(exist_ok=True)
 (root/'redoc/rel_info.json').write_bytes(gzip.decompress(Path(ontology).read_bytes()))
 sources.append(dict(repo='thunlp/docred',revision=ontology_revision,file='data/rel_info.json.gz',purpose='Public relation ontology only'))
 urls=[]
 for task in ['CTA','CPA']:
  for split in ['training','validation','test']:
   name=f'{task}_{split}_schemaorg.zip';urls.append((root/'sotab'/name,'https://data.dws.informatik.uni-mannheim.de/structureddata/sotab/v2/'+name))
 for split in ['train','dev','test']:
  name=split+'_revised.json';urls.append((root/'redoc'/name,f'https://raw.githubusercontent.com/tonytan48/Re-DocRED/{REDOC}/data/{name}'))
 def fetch(item):
  path,url=item;path.parent.mkdir(exist_ok=True,parents=True)
  if not path.exists():
   for attempt in range(3):
    try:
     with urllib.request.urlopen(url,timeout=60) as response,path.with_suffix(path.suffix+'.part').open('wb') as dest:shutil.copyfileobj(response,dest,1024*1024)
     path.with_suffix(path.suffix+'.part').replace(path);break
    except Exception:
     if attempt==2:raise
     time.sleep(20)
  print('Fetched',path.name,path.stat().st_size,flush=True)
  return dict(path=str(path.relative_to(root)),url=url,sha256=hashlib.file_digest(path.open('rb'),'sha256').hexdigest())
 with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:sources+=list(pool.map(fetch,urls))
 for name in ['50pair.zip','raha-revision.txt']:
  shutil.copy2(args.pilot_raw/name,root/name)
 for name in ['beers','flights','hospital']:shutil.copytree(args.pilot_raw/name,root/'raha'/name,dirs_exist_ok=True)
 files={str(f.relative_to(root)):dict(bytes=f.stat().st_size,sha256=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()) for f in root.rglob('*') if f.is_file() and '.cache' not in f.parts and f.name!='source-manifest.json'}
 (root/'source-manifest.json').write_text(json.dumps(dict(sources=sources,files=files,scope='SOTAB v2 Schema.org CTA+CPA, WDC 50% corner-case large train with unseen test, three Raha tables, all canonical HF shards; duplicate language/combined PII mirrors and DBpedia alternate labels omitted.'),indent=2))
 print('Sources verified',len(files),flush=True)


if __name__=='__main__':main()
