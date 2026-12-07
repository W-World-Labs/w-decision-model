"""Freeze 5,000 FineWeb source candidates on the owned host, without labels.

Source text remains unchanged; admission rejects unsuitable whole documents.
Domains are split before annotation. No source text is printed or saved on Mac.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime,timezone
import hashlib
import heapq
import itertools
import json
from pathlib import Path
import re
import time
from urllib.parse import urlparse
from urllib.request import urlopen
import unicodedata


def digest(value):return hashlib.sha256(value.encode()).hexdigest()
def compact(value):return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def checksum(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def get_json(url):
    for attempt in range(3):
        try:
            with urlopen(url,timeout=45) as r:return json.load(r)
        except Exception:
            if attempt==2:raise
            time.sleep(2)


class NearDuplicates:
    """Exact lexical Jaccard over hashed five-word shingles, bounded to admitted rows.

    Uses an inverted index rather than a probabilistic MinHash dependency for
    this 5,000-document bank. It does not detect semantic paraphrases.
    """
    threshold=.85

    def __init__(self):
        self.postings=defaultdict(list);self.sizes=[];self.identifiers=[]

    def add(self,text,identifier):
        words=re.findall(r'\w+',text.casefold())
        shingles={hashlib.blake2b(' '.join(words[i:i+5]).encode(),digest_size=16).digest() for i in range(max(1,len(words)-4))}
        overlaps=Counter(i for word in shingles for i in self.postings.get(word,()))
        for index,intersection in overlaps.most_common():
            similarity=intersection/(len(shingles)+self.sizes[index]-intersection)
            if similarity>=self.threshold:return dict(representative=self.identifiers[index],jaccard=similarity)
        index=len(self.sizes);self.sizes.append(len(shingles));self.identifiers.append(identifier)
        for word in shingles:self.postings[word].append(index)
        return None


def main(args):
    from datasets import load_dataset
    root=args.output;root.mkdir(parents=True,exist_ok=False)
    repo='HuggingFaceFW/fineweb';info=get_json('https://huggingface.co/api/datasets/'+repo);revision=info['sha']
    tree=get_json('https://huggingface.co/api/datasets/'+repo+'/tree/'+revision+'/sample/10BT')
    shards=[x for x in tree if x['path'].endswith('.parquet')];assert shards
    (root/'source-revision.json').write_text(json.dumps(dict(repo=repo,revision=revision,shards=shards,license='ODC-By-1.0; original webpage rights separate'),indent=2)+'\n')
    accepted=[];seen=set();identifiers=set();prefixes=set();domains=Counter();reasons=Counter();scanned=0;started=time.monotonic();reservoir=[];near=NearDuplicates()
    used=sorted(shards,key=lambda s:digest('mind-fineweb-v2:'+s['path']))[:8]
    per_shard=args.max_scan//len(used);capacity=args.count*4
    raw=root/'raw.jsonl';queue=root/'review-queue.jsonl';rejected=root/'rejections.jsonl'
    with raw.open('w') as captured,queue.open('w') as bank,rejected.open('w') as excluded:
        for shard in used:
            uri='hf://datasets/'+repo+'@'+revision+'/'+shard['path']
            stream=load_dataset('parquet',data_files={'train':[uri]},split='train',streaming=True)
            for row_index,row in enumerate(itertools.islice(stream,per_shard)):
                if time.monotonic()-started>1800:raise TimeoutError('bounded_collection_window')
                scanned+=1;text=row.get('text');url=row.get('url','');domain=urlparse(url).hostname or ''
                identifier=str(row.get('id') or digest(url+'\n'+str(row_index)))
                reason=None
                if not isinstance(text,str) or not 350<=len(text)<=4000:reason='whole_document_length'
                elif not domain or urlparse(url).scheme not in ('http','https'):reason='source_url'
                elif '\x00' in text or '\ufffd' in text:reason='encoding'
                elif row.get('language') not in (None,'en') or float(row.get('language_score',1))<.95:reason='language'
                elif sum(c.isalnum() for c in text)/len(text)<.5:reason='low_text_fraction'
                if reason:
                    reasons[reason]+=1;excluded.write(compact(dict(id=identifier,reason=reason,shard=shard['path'],row_index=row_index))+'\n');continue
                source=dict(url=url,domain=domain,dataset=repo,revision=revision,shard=shard['path'],row_index=row_index,upstream_id=identifier,date=row.get('date'),file_path=row.get('file_path'))
                rank=int(digest('mind-fineweb-v2:'+shard['path']+':'+str(row_index)+':'+identifier),16)
                item=(-rank,scanned,source,row)
                dropped=heapq.heappushpop(reservoir,item) if len(reservoir)>=capacity else None
                if len(reservoir)<capacity:heapq.heappush(reservoir,item)
                if dropped:
                    reasons['reservoir_rank']+=1;excluded.write(compact(dict(id=dropped[2]['upstream_id'],reason='reservoir_rank',shard=dropped[2]['shard'],row_index=dropped[2]['row_index']))+'\n')
            print(compact(dict(phase='sampling',scanned=scanned,candidates=len(reservoir),seconds=time.monotonic()-started)),flush=True)
        for _,_,source,row in sorted(reservoir,key=lambda item:(-item[0],item[1])):
            text=row['text'];identifier=source['upstream_id'];domain=source['domain']
            normalized=unicodedata.normalize('NFC',re.sub(r'\s+',' ',text)).strip();content=digest(normalized);prefix=digest(normalized[:512])
            reason=None;duplicate=None
            if len(accepted)>=args.count:reason='bank_capacity'
            elif identifier in identifiers:reason='duplicate_identifier'
            elif content in seen or prefix in prefixes:reason='exact_or_prefix_duplicate'
            elif domains[domain]>=20:reason='domain_cap'
            else:
                duplicate=near.add(normalized,identifier)
                if duplicate:reason='near_duplicate'
            if reason:
                reasons[reason]+=1;excluded.write(compact(dict(id=identifier,reason=reason,duplicate=duplicate,shard=source['shard'],row_index=source['row_index']))+'\n');continue
            seen.add(content);identifiers.add(identifier);prefixes.add(prefix);domains[domain]+=1
            group='fineweb-domain:'+domain;bucket=int(digest('mind-fineweb-v1:'+domain)[:8],16)%10
            split='train' if bucket<7 else 'dev' if bucket==7 else 'calibration' if bucket==8 else 'test'
            record=dict(id='fineweb:'+identifier,group_id=group,document_id='fineweb:'+identifier,split=split,state=dict(text=text),input_sha256=digest(text),normalized_sha256=content,source=source)
            captured.write(compact(dict(source=source,upstream=row))+'\n');bank.write(compact(record)+'\n');accepted.append(record)
            if len(accepted)%100==0:
                bank.flush();captured.flush();status=dict(phase='deduplication',accepted=len(accepted),target=args.count,scanned=scanned,rejected=dict(reasons),domains=len(domains),seconds=time.monotonic()-started)
                temp=root/'progress.partial';temp.write_text(compact(status)+'\n');temp.replace(root/'progress.json');print(compact(status),flush=True)
    assert len(accepted)==args.count
    split_groups={};split_hashes={}
    for row in accepted:
        assert split_groups.setdefault(row['group_id'],row['split'])==row['split']
        assert split_hashes.setdefault(row['normalized_sha256'],row['split'])==row['split']
    counts=Counter(row['split'] for row in accepted)
    (root/'split-registry.json').write_text(compact(dict(policy='domain_hash_before_annotation',groups=split_groups,content_hashes=split_hashes))+'\n')
    manifest=dict(protocol_id='mind-fineweb-source-bank-v1',collection_version=2,privacy='private',created_utc=datetime.now(timezone.utc).isoformat(),source=dict(repo=repo,revision=revision,config='sample-10BT',used_shards=used),
        label_tier='unlabelled_raw_candidates',counts=dict(counts),review_queue_counts=dict(counts),records=len(accepted),scanned=scanned,excluded=dict(reasons),domains=len(domains),
        group_overlap_count=0,sampling=dict(policy='seeded_hash_reservoir_over_equal_shard_windows',seed='mind-fineweb-v2',rows_per_shard=per_shard,reservoir_capacity=capacity),
        deduplication=dict(policy='exact_prefix_and_global_lexical_jaccard_before_annotation',word_shingle=5,threshold=near.threshold,scope='all admitted domains and splits'),
        files={p.name:dict(bytes=p.stat().st_size,sha256=checksum(p)) for p in root.iterdir() if p.is_file()},
        limitations=['FineWeb has no knowledge-graph gold labels; candidates are not training-approved.', 'Seeded sample of bounded shard prefixes, not a globally representative benchmark.', 'Lexical near-duplicate removal does not detect semantic paraphrases or all same-event reports.', 'All source text unchanged; rejected documents are logged, not truncated into positives.', 'Public benchmark pretraining overlap unknown.', 'Private research/backup; retain ODC-By attribution and original source URLs, no blanket webpage redistribution rights inferred.'])
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(compact(dict(status='frozen',records=len(accepted),counts=counts,manifest_sha256=checksum(root/'manifest.json'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=5000);p.add_argument('--max-scan',type=int,default=100000)
    args=p.parse_args();assert args.count==5000;main(args)
