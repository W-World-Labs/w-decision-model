"""Small public governance diagnostic: WDC matching/types and Raha error detection."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import zipfile


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def partition(key):
    value=int(digest(key)[:8],16)%100
    return 'train' if value<70 else 'dev' if value<80 else 'calibration' if value<90 else 'test'


def example(ident,task,state,question,criteria,label,groups):
    return dict(id=ident,task=task,state=state,questions={'decision':dict(type='choice',instructions=question,criteria=criteria)},gold={'decision':label},groups=groups)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--raw',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    pools={s:[] for s in ['train','dev','calibration','test']};sources={}
    with zipfile.ZipFile(args.raw/'50pair.zip') as z:
        def read(suffix):
            name=next(n for n in z.namelist() if n.endswith(suffix))
            return [json.loads(l) for l in gzip.decompress(z.read(name)).splitlines()]
        train=read('000un_train_large.json.gz');valid=read('000un_valid_large.json.gz');test=read('100un_gs.json.gz')
    # Stronger than the official offer split: reserve entire product clusters for dev/cal.
    # Test is the publisher's 100%-unseen-products variant.
    seen_test={str(r['cluster_id_'+side]) for r in test for side in ['left','right']}
    def product_split(cluster):
        return 'test' if str(cluster) in seen_test else partition('wdc:'+str(cluster))
    offers={};dropped=0
    for origin,records in [('train',train),('valid',valid),('test',test)]:
        for r in records:
            parts=[product_split(r['cluster_id_'+s]) for s in ['left','right']]
            # Do not turn publisher validation/test offers into training records.
            if parts[0]!=parts[1] or (origin!='train' and parts[0]=='train') or (origin!='test' and parts[0]=='test'):
                dropped+=1;continue
            split=parts[0]
            state={s:{k:r.get(k+'_'+s) for k in ['title','description','brand','price','priceCurrency']} for s in ['left','right']}
            # Explicit bounded excerpts, retained in the manifest; never silent tokenizer truncation.
            for side in state:
                for k,v in state[side].items():
                    if isinstance(v,str):state[side][k]=v[:900]
            groups=['wdc:'+str(r['cluster_id_'+s]) for s in ['left','right']]
            pools[split].append(example('wdc-'+r['pair_id'],'entity_match',state,'Do these offers describe the same product identity and variant? Price or seller differences alone do not imply different products.',{'same':'Same product and variant.','different':'Different products or variants.'},'same' if r['label'] else 'different',groups))
            for side in ['left','right']:offers[str(r['id_'+side])]=(split,state[side],groups[['left','right'].index(side)])
    types={'title':'Product name or title.','description':'Product descriptive text.','brand':'Brand name.','price':'Offer price amount.','priceCurrency':'Currency of the offer price.'}
    for oid,(split,offer,group) in sorted(offers.items()):
        for field,value in offer.items():
            if not value:continue
            pools[split].append(example(f'type-{oid}-{field}','field_type',{'value':value},'Which field best describes this product attribute value?',types,field,[group]))
    for name,key in [('beers','brewery_id'),('flights','flight'),('hospital','provider_number')]:
        folder=args.raw/name
        with (folder/'dirty.csv').open() as f:dirty=list(csv.DictReader(f))
        with (folder/'clean.csv').open() as f:clean=list(csv.DictReader(f))
        assert len(dirty)==len(clean)
        for i,(d,c) in enumerate(zip(dirty,clean)):
            assert len(d)==len(c) and next(iter(d.values()))==next(iter(c.values()))
            canonical_key=list(c.values())[list(d).index(key)]
            group='raha:'+name+':'+canonical_key;split=partition(group)
            for (field,observed),(_,correct) in zip(d.items(),c.items()):
                if field in ['index','tuple_id','id','brewery_id','provider_number','src']:continue
                state={'dataset':name,'row':d,'field':field,'value':observed}
                pools[split].append(example(f'raha-{name}-{i}-{field}','cell_error',state,'Does this cell need correction or canonicalization under this dataset convention? Infer from row context; N/A in beers is missing, beer ounces use a plain number without the oz suffix. Keep legitimate values unchanged.',{'keep':'Already matches the reference canonical value.','repair':'Needs correction or canonicalization.'},'keep' if observed==correct else 'repair',[group]))
    rng=random.Random(3407);counts={};hashes={};selected_groups={};labels={}
    for split,pool in pools.items():
        picked=[];counts[split]={};labels[split]={}
        for task in ['entity_match','field_type','cell_error']:
            by_label={}
            for r in pool:
                if r['task']==task:by_label.setdefault(r['gold']['decision'],[]).append(r)
            cap=1000 if split=='train' else 100
            task_rows=[]
            for label,rows in sorted(by_label.items()):
                rng.shuffle(rows);task_rows+=rows[:cap//len(by_label)]
            counts[split][task]=len(task_rows)
            assert len(task_rows)>=40,(split,task,len(task_rows))
            labels[split][task]={l:sum(r['gold']['decision']==l for r in task_rows) for l in by_label}
            picked+=task_rows
        rng.shuffle(picked);selected_groups[split]={g for r in picked for g in r['groups']}
        path=out/f'{split}.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in picked));hashes[split]=hashlib.sha256(path.read_bytes()).hexdigest()
    for s,groups in selected_groups.items():
        for t,other in selected_groups.items():
            if s!=t:assert not groups&other,(s,t)
    for p in sorted(args.raw.rglob('*')):
        if p.is_file():sources[str(p.relative_to(args.raw))]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(counts=counts,labels=labels,sha256=hashes,source_sha256=sources,raha_revision=(args.raw/'raha-revision.txt').read_text().strip(),
        sources=['https://github.com/BigDaMa/raha','https://webdatacommons.org/largescaleproductcorpus/wdc-products/index.html'],
        split_policy='WDC cluster-disjoint with publisher unseen test; Raha brewery/flight/provider groups disjoint. No cross-split source group.',
        scope='Balanced small diagnostic, not full benchmarks or production prevalence. WDC field types weakly supervised from original attribute keys; ambiguous standalone values remain possible. Raha reference differences may require unavailable external knowledge.',
        excerpt_limit_chars_per_wdc_field=900,wdc_cross_split_pairs_dropped=dropped,
        training_scope='Decision head and language LoRA only; generation joint training not implemented.')
    (out/'data-manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(counts,indent=2))


if __name__=='__main__':main()
