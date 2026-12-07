"""Freeze complete training records and an exact-state-disjoint evaluation set.

SOTAB gets bounded unlabeled table context; all target-column values/frequencies
remain intact. Overlapping evaluation units are quarantined, not silently lost.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import zipfile
from governance_common import compact, prompt, generation_output, MAX_LENGTH


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--tokenizer', help='Run tokenizer context preflight before freezing files.')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    tokenizer=None
    token_checks=Counter()
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(args.tokenizer)
        assert tokenizer.backend_tokenizer.model.__class__.__name__=='BPE', 'Byte bound requires the pinned BPE tokenizer.'
    source=json.loads((args.data/'data-manifest.json').read_text())
    assert not any(k.startswith('wdc-offer:') for k in source.get('overlap_examples',{})), 'WDC offer overlap needs separate investigation.'
    db=sqlite3.connect(args.output/'audit.sqlite')
    db.execute('CREATE TABLE states (digest TEXT PRIMARY KEY, split TEXT)')
    db.execute('CREATE TABLE groups_seen (name TEXT PRIMARY KEY, split TEXT)')
    archives={};names={};last={}
    counts={};quarantined={};hashes={}
    for split,origin in [('train','training'),('dev','validation'),('test','test')]:
        counts[split]=Counter();quarantined[split]=Counter();rejected_units=set()
        def records():
            for line in (args.data/(split+'.jsonl')).open():
                r=json.loads(line)
                if r['task'] in ('column_type','column_relation'):
                    task='CTA' if r['task']=='column_type' else 'CPA';key=(task,origin)
                    if key not in archives:
                        z=zipfile.ZipFile(args.raw/'sotab'/f'{task}_{origin}_schemaorg.zip');archives[key]=z
                        names[key]={Path(n).name:n for n in z.namelist() if n.endswith('.gz')}
                    table=r['source_group'].split(':',2)[2]
                    if last.get('table')!=(key,table):
                        context=[]
                        with archives[key].open(names[key][table]) as f,gzip.GzipFile(fileobj=f) as g:
                            for i in range(3):
                                raw=g.readline()
                                if not raw:break
                                row=json.loads(raw)
                                context.append({k:(v[:128] if isinstance(v,str) else compact(v)[:128] if isinstance(v,(list,dict)) else v)
                                                for k,v in list(row.items())[:8]})
                        last.update(table=(key,table),context=context)
                    r['state']['table_context']=last['context']
                    r['state']['target_column']=r['id'].rsplit('-',2)[1]
                yield r
        # State hashes ignore IDs and labels. Reserve train first, then dev, then test.
        # If any window overlaps, quarantine its whole evaluation unit.
        for r in records():
            state=compact(r['state']);digest=hashlib.sha256(state.encode()).hexdigest()
            found=db.execute('SELECT split FROM states WHERE digest=?',(digest,)).fetchone()
            found_group=db.execute('SELECT split FROM groups_seen WHERE name=?',(r['source_group'],)).fetchone()
            if (found and found[0]!=split) or (found_group and found_group[0]!=split):
                rejected_units.add(r['unit_id'])
            elif split=='train':
                db.execute('INSERT OR IGNORE INTO states VALUES (?,?)',(digest,split))
                db.execute('INSERT OR IGNORE INTO groups_seen VALUES (?,?)',(r['source_group'],split))
        db.commit()
        with (args.output/(split+'.jsonl')).open('w') as accepted,(args.output/(split+'-quarantine.jsonl')).open('w') as rejected:
            for r in records():
                if r['unit_id'] in rejected_units:
                    rejected.write(compact({'reason':'input state or source group overlaps an earlier split; complete unit excluded','record':r})+'\n')
                    quarantined[split][r['task']]+=1
                else:
                    if tokenizer is not None:
                        prefix=prompt(r,tokenizer)
                        target=compact(generation_output(r))+tokenizer.eos_token
                        input_bound=len(prefix.encode());total_bound=input_bound+len(target.encode())
                        if input_bound>MAX_LENGTH-2048 or total_bound>MAX_LENGTH:
                            n=len(tokenizer(prefix,add_special_tokens=False)['input_ids'])
                            m=len(tokenizer(target,add_special_tokens=False)['input_ids'])
                            assert n<MAX_LENGTH-2048 and n+m<=MAX_LENGTH, (r['id'],n,m)
                            token_checks['exact_token_checks']+=1
                        else:token_checks['byte_bound_checks']+=1
                    accepted.write(compact(r)+'\n');counts[split][r['task']]+=1
                    if split!='train':
                        digest=hashlib.sha256(compact(r['state']).encode()).hexdigest()
                        db.execute('INSERT OR IGNORE INTO states VALUES (?,?)',(digest,split))
                        db.execute('INSERT OR IGNORE INTO groups_seen VALUES (?,?)',(r['source_group'],split))
        db.commit()
        hashes[split]=hashlib.file_digest((args.output/(split+'.jsonl')).open('rb'),'sha256').hexdigest()
        print(split,'accepted',dict(counts[split]),'quarantined',dict(quarantined[split]),flush=True)
    for z in archives.values():z.close()
    db.close()
    assert counts['train']==source['counts']['train'], 'Audit must retain every valid training record.'
    manifest={**source,'counts':counts,'sha256':hashes,'quarantined_windows':quarantined,
        'token_preflight':dict(token_checks),'pre_audit_counts':source['counts'],'state_overlap_count':0,'group_overlap_count':0,'pre_audit_group_overlap_count':source['group_overlap_count'],
        'pre_audit_overlap_examples':source.get('overlap_examples',{}),'overlap_examples':{},
        'table_context':'Up to first three unlabeled rows, first eight columns, 128-character context excerpts; every projected target value and frequency retained.',
        'evaluation_overlap_policy':'Preserve all training records. Quarantine whole held-out units whose input state or source group occurs in an earlier split. Report custom decontaminated evaluation, not an unchanged official score.',
        'source_manifest_sha256':hashlib.sha256((args.data/'data-manifest.json').read_bytes()).hexdigest()}
    (args.output/'data-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('AUDIT_OK',flush=True)


if __name__=='__main__':main()
