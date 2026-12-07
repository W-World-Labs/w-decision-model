"""Freeze unused document groups for quota-based, private Mind annotation."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from clean_myworld import POLICY, SPLITS
from prepare_myworld import compact, checksum, digest


def main(args):
    os.umask(0o077)
    parent=json.loads((args.bank/'manifest.json').read_text())
    assert parent['policy']==POLICY and parent['privacy']=='private'
    registry_path=args.bank/'split-registry.json'
    assert checksum(registry_path)==parent['files']['split-registry.json']['sha256']
    registry=json.loads(registry_path.read_text())['groups']
    excluded=set();exclusion_sources=[]
    for bank in args.exclude_bank:
        manifest=json.loads((bank/'manifest.json').read_text());path=bank/'review-queue.jsonl'
        assert checksum(path)==manifest['files']['review-queue.jsonl']['sha256']
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        excluded.update(row['group_id'] for row in rows)
        exclusion_sources.append(dict(bank=str(bank),manifest_sha256=checksum(bank/'manifest.json'),queue_sha256=checksum(path),rows=len(rows)))
    targets=dict(zip(SPLITS,args.targets));selected={};selected_groups={};pool_counts={}
    assert targets['train']>=64 and all(n>=16 for n in targets.values())
    for split,maximum in zip(SPLITS,args.pool_counts):
        available=sorted((digest(POLICY+':'+gid),min(group['members']),gid) for gid,group in registry.items()
                         if group['split']==split and gid not in excluded)
        count=min(maximum,len(available));assert count>=targets[split],('insufficient_unused_groups',split,count)
        pool_counts[split]=count
        for rank,sid,gid in available[:count]:
            selected[sid]=(split,gid,rank);selected_groups[gid]=registry[gid]
    assert not set(selected_groups)&excluded
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[];h=hashlib.sha256();seen=set()
    with (args.bank/'sources.jsonl').open('rb') as source:
        for line in source:
            h.update(line);row=json.loads(line);sid=row['source_id']
            if sid not in selected:continue
            split,gid,rank=selected[sid]
            assert row['dedup_representative'] and row['group_id']==gid and row['split']==split
            assert row['input_sha256']==digest(row['state']['text']) and sid not in seen
            seen.add(sid);row['task_id']='primary-event-actor-date-place-v1';row['cohort_rank']=rank;rows.append(row)
    assert h.hexdigest()==parent['files']['sources.jsonl']['sha256'] and seen==set(selected)
    rows.sort(key=lambda row:(SPLITS.index(row['split']),row['cohort_rank']))
    queue=args.output/'review-queue.jsonl';queue.write_text(''.join(compact(row)+'\n' for row in rows))
    registry_out=args.output/'split-registry.json'
    registry_out.write_text(compact(dict(policy=POLICY,groups=selected_groups))+'\n')
    manifest=dict(protocol_id='mind-myworld-source-bank-v1',privacy='private',policy=POLICY,
        parent_source_bank=str(args.bank),parent_source_bank_manifest_sha256=checksum(args.bank/'manifest.json'),
        parent_source_counts=parent['counts'],review_queue_counts=pool_counts,accepted_targets=targets,
        counts=dict(candidate_documents=len(rows),candidate_groups=len(selected_groups),previously_used_groups_excluded=len(excluded)),
        temporal_cutoffs_unix=parent['temporal_cutoffs_unix'],source_use=parent['source_use'],
        exclusion_sources=exclusion_sources,label_tier='unreviewed',
        selection='Frozen per-split SHA256 group rank; first target-count critic-accepted and student-compatible rows retained. No model-score or completion-time selection.',
        limitations=parent['limitations']+['Fresh document groups relative to every excluded review cohort; source snapshots are from the existing archive, not a new live collection.',
            'Acceptance quotas describe a filtered model-reviewed subset, not the natural source distribution.'],
        implementation_sha256=checksum(Path(__file__)),
        files={p.name:dict(bytes=p.stat().st_size,sha256=checksum(p)) for p in (queue,registry_out)})
    if getattr(args,'review_all',False):
        manifest.pop('accepted_targets')
        manifest['review_targets']=pool_counts
        manifest['selection']='Frozen per-split SHA256 group rank; review every candidate once, retaining all admission/rejection outcomes. No replacement to inflate accepted counts.'
    (args.output/'manifest.json').write_text(compact(manifest)+'\n')
    print('MIND_COHORT_FROZEN',compact(dict(pool_counts=pool_counts,accepted_targets=targets,groups=len(selected_groups),excluded_groups=len(excluded))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--exclude-bank',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pool-counts',type=int,nargs=4,default=(4096,1024,768,1536))
    p.add_argument('--targets',type=int,nargs=4,default=(100,24,16,40))
    p.add_argument('--review-all',action='store_true',help='Freeze a fixed reviewed-record batch instead of accepted quotas.')
    main(p.parse_args())
