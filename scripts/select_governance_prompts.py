"""Prepare deterministic dev-only prompt probes; freeze zero/few-shot on dev F1."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from governance_common import compact


def rank(row):
    return hashlib.sha256(('3407:'+row['id']).encode()).hexdigest()


def prepare(data,output):
    output.mkdir(parents=True,exist_ok=False)
    candidates=defaultdict(list)
    for line in (data/'dev.jsonl').open():
        r=json.loads(line);pool=candidates[r['task']]
        pool.append((rank(r),r))
        if len(pool)>256:
            pool.sort(key=lambda x:x[0]);del pool[128:]
    rows=[]
    for task,pool in sorted(candidates.items()):
        rows.extend(r for _,r in sorted(pool,key=lambda x:x[0])[:128])
    (output/'dev.jsonl').write_text(''.join(compact(r)+'\n' for r in rows))
    best={}
    for line in (data/'train.jsonl').open():
        r=json.loads(line)
        state={k:v for k,v in r['state'].items() if k!='allowed_relations'} if r['task']=='relation_extraction' else r['state']
        if len(compact(state).encode())>2500 or len(compact(r['output']).encode())>1500:continue
        key=(r['task'],r['gold']['decision'])
        if key not in best or rank(r)<rank(best[key]):best[key]=r
    demonstrations={}
    for task in candidates:
        options=[r for (t,label),r in best.items() if t==task]
        assert len(options)>=2, ('Need two compact training-label examples',task)
        demonstrations[task]=sorted(options,key=rank)[:2]
    (output/'few-shot.json').write_text(json.dumps(demonstrations,ensure_ascii=False,indent=2)+'\n')
    (output/'legacy-selection.json').write_text(json.dumps({t:{'explicit_choices':False} for t in candidates},indent=2)+'\n')
    (output/'selection-manifest.json').write_text(json.dumps(dict(seed=3407,dev_windows_per_task=128,
        source_data_manifest_sha256=hashlib.sha256((data/'data-manifest.json').read_bytes()).hexdigest(),
        policy='Dev-only deterministic window probe; two training examples with distinct labels per task. This is not full test performance.'),indent=2)+'\n')


def freeze(probe,zero,few,legacy_zero=None,legacy_few=None):
    a=json.loads((zero/'summary.json').read_text());b=json.loads((few/'summary.json').read_text())
    assert a['data_sha256']==b['data_sha256'] and not a['complete_test'] and not b['complete_test']
    assert bool(legacy_zero)==bool(legacy_few)
    variants=[('explicit-zero',False,True,a),('explicit-few',True,True,b)]
    if legacy_zero:
        legacy=[json.loads((p/'summary.json').read_text()) for p in (legacy_zero,legacy_few)]
        assert all(x['data_sha256']==a['data_sha256'] and not x['complete_test'] for x in legacy)
        variants=[('legacy-zero',False,False,legacy[0]),*variants,('legacy-few',True,False,legacy[1])]
    demos=json.loads((probe/'few-shot.json').read_text());chosen={};selection={};zero_selection={}
    for task in a['tasks']:
        # Prefer zero-shot on equal quality; then preserve deterministic variant order.
        best=max(variants,key=lambda v:(v[3]['tasks'][task]['macro_f1'],not v[1]))
        name,use_few,explicit,report=best
        if use_few:chosen[task]=demos[task]
        selection[task]={'prompt':'few-shot' if use_few else 'zero-shot','explicit_choices':explicit,'variant':name,
            'dev_macro_f1':report['tasks'][task]['macro_f1'],'candidates':{v[0]:v[3]['tasks'][task]['macro_f1'] for v in variants}}
        z=max((v for v in variants if not v[1]),key=lambda v:v[3]['tasks'][task]['macro_f1'])
        zero_selection[task]={'explicit_choices':z[2],'variant':z[0],'dev_macro_f1':z[3]['tasks'][task]['macro_f1']}
    (probe/'frozen-demonstrations.json').write_text(json.dumps(chosen,ensure_ascii=False,indent=2)+'\n')
    (probe/'frozen-selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    (probe/'frozen-zero-selection.json').write_text(json.dumps(zero_selection,indent=2)+'\n')
    print(json.dumps(selection,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--data',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    b=sub.add_parser('freeze');b.add_argument('--probe',type=Path,required=True);b.add_argument('--zero',type=Path,required=True);b.add_argument('--few',type=Path,required=True)
    b.add_argument('--legacy-zero',type=Path);b.add_argument('--legacy-few',type=Path)
    args=p.parse_args()
    if args.command=='prepare':prepare(args.data,args.output)
    else:freeze(args.probe,args.zero,args.few,args.legacy_zero,args.legacy_few)
