"""Paired source-group bootstrap for pilot accuracy changes (not DI scores)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--data',type=Path,required=True)
    args=ap.parse_args()
    load=lambda path:[json.loads(line) for line in path.read_text().splitlines()]
    groups={r['id']:r['group_key'] for r in load(args.data/'test.jsonl')}
    before=load(args.run/'before-predictions.jsonl')
    after=load(args.run/'after_uncalibrated-predictions.jsonl')
    assert len(before)==len(after)
    tasks=defaultdict(lambda:defaultdict(list))
    for a,b in zip(before,after):
        assert all(a[k]==b[k] for k in ['id','task','type','label','target'])
        pred=lambda x:max(range(len(x['probabilities'])),key=x['probabilities'].__getitem__)
        tasks[a['task']][groups[a['id']]].append(int(pred(b)==b['label'])-int(pred(a)==a['label']))
    result={}
    rng=random.Random(3407)
    for task,group in tasks.items():
        values=list(group.values())
        draws=[]
        for _ in range(2000):
            sampled=[rng.choice(values) for _ in values]
            draws.append(sum(map(sum,sampled))/sum(map(len,sampled)))
        draws.sort()
        result[task]={'accuracy_delta':sum(map(sum,values))/sum(map(len,values)),
                      'paired_group_bootstrap_95_percentile_interval':[draws[49],draws[1949]],
                      'source_groups':len(values),'decisions':sum(map(len,values))}
    report={'scope':'fixed pilot samples; per-task unadjusted intervals; not full DI or a multi-seed result',
            'replicates':2000,'seed':3407,'tasks':result}
    (args.run/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
