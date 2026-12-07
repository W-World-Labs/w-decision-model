"""Report task and error-class metrics for the balanced governance diagnostic."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    records={r['id']:r for r in map(json.loads,(args.data/'test.jsonl').read_text().splitlines())}
    report={'scope':'Balanced 100-record/task diagnostic; conditional error rates, not production prevalence. One training seed; no full-benchmark claim.','stages':{}}
    for stage in ['before','after_uncalibrated','after_calibrated']:
        predictions=[json.loads(l) for l in (args.run/f'{stage}-predictions.jsonl').read_text().splitlines()]
        assert len(predictions)==len(records) and {x['id'] for x in predictions}==set(records)
        tasks={}
        for task in sorted({r['task'] for r in records.values()}):
            rows=[x for x in predictions if x['task']==task];pairs=[]
            for x in rows:
                labels=sorted(records[x['id']]['questions']['decision']['criteria'])
                assert labels[x['label']]==records[x['id']]['gold']['decision']
                pairs.append((labels[x['label']],labels[max(range(len(labels)),key=x['probabilities'].__getitem__)]))
            metrics={'n':len(pairs),'accuracy':sum(a==b for a,b in pairs)/len(pairs),'classes':{}}
            for label in sorted({a for a,b in pairs}):
                tp=sum(a==b==label for a,b in pairs);fp=sum(a!=label and b==label for a,b in pairs);fn=sum(a==label and b!=label for a,b in pairs)
                metrics['classes'][label]={'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn),'f1':2*tp/(2*tp+fp+fn)}
            metrics['macro_f1']=sum(v['f1'] for v in metrics['classes'].values())/len(metrics['classes'])
            tasks[task]=metrics
        report['stages'][stage]=tasks
    report['training']=json.loads((args.run/'metrics.json').read_text())['training']
    report['reload']=json.loads((args.run/'reload-check.json').read_text())
    (args.run/'governance-summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
