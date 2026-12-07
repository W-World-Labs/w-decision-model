"""Summarize the frozen selection, held-out results and observed GPU throughput."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import statistics


def interval(before,after):
    assert len(before)==len(after) and before
    changes=[b-a for a,b in zip(before,after)];rng=random.Random(3407)
    means=sorted(statistics.mean(rng.choices(changes,k=len(changes))) for _ in range(2000))
    return {'mean_change':statistics.mean(changes),'paired_bootstrap_95_percent':[means[50],means[1949]],'n':len(changes)}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('--gpu',type=Path,required=True);args=parser.parse_args()
    root=args.run;selection=json.loads((root/'selection.json').read_text());best=selection['selected']
    final=json.loads((root/'final.json').read_text());before=final['baseline'];after=final[best]
    output={'selected':best,'baseline':before,'selected_test':after,'teacher_games':final['teacher_games'],
        'scope':'single seed; existing text diagnostic subset and fresh synthetic visual test; not Decision Index or proof of SOTA'}
    runs=[]
    for name in ('baseline',best):
        runs.append(json.loads((root/f'final-{name}'/'model-games.json').read_text()))
    assert [r['seed'] for r in runs[0]]==[r['seed'] for r in runs[1]]
    latencies=sorted(t['seconds'] for r in runs[1] for t in r['trace'])
    output['game_decision_and_drop_seconds']={'median':statistics.median(latencies),'p95':latencies[min(len(latencies)-1,int(.95*len(latencies)))],'n':len(latencies),'scope':'model prediction plus simulator drop; excludes screenshot rendering'}
    output['game_lines_change']=interval([r['lines'] for r in runs[0]],[r['lines'] for r in runs[1]])
    samples=[]
    for row in csv.DictReader(args.gpu.open()):
        row={k.strip():v.strip() for k,v in row.items()}
        try:
            stamp=datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc).timestamp()
            samples.append((stamp,float(row['utilization.gpu [%]'].split()[0]),float(row['memory.used [MiB]'].split()[0]),float(row['power.draw [W]'].split()[0])))
        except (ValueError,KeyError):continue
    output['gpu']={}
    stages=sorted(p.parent.name for p in root.glob('throughput-*/training.json'))+['expanded','failure']
    for stage in stages:
        path=root/stage/'training.json'
        if not path.exists():continue
        timing=json.loads(path.read_text())['throughput'];windows=timing['step_unix_windows'][timing.get('discard_steps',2):]
        observed=[s for s in samples if any(a<=s[0]<=b for a,b in windows)]
        output['gpu'][stage]={**timing,'observed_samples':len(observed)}
        if observed:
            output['gpu'][stage].update(mean_gpu_utilization=statistics.mean(s[1] for s in observed),
                peak_gpu_utilization=max(s[1] for s in observed),mean_power_w=statistics.mean(s[3] for s in observed),
                peak_device_memory_gib=max(s[2] for s in observed)/1024)
    if (root/'checkpointing-comparison.json').exists():output['checkpointing']=json.loads((root/'checkpointing-comparison.json').read_text())
    (root/'comparison.json').write_text(json.dumps(output,indent=2));print(json.dumps({k:v for k,v in output.items() if k!='gpu'},indent=2))


if __name__=='__main__':main()
