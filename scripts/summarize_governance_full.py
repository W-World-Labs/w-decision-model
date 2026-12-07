"""Aggregate frozen predictions; decision quality and extraction quality stay separate."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics


def summarize(path):
    units = {}
    extraction = defaultdict(Counter)
    for line in (path/'predictions.jsonl').open():
        r = json.loads(line)
        pred = r['prediction']
        key = (r['task'], r.get('unit_id', r['id']))
        unit = units.setdefault(key, {'gold': r['gold']['decision'], 'votes': Counter(), 'invalid': 0, 'windows': 0})
        assert unit['gold'] == r['gold']['decision'], key
        unit['windows'] += 1
        if pred is None:
            unit['invalid'] += 1
        else:
            unit['votes'][pred['decision']] += 1
        e = extraction[r['task']]
        e['rows'] += 1
        e['format_errors'] += pred is None
        e['output_budget_exhausted'] += r['output_budget_exhausted']
        if r['task'] in ('pii', 'relation_extraction'):
            field = 'spans' if r['task'] == 'pii' else 'relations'
            def as_set(value):
                return {tuple(x[k] for k in ('start','end','label')) if isinstance(x,dict) else x for x in value}
            gold = as_set(r['gold'][field])
            predicted = as_set((pred or {}).get(field, []))
            e['tp'] += len(gold & predicted)
            e['fp'] += len(predicted - gold)
            e['fn'] += len(gold - predicted)
        if r['task'] == 'cell_error':
            e['value_exact'] += pred is not None and pred.get('value') == r['gold']['value']
            if r['gold']['decision'] == 'keep':
                e['clean_cells'] += 1
                e['changed_clean_cells'] += pred is not None and 'value' in pred and pred['value'] != r['gold']['value']
    task_pairs = defaultdict(list)
    for (task, ident), unit in units.items():
        # Deterministic majority vote across complete source windows. A record with
        # no valid window is a failure. Record malformed windows separately below.
        pred = sorted(unit['votes'], key=lambda x: (-unit['votes'][x], x))[0] if unit['votes'] else '<invalid>'
        task_pairs[task].append((unit['gold'], pred))
    metrics = {}
    run = json.loads((path/'run.json').read_text())
    structured = run['arguments'].get('output_mode', 'structured') == 'structured'
    for task, pairs in task_pairs.items():
        labels = run.get('label_vocabulary', {}).get(task) or sorted({g for g, p in pairs} | {p for g, p in pairs if p != '<invalid>'})
        per_label = {}
        for label in labels:
            tp = sum(g == p == label for g,p in pairs)
            fp = sum(g != label and p == label for g,p in pairs)
            fn = sum(g == label and p != label for g,p in pairs)
            per_label[label] = dict(precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,support=tp+fn)
        e = extraction[task]
        result = dict(units=len(pairs),accuracy=sum(g==p for g,p in pairs)/len(pairs),
            macro_f1=statistics.mean(x['f1'] for x in per_label.values()),per_label=per_label,
            windows=e['rows'],format_error_rate=e['format_errors']/e['rows'],
            output_budget_exhausted=e['output_budget_exhausted'])
        if task in ('cell_error','entity_match'):
            safe, dangerous = ('keep','repair') if task=='cell_error' else ('different','same')
            denom = sum(g==safe for g,p in pairs)
            result['false_repair_rate' if task=='cell_error' else 'false_merge_rate'] = sum(g==safe and p==dangerous for g,p in pairs)/denom if denom else None
        if structured and task in ('pii','relation_extraction'):
            denom = 2*e['tp']+e['fp']+e['fn']
            result['extraction_micro_f1'] = 2*e['tp']/denom if denom else 0
            result['extraction_counts'] = {k:e[k] for k in ('tp','fp','fn')}
        if structured and task == 'cell_error':
            result['canonical_value_exact_match'] = e['value_exact']/e['rows']
            result['changed_clean_cell_rate'] = e['changed_clean_cells']/e['clean_cells'] if e['clean_cells'] else None
        metrics[task] = result
    times = [t['e2e_seconds'] for t in run['timings']]
    def percentile(values, p):
        values = sorted(values)
        pos = (len(values)-1)*p
        lo = int(pos); hi = min(lo+1,len(values)-1)
        return values[lo] + (values[hi]-values[lo])*(pos-lo)
    timing = dict(wall_records_per_second=sum(t['records'] for t in run['timings'])/run.get('evaluation_wall_seconds',sum(times)), records_per_second=sum(t['records'] for t in run['timings'])/sum(times),
        batch_latency_p50=percentile(times,.5),batch_latency_p95=percentile(times,.95),batch_latency_p99=percentile(times,.99),
        batch=run['arguments']['batch'],load_seconds=run['load_seconds'],
        peak_allocated_gib=run['peak_allocated_gib'],peak_reserved_gib=run['peak_reserved_gib'],
        note='Only batch=1 latency is individual request latency. Full-suite throughput reflects its task mixture.')
    result = dict(tasks=metrics,macro_task_f1=statistics.mean(m['macro_f1'] for m in metrics.values()),timing=timing,
        complete_test=run['arguments']['split']=='test' and not run['arguments']['probe_per_task'],
        mode=run['arguments']['mode'],output_mode=run['arguments'].get('output_mode','structured'),
        data_sha256=run['data_sha256'])
    (path/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args()
    print(json.dumps(summarize(args.run),indent=2))
