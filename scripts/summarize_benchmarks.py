"""Build a reproducible target table from downloaded official board JSON files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    board = json.loads((args.snapshot / 'v03.json').read_text())
    index = json.loads((args.snapshot / 'index.json').read_text())
    spec = json.loads((args.snapshot / 'decision-index/decision_index/data/index-0.3.json').read_text())
    models = {m['engine']: m for m in index['models']}
    models[index['jev']['engine']] = index['jev']
    assert len({r['engine'] for r in board['models']}) == len(board['models'])
    assert all(r['engine'] in models for r in board['models'])
    rows = []
    for r in sorted(board['models'], key=lambda r: r['v'] if r['v'] is not None else -1, reverse=True):
        meta = models[r['engine']].get('meta', {})
        rows.append(dict(engine=r['engine'], model=r['name'], full=r['v'], public=r['pub'],
                         official_tie_rank=r.get('rank_tie'), lab=r.get('lab'),
                         served_params=meta.get('served_params'),
                         model_url=meta.get('model_url'), base_model=meta.get('base_model')))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'leaderboard.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ceilings = {}
    for label, limit in [('under_1B', 1e9), ('under_2_5B', 2.5e9),
                         ('under_5B', 5e9), ('under_10B', 10e9), ('all', float('inf'))]:
        eligible = [r for r in rows if r['full'] is not None and not r['lab']
                    and (label == 'all' or 0 < (r['served_params'] or 0) <= limit)]
        ceilings[label] = max(eligible, key=lambda r: r['full'])
    benchmark_rows = []
    for area in spec['areas']:
        ids = area['benchmarks']
        denom = sum(spec['gold'].get(str(i), 1.0) for i in ids)
        for bid in ids:
            key = str(bid)
            b = index['benchmarks'][key]
            # Native scores are only compared at complete coverage. This is NOT
            # a replacement for the official chance/track-aware index scorer.
            candidates = []
            for r in rows:
                result = models[r['engine']].get('results', {}).get(key, {})
                if (not r['lab'] and result.get('score') is not None
                        and result.get('requests', 0) > 0
                        and result.get('answered') == result['requests']
                        and not result.get('errors', 0) and not result.get('unsupported', 0)):
                    candidates.append((result['score'], r['model'], result))
            best = (min if b.get('lower') else max)(candidates, key=lambda x: x[0]) if candidates else None
            benchmark_rows.append(dict(id=bid, name=b['short'], area=area['id'], metric=b['metric'],
                index_weight=spec['area_sizing']['fixed'][area['id']] * spec['gold'].get(key, 1.0) / denom,
                best_complete_native_score=best[0] if best else None,
                best_model=best[1] if best else None,
                tied_best_models=[x[1] for x in candidates if best and x[0] == best[0]],
                source_references=b.get('references', [])))
    assert len(benchmark_rows) == 37
    assert abs(sum(b['index_weight'] for b in benchmark_rows) - 1) < 1e-6
    report = dict(edition=board['edition'], board_generated_utc=board['generated_utc'],
                  details_generated_utc=index['generated_utc'], model_count=len(rows),
                  source='https://huggingface.co/spaces/multimodalart/jev-decision-index',
                  snapshot_sha256={n: hashlib.sha256((args.snapshot/n).read_bytes()).hexdigest()
                                   for n in ['v03.json', 'index.json', 'methodology.json']},
                  full_formula=board['formula'], size_ceiling_leaders=ceilings,
                  public_benchmarks=benchmark_rows,
                  notes=['Size groups use total served parameters, not active MoE parameters.',
                         'Per-benchmark maxima are native metrics at complete coverage, not DI skill points.',
                         'Full score requires private maintainer evaluation; public scores cannot certify it.',
                         'Our smoke-test accuracy 75.55% is not a Decision Index score.'])
    (args.output/'benchmark-reference.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(f'Exported {len(rows)} models and {len(benchmark_rows)} benchmark references')


if __name__ == '__main__':
    main()
