"""Build, verify and score W's procedural governance diagnostic (standard library).

New task implementations and examples; no upstream benchmark code, items or model
outputs are imported. The checker reads only the visible state. It is a separate
algorithm, not an independently authored certification. This suite has no train
split and does not estimate production prevalence or semantic generalisation.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date, timedelta
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import random

VERSION = 'w-governance-diagnostic-v1'
SPLITS = ('dev', 'calibration', 'test')
TASKS = ('amount_boundary', 'entity_attributes', 'event_updates')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'duplicate JSON key: {key}')
        result[key] = value
    return result


def loads(text):
    return json.loads(text, object_pairs_hook=unique_object)


def read_rows(path):
    return [loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_json(path, value):
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    Path(path).chmod(0o600)


def question(task):
    if task == 'amount_boundary':
        return ('All money values are integer cents. Add quantity times unit_cents for every line, '
                'add shipping_cents, and subtract discount_cents. Does the total stay at or below '
                'limit_cents? The boundary is inclusive.',
                {'within': 'Total is at or below the limit.', 'over': 'Total exceeds the limit.'})
    if task == 'entity_attributes':
        return ('Do record and candidate agree on every field named in identity_fields? Compare strings '
                'after stripping outer whitespace and case folding; compare numbers exactly. Other '
                'fields, including price, do not establish identity. These are fictional catalogue records.',
                {'same': 'All named identity fields agree.', 'different': 'At least one named field differs.'})
    if task == 'event_updates':
        return ('Use only updates dated at or before cutoff, regardless of their order in the list. '
                'The latest eligible update defines the current status: completed means completed; '
                'planned or cancelled means pending. If there is no eligible update, answer unknown. '
                'Dates are ISO calendar dates; there is one update per date.',
                {'completed': 'Latest eligible status is completed.',
                 'pending': 'Latest eligible status is planned or cancelled.',
                 'unknown': 'No update is available by the cutoff.'})
    raise ValueError(f'unknown task: {task}')


def construct(task, level, rng):
    """Construct known outcomes, without using the checking algorithm."""
    if task == 'amount_boundary':
        lines = [dict(quantity=rng.randint(1, 7), unit_cents=rng.randint(500, 50000))
                 for _ in range((1, 3, 7)[level-1])]
        shipping, discount = rng.randint(0, 1000), rng.randint(0, 400)
        total = sum(x['quantity'] * x['unit_cents'] for x in lines) + shipping - discount
        state = dict(lines=lines, shipping_cents=shipping, discount_cents=discount, limit_cents=total)
        changed = deepcopy(state)
        changed['limit_cents'] -= 1
        return [('base', state, 'within'), ('flip', changed, 'over')]
    if task == 'entity_attributes':
        record = dict(brand='Maker-' + str(rng.randrange(10**9)), model='Item-' + str(rng.randrange(10**9)),
                      capacity_gb=rng.choice([64, 128, 256, 512]), revision=rng.randint(1, 9),
                      region=rng.choice(['east', 'west', 'north', 'south']), price_cents=rng.randint(100, 100000))
        fields = list(record)[:level+2]
        candidate = deepcopy(record)
        candidate['brand'] = ' ' + candidate['brand'].upper() + ' '
        candidate['price_cents'] += rng.randint(1, 500)
        state = dict(identity_fields=fields, record=record, candidate=candidate)
        changed = deepcopy(state)
        field = rng.choice(fields)
        value = changed['candidate'][field]
        changed['candidate'][field] = value + 1 if isinstance(value, int) else value + '-other'
        return [('base', state, 'same'), ('flip', changed, 'different')]
    start = date(2030, 1, 1) + timedelta(days=rng.randrange(200000))
    length = (1, 3, 7)[level-1]
    updates = [dict(date=(start+timedelta(days=i)).isoformat(), status=rng.choice(['planned', 'cancelled']))
               for i in range(length)]
    updates[-1]['status'] = 'completed'
    cutoff = updates[-1]['date']
    updates.append(dict(date=(start+timedelta(days=length+1)).isoformat(), status='cancelled'))
    rng.shuffle(updates)
    state = dict(event='Event-' + str(rng.randrange(10**9)), cutoff=cutoff, updates=updates)
    changed = deepcopy(state)
    for update in changed['updates']:
        if update['date'] == cutoff:
            update['status'] = 'planned'
    unknown = deepcopy(state)
    unknown['cutoff'] = (start-timedelta(days=1)).isoformat()
    return [('base', state, 'completed'), ('flip', changed, 'pending'), ('unknown', unknown, 'unknown')]


def solve(task, state):
    """Re-derive labels from visible inputs, without variant IDs, gold or generator metadata."""
    if task == 'amount_boundary':
        total = Decimal(state['shipping_cents']) - Decimal(state['discount_cents'])
        for line in state['lines']:
            # Repeated exact additions instead of the generator's integer dot product.
            for _ in range(line['quantity']):
                total += Decimal(line['unit_cents'])
        return 'over' if total > Decimal(state['limit_cents']) else 'within'
    if task == 'entity_attributes':
        def normal(value):
            return value.strip().casefold() if isinstance(value, str) else value
        left = tuple(normal(state['record'][field]) for field in state['identity_fields'])
        right = tuple(normal(state['candidate'][field]) for field in state['identity_fields'])
        return 'same' if left == right else 'different'
    if task == 'event_updates':
        latest = None
        cutoff = date.fromisoformat(state['cutoff'])
        dates = [x['date'] for x in state['updates']]
        require(len(dates) == len(set(dates)), 'ambiguous update dates')
        for update in state['updates']:
            if date.fromisoformat(update['date']) <= cutoff:
                if latest is None or update['date'] > latest['date']:
                    latest = update
        return 'unknown' if latest is None else 'completed' if latest['status'] == 'completed' else 'pending'
    raise ValueError(f'unknown task: {task}')


def differences(left, right):
    if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
        return sum(differences(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        return sum(differences(a, b) for a, b in zip(left, right))
    return int(left != right)


def validate_records(splits):
    ids, owners, inputs = set(), {}, {}
    counts = {}
    for split, rows in splits.items():
        groups = defaultdict(list)
        for row in rows:
            ident, group = row['id'], row['source_group']
            require(ident not in ids, f'duplicate item: {ident}')
            ids.add(ident)
            require(owners.setdefault(group, split) == split, f'group crosses splits: {group}')
            require(row['split'] == split and row['training_eligible'] is False, 'wrong split or training flag')
            require(row['provenance'] == {'kind': 'w_procedural', 'teacher': None, 'third_party_items': False},
                    'unexpected item provenance')
            task = row['task']
            require(task in TASKS and row['level'] in (1, 2, 3), 'unknown task or level')
            instructions, criteria = question(task)
            q = row['questions']['decision']
            require(q == dict(type='choice', instructions=instructions, criteria=criteria), 'question/schema drift')
            require(row['gold'] == {'decision': solve(task, row['state'])}, f'label/checker disagreement: {ident}')
            require(row['output'] == row['gold'] and row['unit_id'] == ident, 'output or unit mismatch')
            fingerprint = digest([task, row['state'], q])
            require(inputs.setdefault(fingerprint, group) == group, 'identical input appears in different groups')
            groups[group].append(row)
        for group, members in groups.items():
            variants = {r['variant']: r for r in members}
            task = members[0]['task']
            expected = {'base', 'flip', 'permuted'} | ({'unknown'} if task == 'event_updates' else set())
            require(len(variants) == len(members) and set(variants) == expected, f'incomplete group: {group}')
            require(len({(r['task'], r['level']) for r in members}) == 1, 'group mixes tasks or levels')
            a, b, p = (variants[k] for k in ('base', 'flip', 'permuted'))
            require(differences(a['state'], b['state']) == 1 and a['gold'] != b['gold'], 'invalid contrast')
            require(a['state'] == p['state'] and a['gold'] == p['gold'], 'permutation changed meaning')
            require(list(a['questions']['decision']['criteria']) != list(p['questions']['decision']['criteria']),
                    'permutation did not change option order')
            if 'unknown' in variants:
                require(differences(a['state'], variants['unknown']['state']) == 1, 'invalid unknown contrast')
        counts[split] = dict(rows=len(rows), groups=len(groups), tasks=dict(Counter(r['task'] for r in rows)))
    return counts


def build(output, seed=20261023, groups_per_task=150):
    require(groups_per_task >= 15 and groups_per_task % 15 == 0, 'groups-per-task must be a positive multiple of 15')
    splits = {split: [] for split in SPLITS}
    for task in TASKS:
        instructions, criteria = question(task)
        for level in (1, 2, 3):
            groups = []
            for i in range(groups_per_task // 3):
                group = f'{VERSION}:{seed}:{task}:{level}:{i}'
                rng = random.Random(int(digest(group), 16))
                variants = construct(task, level, rng)
                variants.append(('permuted', deepcopy(variants[0][1]), variants[0][2]))
                keys = list(criteria)
                rng.shuffle(keys)
                members = []
                for variant, state, label in variants:
                    order = keys[1:]+keys[:1] if variant == 'permuted' else keys
                    ident = group + ':' + variant
                    members.append(dict(id=ident, unit_id=ident, task=task, source_group=group, level=level,
                        variant=variant, state=state, questions={'decision': dict(type='choice',
                            instructions=instructions, criteria={k: criteria[k] for k in order})},
                        gold={'decision': label}, output={'decision': label}, training_eligible=False,
                        provenance={'kind': 'w_procedural', 'teacher': None, 'third_party_items': False}))
                groups.append(members)
            groups.sort(key=lambda members: digest(members[0]['source_group']))
            fifth = len(groups) // 5
            for i, members in enumerate(groups):
                split = 'dev' if i < fifth else 'calibration' if i < fifth*2 else 'test'
                splits[split].extend(dict(row, split=split) for row in members)
    for split, rows in splits.items():
        random.Random(f'{seed}:{split}').shuffle(rows)
    counts = validate_records(splits)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    hashes = {}
    for split, rows in splits.items():
        path = output / (split + '.jsonl')
        # Preserve candidate order; canonical sorted JSON is only for hashing identities.
        path.write_text(''.join(json.dumps(r, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n' for r in rows))
        path.chmod(0o600)
        hashes[split] = file_hash(path)
    (output/'generator.py').write_bytes(Path(__file__).read_bytes())
    (output/'generator.py').chmod(0o600)
    manifest = dict(version=VERSION, seed=seed, groups_per_task=groups_per_task, counts=counts, sha256=hashes,
        generator_sha256=file_hash(output/'generator.py'), group_overlap_count=0,
        scope='Procedural challenge only; not natural business prevalence, semantic gold or DecisionPivot scores.',
        provenance='New W implementations and fictional cases; no teacher labels or third-party benchmark items.',
        split_policy='Within each task/level, hash-sort complete groups; dev/calibration/test = 20/20/60. No train split.',
        checker_limit='Separate visible-input algorithms, authored in the same change; shared specification errors remain possible.')
    write_json(output/'manifest.json', manifest)
    return manifest


def validate(root):
    root = Path(root)
    manifest = loads((root/'manifest.json').read_text())
    require(manifest['version'] == VERSION, 'unsupported benchmark version')
    require(file_hash(root/'generator.py') == manifest['generator_sha256'], 'generator checksum changed')
    splits = {}
    for split in SPLITS:
        path = root / (split + '.jsonl')
        require(file_hash(path) == manifest['sha256'][split], f'{split} checksum changed')
        splits[split] = read_rows(path)
    require(validate_records(splits) == manifest['counts'], 'manifest counts changed')
    return manifest, splits


def prediction(row, answer):
    """Keep errors as errors; never fabricate a distribution from a chosen label."""
    if not isinstance(answer, dict) or answer.get('error') or answer.get('output_budget_exhausted'):
        return None, None
    value = answer.get('prediction', answer)
    if not isinstance(value, dict):
        return None, None
    keys = list(row['questions']['decision']['criteria'])
    label = value.get('decision')
    p = value.get('probabilities')
    if p is not None:
        if (not isinstance(p, dict) or set(p) != set(keys) or
            any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in p.values()) or
            not math.isclose(sum(p.values()), 1, rel_tol=0, abs_tol=1e-6)):
            return None, None
        top = max(keys, key=p.__getitem__)
        if label is not None and label != top:
            return None, None
        return top, p
    return (label, None) if label in keys else (None, None)


def risk_curve(records):
    buckets = defaultdict(list)
    for r in records:
        if r['p'] is not None:
            buckets[max(r['p'].values())].append(r)
    selected, errors = 0, 0
    groups = Counter()
    group_sizes = Counter(r['group'] for r in records)
    curve = []
    for threshold in sorted(buckets, reverse=True):
        for r in buckets[threshold]:
            selected += 1
            errors += not r['correct']
            groups[r['group']] += 1
        curve.append(dict(threshold=threshold, selected=selected, errors=errors,
            coverage=selected/len(records), risk=errors/selected,
            complete_groups=sum(groups[g] == size for g, size in group_sizes.items())))
    return curve


def interval(values):
    values = sorted(values)
    return [values[int((len(values)-1)*p)] for p in (.025, .975)]


def task_metrics(records, resamples, seed):
    groups = defaultdict(list)
    for r in records:
        groups[r['group']].append(r)
    units = [(sum(r['correct'] for r in members), len(members)) for _, members in sorted(groups.items())]
    n = len(records)
    out = dict(rows=n, groups=len(groups), accuracy=sum(r['correct'] for r in records)/n,
        group_accuracy=sum(hits == count for hits, count in units)/len(units),
        invalid_or_missing=sum(r['label'] is None for r in records))
    contrast, permutation = [], []
    for members in groups.values():
        variants = {r['variant']: r for r in members}
        contrast.append(variants['base']['correct'] and variants['flip']['correct'])
        a, b = (variants[k] for k in ('base', 'permuted'))
        permutation.append(a['label'] is not None and a['label'] == b['label'])
    out['contrast_pair_accuracy'] = sum(contrast)/len(contrast)
    out['option_permutation_consistency'] = sum(permutation)/len(permutation)
    out['accuracy_by_level'] = {str(level): sum(r['correct'] for r in records if r['level'] == level)/
                               sum(r['level'] == level for r in records) for level in (1, 2, 3)
                               if any(r['level'] == level for r in records)}
    valid = [r for r in records if r['p'] is not None]
    out['probability_rows'] = len(valid)
    out['probability_coverage'] = len(valid)/n
    if valid:
        bins = defaultdict(list)
        for r in valid:
            confidence = max(r['p'].values())
            bins[min(14, int(confidence*15))].append((confidence, r['correct']))
        out['probability_metrics_on_available_rows'] = dict(
            brier=sum(sum((p-(key == r['gold']))**2 for key, p in r['p'].items()) for r in valid)/len(valid),
            nll=sum(-math.log(max(r['p'][r['gold']], 1e-12)) for r in valid)/len(valid),
            ece15=sum(abs(sum(c-hit for c, hit in b)) for b in bins.values())/len(valid))
    curve = risk_curve(records)
    out['risk_coverage'] = curve
    out['diagnostic_max_coverage_at_5pct_error'] = max((r['coverage'] for r in curve if r['risk'] <= .05), default=0)
    if resamples:
        rng = random.Random(seed)
        accuracy, all_correct = [], []
        for _ in range(resamples):
            draw = [rng.choice(units) for _ in units]
            accuracy.append(sum(a for a, b in draw)/sum(b for a, b in draw))
            all_correct.append(sum(a == b for a, b in draw)/len(draw))
        out['group_bootstrap_95_percentile'] = dict(accuracy=interval(accuracy), group_accuracy=interval(all_correct),
                                                  resamples=resamples, seed=seed)
    return out


def evaluate(rows, answers, resamples=1000, seed=20261023):
    require(0 <= resamples <= 10000, 'resamples must be between 0 and 10000')
    expected = {r['id'] for r in rows}
    require(len(expected) == len(rows), 'duplicate benchmark IDs')
    indexed = {}
    for answer in answers:
        ident = answer['id']
        require(ident in expected and ident not in indexed, f'duplicate or unknown prediction ID: {ident}')
        indexed[ident] = answer
    tasks = defaultdict(list)
    for row in rows:
        label, p = prediction(row, indexed.get(row['id']))
        gold = row['output']['decision']
        tasks[row['task']].append(dict(group=row['source_group'], variant=row['variant'], level=row['level'],
            label=label, p=p, gold=gold, correct=label == gold))
    require(bool(tasks), 'empty benchmark')
    report = {task: task_metrics(records, resamples, seed) for task, records in sorted(tasks.items())}
    return dict(tasks=report, macro_task_accuracy=sum(r['accuracy'] for r in report.values())/len(report),
        macro_task_group_accuracy=sum(r['group_accuracy'] for r in report.values())/len(report),
        missing_rows=len(expected)-len(indexed),
        complete_prediction_file=len(expected) == len(indexed),
        interpretation='Probability metrics use only valid distributions with explicit coverage; missing/invalid answers fail accuracy. '
                       'Diagnostic maximum coverage uses observed labels, not a deployable risk guarantee.'), tasks


def read_run(root, run, split, splits):
    run = Path(run)
    metadata = loads((run/'run.json').read_text())
    require(metadata['arguments']['split'] == split and not metadata['arguments'].get('probe_per_task'),
            'run must cover the requested full split')
    require(metadata['data_sha256'] == file_hash(Path(root)/(split+'.jsonl')), 'run data checksum differs')
    predictor = metadata['predictor_identity']
    require(isinstance(predictor, dict) and predictor.get('model') and
            (predictor.get('revision') or predictor.get('model_files')), 'immutable model identity required')
    answers = read_rows(run/'predictions.jsonl')
    report, tasks = evaluate(splits[split], answers, resamples=0)
    return metadata, predictor, answers, report, tasks


def calibrate(root, run, output, target_risk=.05, min_groups=20):
    require(0 < target_risk < 1 and min_groups >= 2, 'invalid risk or group minimum')
    manifest, splits = validate(root)
    _, predictor, _, report, _ = read_run(root, run, 'calibration', splits)
    require(report['missing_rows'] == 0, 'calibration run is incomplete')
    thresholds = {}
    for task, metrics in report['tasks'].items():
        require(metrics['probability_rows'] > 0, 'calibration needs model probabilities, not labels alone')
        candidates = [r for r in metrics['risk_coverage'] if r['risk'] <= target_risk and r['complete_groups'] >= min_groups]
        thresholds[task] = max(candidates, key=lambda r: r['selected']) if candidates else None
    policy = dict(version=VERSION, benchmark_manifest_sha256=file_hash(Path(root)/'manifest.json'),
        predictor_sha256=digest(predictor), calibration_data_sha256=manifest['sha256']['calibration'],
        calibration_predictions_sha256=file_hash(Path(run)/'predictions.jsonl'), target_risk=target_risk,
        min_complete_groups=min_groups, thresholds=thresholds,
        interpretation='Empirical calibration selection, not a statistical risk certificate. Freeze before test; null means abstain on all.')
    write_json(output, policy)
    return policy


def score(root, run, split, output, policy_path=None, resamples=1000):
    _, splits = validate(root)
    _, predictor, answers, _, _ = read_run(root, run, split, splits)
    report, tasks = evaluate(splits[split], answers, resamples=resamples)
    report.update(version=VERSION, split=split, benchmark_manifest_sha256=file_hash(Path(root)/'manifest.json'),
                  predictor_sha256=digest(predictor), predictions_sha256=file_hash(Path(run)/'predictions.jsonl'))
    if policy_path:
        require(split == 'test', 'frozen policy is evaluated on test only')
        policy = loads(Path(policy_path).read_text())
        require(policy['benchmark_manifest_sha256'] == report['benchmark_manifest_sha256'], 'policy benchmark changed')
        require(policy['predictor_sha256'] == report['predictor_sha256'], 'policy predictor changed')
        require(set(policy['thresholds']) == set(tasks), 'policy tasks differ')
        selected = {}
        for task, records in tasks.items():
            setting = policy['thresholds'][task]
            threshold = setting['threshold'] if setting else None
            require(threshold is None or (math.isfinite(threshold) and 0 <= threshold <= 1), 'invalid policy threshold')
            accepted = [r for r in records if threshold is not None and r['p'] is not None and max(r['p'].values()) >= threshold]
            errors = sum(not r['correct'] for r in accepted)
            selected[task] = dict(threshold=threshold, accepted=len(accepted), errors=errors,
                coverage=len(accepted)/len(records), observed_risk=errors/len(accepted) if accepted else None)
        report['frozen_policy'] = dict(sha256=file_hash(policy_path), tasks=selected,
            interpretation='Observed test errors at calibration-frozen thresholds; no threshold selected on test.')
    write_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('build')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20261023)
    p.add_argument('--groups-per-task', type=int, default=150)
    p = commands.add_parser('validate')
    p.add_argument('--data', type=Path, required=True)
    for command in ('calibrate', 'score'):
        p = commands.add_parser(command)
        p.add_argument('--data', type=Path, required=True)
        p.add_argument('--run', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        if command == 'calibrate':
            p.add_argument('--target-risk', type=float, default=.05)
            p.add_argument('--min-groups', type=int, default=20)
        else:
            p.add_argument('--split', choices=['dev', 'test'], default='test')
            p.add_argument('--policy', type=Path)
            p.add_argument('--resamples', type=int, default=1000)
    args = parser.parse_args()
    if args.command == 'build':
        result = build(args.output, args.seed, args.groups_per_task)
    elif args.command == 'validate':
        result, _ = validate(args.data)
    elif args.command == 'calibrate':
        result = calibrate(args.data, args.run, args.output, args.target_risk, args.min_groups)
    else:
        result = score(args.data, args.run, args.split, args.output, args.policy, args.resamples)
    print(json.dumps(result.get('counts', {'status': 'ok'}), ensure_ascii=False))


if __name__ == '__main__':
    main()
