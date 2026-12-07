"""All selected source records, explicit text windows, and reproducible held-out splits.

Raw source scope is pinned by fetch_governance_full.py. No row-count sampling.
Document labels on windows are weak supervision, not new human annotations.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pyarrow.parquet as pq
from transformers import AutoTokenizer


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


def split_group(key):
    n = int(sha(key)[:8], 16) % 100
    return 'train' if n < 90 else 'dev' if n < 95 else 'test'


def windows(text, tokenizer, size=2048, spans=()):
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
    if not offsets:
        yield 0, text
        return
    start = 0
    for i in range(size, len(offsets), size):
        end = offsets[i][0]
        for s in spans:
            if s['start'] < end < s['end']:
                end = s['end']
        if end > start:
            yield start, text[start:end]
            start = end
    if start < len(text):
        yield start, text[start:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--resume-documents', action='store_true', help='Reuse completed table stages; regenerate document stages after validation changes.')
    p.add_argument('--resume-cpa-evaluation', action='store_true', help='Reuse finished table training and CTA evaluation; rebuild CPA evaluation and documents.')
    args = p.parse_args()
    resume_existing = args.resume_documents or args.resume_cpa_evaluation
    root, out = args.raw, args.output
    out.mkdir(parents=True, exist_ok=resume_existing)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    splits = ('train', 'dev', 'test')
    counts = {s: Counter() for s in splits}
    source_counts = Counter()
    groups = defaultdict(set)
    ids = set()
    text_splits = {}
    duplicates = Counter()
    if resume_existing:
        units = defaultdict(set)
        for split in splits:
            path = out / (split + '.jsonl')
            with path.open('r+b') as f:
                while True:
                    offset = f.tell()
                    line = f.readline()
                    if not line:break
                    try:r = json.loads(line)
                    except ValueError:f.truncate(offset);break
                    if r['task'] not in ('entity_match','cell_error','column_type','column_relation') or (args.resume_cpa_evaluation and split!='train' and r['task']=='column_relation'):
                        f.truncate(offset);break
                    ids.add(r['id']);counts[split][r['task']] += 1
                    groups[r['source_group']].add(split)
                    if r['task']=='entity_match':source_counts['wdc']+=1
                    elif r['task']=='cell_error':
                        parts=r['id'].split('-',3);units['raha_'+parts[1]].add(parts[2])
                    else:
                        task='CTA' if r['task']=='column_type' else 'CPA'
                        units['sotab_'+task+'_'+split].add(r['unit_id'])
        source_counts.update({k:len(v) for k,v in units.items()})
        expected={'sotab_CTA_train':116887,'sotab_CTA_dev':1769,'sotab_CTA_test':1851,
                  'sotab_CPA_train':109994,'sotab_CPA_dev':2452,'sotab_CPA_test':2340}
        if args.resume_cpa_evaluation:
            expected.pop('sotab_CPA_dev');expected.pop('sotab_CPA_test')
        assert all(source_counts[k]==v for k,v in expected.items()), 'Table stages must finish before document resume.'
        with zipfile.ZipFile(root/'50pair.zip') as z:
            for split,suffix in [('train','000un_train_large.json.gz'),('dev','000un_valid_large.json.gz'),('test','100un_gs.json.gz')]:
                name=next(n for n in z.namelist() if n.endswith(suffix))
                for line in gzip.decompress(z.read(name)).splitlines():
                    r=json.loads(line)
                    for side in ('left','right'):groups['wdc-offer:'+str(r['id_'+side])].add(split)
        print('Resumed completed table stages',dict(source_counts),flush=True)
    handles = {s:(out/(s+'.jsonl')).open('a' if resume_existing else 'w') for s in splits}
    invalid_pii = Counter()
    invalid_sotab = Counter()
    if not args.resume_documents:(out/'sotab-invalid-annotations.jsonl').write_text('')

    def emit(split, ident, task, group, state, criteria, label, instruction, extra=None):
        assert ident not in ids, ident
        ids.add(ident)
        assert label in criteria
        unit = ident.rsplit('-', 1)[0] if task in ('column_type', 'column_relation', 'educational_quality', 'chinese_quality') else ident
        record = dict(id=ident, unit_id=unit, task=task, source_group=group, state=state,
                      questions={'decision': dict(type='choice', instructions=instruction, criteria=criteria)},
                      gold={'decision': label}, output={'decision': label, **(extra or {})})
        handles[split].write(dump(record) + '\n')
        counts[split][task] += 1
        groups[group].add(split)

    if not resume_existing:
        # Preserve official offer-disjoint WDC train/dev and unseen-product test.
        with zipfile.ZipFile(root / '50pair.zip') as z:
            for split, suffix in [('train', '000un_train_large.json.gz'), ('dev', '000un_valid_large.json.gz'), ('test', '100un_gs.json.gz')]:
                name = next(n for n in z.namelist() if n.endswith(suffix))
                for line in gzip.decompress(z.read(name)).splitlines():
                    r = json.loads(line)
                    state = {side: {k: r.get(k + '_' + side) for k in ['title', 'description', 'brand', 'price', 'priceCurrency']} for side in ['left', 'right']}
                    for side in ('left', 'right'):
                        groups['wdc-offer:' + str(r['id_' + side])].add(split)
                    emit(split, 'wdc-' + r['pair_id'], 'entity_match', 'wdc-pair:' + r['pair_id'], state,
                         {'same': 'Same product and variant.', 'different': 'Different product or variant.'},
                         'same' if r['label'] else 'different', 'Do these offers refer to the same product and variant?')
                    source_counts['wdc'] += 1
        print('WDC complete', flush=True)

        for name, key in [('beers', 'brewery_id'), ('flights', 'flight'), ('hospital', 'provider_number')]:
            with (root / 'raha' / name / 'dirty.csv').open() as f:
                dirty = list(csv.DictReader(f))
            with (root / 'raha' / name / 'clean.csv').open() as f:
                clean = list(csv.DictReader(f))
            assert len(dirty) == len(clean)
            for i, (d, c) in enumerate(zip(dirty, clean)):
                assert len(d) == len(c) and next(iter(d.values())) == next(iter(c.values()))
                group = 'raha:' + name + ':' + list(c.values())[list(d).index(key)]
                split = split_group(group)
                for (field, value), (_, correct) in zip(d.items(), c.items()):
                    if field in ('index', 'tuple_id'):
                        continue
                    emit(split, f'raha-{name}-{i}-{field}', 'cell_error', group,
                         dict(dataset=name, row=d, field=field, value=value),
                         {'keep': 'Matches canonical reference.', 'repair': 'Needs correction or canonicalization.'},
                         'keep' if value == correct else 'repair',
                         'Should this cell be retained or corrected under the source dataset conventions?',
                         {'value': correct})
                source_counts['raha_' + name] += 1
        print('Raha complete', flush=True)

    # Ontology vocabulary may be public; derive candidates only from training labels.
    for task in ('CTA', 'CPA'):
        if args.resume_documents:break
        if args.resume_cpa_evaluation and task=='CTA':continue
        with zipfile.ZipFile(root / 'sotab' / f'{task}_training_schemaorg.zip') as z:
            name = next(n for n in z.namelist() if n.endswith('.csv'))
            labels = sorted({r['label'] for r in csv.DictReader(io.StringIO(z.read(name).decode()))})
        criteria = {label: label for label in labels}
        for split, origin in [('train', 'training'), ('dev', 'validation'), ('test', 'test')]:
            if args.resume_cpa_evaluation and split=='train':continue
            with zipfile.ZipFile(root / 'sotab' / f'{task}_{origin}_schemaorg.zip') as z:
                names = {Path(n).name: n for n in z.namelist() if n.endswith('.gz')}
                name = next(n for n in z.namelist() if n.endswith('.csv'))
                annotations = defaultdict(list)
                for r in csv.DictReader(io.StringIO(z.read(name).decode())):
                    annotations[r['table_name']].append(r)
                for table, annotations_for_table in annotations.items():
                    rows = [json.loads(line) for line in gzip.decompress(z.read(names[table])).splitlines()]
                    group = 'sotab:' + task + ':' + table
                    unique = {}
                    conflicting = set()
                    for a in annotations_for_table:
                        key = (a.get('main_column_index'), a['column_index'])
                        if key in unique:
                            if unique[key]['label'] != a['label']:conflicting.add(key)
                            else:duplicates['sotab_'+task+'_'+split] += 1
                        unique[key] = a
                    for key in conflicting:
                        invalid_sotab[task+'_'+split] += 1
                        with (out/'sotab-invalid-annotations.jsonl').open('a') as f:
                            f.write(dump({'task':task,'split':split,'table':table,'reason':'conflicting labels for identical column pair','annotations':[a for a in annotations_for_table if (a.get('main_column_index'),a['column_index'])==key]})+'\n')
                    for key, a in unique.items():
                        if key in conflicting:continue
                        col = a['column_index']
                        values = [r.get(col) if task == 'CTA' else [r.get(a['main_column_index']), r.get(col)] for r in rows]
                        frequencies = Counter(dump(v) for v in values)
                        text = '\n'.join(dump({'value': json.loads(v), 'count': n}) for v, n in frequencies.items())
                        for j, (start, chunk) in enumerate(windows(text, tok)):
                            emit(split, f'sotab-{task}-{table}-{col}-{j}', 'column_type' if task == 'CTA' else 'column_relation', group,
                                 {'values' if task == 'CTA' else 'subject_object_values': chunk}, criteria, a['label'],
                                 'Choose the Schema.org column type.' if task == 'CTA' else 'Choose the Schema.org relationship from subject to object column.')
                        source_counts['sotab_' + task + '_' + split] += 1
            print('SOTAB', task, split, 'complete', flush=True)

    (out/'pii-invalid-annotations.jsonl').write_text('')
    (out/'data-manifest.json').unlink(missing_ok=True)
    # Stable content grouping, including repeated exact documents, cannot straddle splits.
    quality = {str(i): str(i) for i in range(6)}
    for name in ('fineweb', 'cci'):
        if name == 'fineweb':
            def stream():
                for path in sorted((root / name / 'data').glob('*.parquet')):
                    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=['text', 'score']):
                        yield from batch.to_pylist()
        else:
            def stream():
                with (root / name / 'data.jsonl').open() as f:
                    for line in f:
                        yield json.loads(line)
        for i, r in enumerate(stream()):
            text = r['text']
            group = 'quality:' + sha(text)
            split = split_group(group)
            label = str(r['score'] if name == 'fineweb' else r['label'])
            for j, (start, chunk) in enumerate(windows(text, tok)):
                emit(split, f'{name}-{i}-{j}', 'educational_quality' if name == 'fineweb' else 'chinese_quality', group,
                     {'text': chunk}, quality, label,
                     'Rate educational value from 0 (none) to 5 (excellent).' if name == 'fineweb' else 'Rate text quality from 0 (lowest) to 5 (highest).')
            source_counts[name] += 1
            if i % 50000 == 0:
                print(name, i, flush=True)
    print('Quality complete', flush=True)

    for origin in ('train', 'test'):
        path = root / 'pii' / 'data' / f'{origin}-00000-of-00001.parquet'
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for r in batch.to_pylist():
                text = r['generated_text']
                group = 'pii:' + sha(text)
                # Official test stays test; train reserves deterministic 5% dev.
                split = 'test' if origin == 'test' else ('dev' if int(sha(group)[:8], 16) % 20 == 0 else 'train')
                if group in text_splits:
                    duplicates['pii_' + origin] += 1
                text_splits.setdefault(group, set()).add(split)
                spans = json.loads(r['pii_spans'])
                source_counts['pii_raw_' + origin] += 1
                if not all(0 <= s['start'] < s['end'] <= len(text) for s in spans):
                    invalid_pii[origin] += 1
                    with (out/'pii-invalid-annotations.jsonl').open('a') as f:
                        f.write(dump({'origin':origin,'source_index':source_counts['pii_raw_'+origin]-1,'reason':'span offset outside generated text; cannot infer missing text','record':r})+'\n')
                    continue
                for j, (start, chunk) in enumerate(windows(text, tok, spans=spans)):
                    local = [dict(start=s['start'] - start, end=s['end'] - start, label=s['label']) for s in spans if start <= s['start'] and s['end'] <= start + len(chunk)]
                    emit(split, f'pii-{origin}-{source_counts["pii_" + origin]}-{j}', 'pii', group, {'text': chunk},
                         {'present': 'Contains annotated personally identifying or sensitive information.', 'absent': 'No such information.'},
                         'present' if local else 'absent', 'Does the text contain personal or sensitive information? Return all PII spans when generating a structured answer.', {'spans': local})
                source_counts['pii_' + origin] += 1
    print('PII complete', flush=True)

    # Each official relation pair is retained with all of its annotated relation labels.
    # One deterministic absent pair per positive pair (when available); not exhaustive negatives.
    ontology = json.loads((root/'redoc/rel_info.json').read_text())
    for split in ('train', 'dev', 'test'):
        docs = json.loads((root / 'redoc' / f'{split}_revised.json').read_text())
        for i, d in enumerate(docs):
            group = 'redoc:' + d['title']
            pairs = defaultdict(list)
            for a in d['labels']:
                pairs[(a['h'], a['t'])].append(a['r'])
            negatives = [(h, t) for h in range(len(d['vertexSet'])) for t in range(len(d['vertexSet'])) if h != t and (h, t) not in pairs]
            negatives.sort(key=lambda x: sha(group + str(x)))
            chosen = list(pairs) + (negatives[:max(1,len(pairs))] if split == 'train' else negatives)
            for h, t in chosen:
                labels = sorted(set(pairs.get((h, t), [])))
                assert set(labels) <= set(ontology)
                state = dict(sentences=d['sents'], subject=d['vertexSet'][h], object=d['vertexSet'][t], allowed_relations=ontology)
                emit(split, f'redoc-{split}-{i}-{h}-{t}', 'relation_extraction', group, state,
                     {'related': 'At least one annotated relation from subject to object.', 'none': 'No annotated relation.'},
                     'related' if labels else 'none',
                     'Is there a relation from the subject entity to the object entity? When generating, return all supported Wikidata relation IDs in relations.', {'relations': labels})
                source_counts['redoc_relations_' + split] += len(labels)
            source_counts['redoc_docs_' + split] += 1
        print('Re-DocRED', split, 'complete', flush=True)

    for f in handles.values():
        f.close()
    overlaps = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    hashes = {s: hashlib.file_digest((out / (s + '.jsonl')).open('rb'), 'sha256').hexdigest() for s in handles}
    manifest = dict(counts=counts, source_counts=source_counts, sha256=hashes, group_overlap_count=len(overlaps),
                    overlap_examples=dict(list(overlaps.items())[:20]), duplicates=duplicates, invalid_pii_documents=invalid_pii, invalid_sotab_columns=invalid_sotab,
                    raw_manifest_sha256=hashlib.sha256((root / 'source-manifest.json').read_bytes()).hexdigest(),
                    scope='All selected source records; no sample caps. SOTAB columns project relevant values and preserve frequencies of every row, consolidating exact repetitions. FineWeb/CCI document labels weakly propagated to complete 2048-token windows. PII windows preserve span boundaries. Re-DocRED retains all positive relation pairs; training uses deterministic sampled negatives, dev/test enumerate every ordered entity pair.',
                    evaluation='Use source-group aggregation for windowed classification; report span extraction and relation extraction separately from decision presence. CCI is custom split, not an untouched official benchmark. WDC official offer split, not product-disjoint train/dev.',
                    generation='Outputs include decisions plus canonical cell values, PII spans or relation IDs where applicable.')
    (out / 'data-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)
    if overlaps:print('Source group overlaps require audit before training:',len(overlaps),flush=True)


if __name__ == '__main__':
    main()
