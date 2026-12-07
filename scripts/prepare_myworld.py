"""Private MyWorld observation archive and leakage-aware review partitions.

Standard library only. Export reads one SQLite transaction and an explicit table
allowlist; it never copies the product database, user accounts or credentials.
Accepted model outputs are silver observations, never gold training labels.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import unicodedata


VERSION = 1
SPLITS = ('train', 'dev', 'calibration', 'test')


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def checksum(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def private_output(path):
    # Do not merge a partial run, follow a user-created output symlink, or replace
    # a frozen dataset. A failed run has no manifest and remains visibly partial.
    os.umask(0o077)
    path.mkdir(parents=True, mode=0o700, exist_ok=False)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as handle:
        handle.write(compact(value) + '\n')


def finish(out, manifest):
    manifest.update(schema_version=VERSION,
                    created_at=datetime.now(timezone.utc).isoformat(),
                    implementation_sha256=checksum(Path(__file__)),
                    files={p.name: {'sha256': checksum(p), 'bytes': p.stat().st_size}
                           for p in sorted(out.iterdir()) if p.is_file()})
    write_json(out / 'manifest.json', manifest)
    # Counts only: source content and model responses never enter terminal logs.
    print(compact({k: manifest[k] for k in ('record_type', 'counts')}))


def rows(connection, query, args=(), json_fields=()):
    for row in connection.execute(query, args):
        value = dict(row)
        for key in json_fields:
            if value.get(key) is not None:
                value[key] = json.loads(value[key])
        yield value


def export_database(database, output, source_release):
    if not database.is_file():
        raise ValueError('database_missing')
    private_output(output)
    counts = Counter()
    with sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True, timeout=30) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA query_only=ON')
        connection.execute('BEGIN')
        query = '''SELECT s.id AS source_id,s.revision AS source_revision,s.payload,
                   s.observed_at,j.id AS job_id,j.status,j.attempts,j.generation,
                   j.error,j.updated_at FROM tracking_sources s JOIN tracking_jobs j
                   ON j.kind='resolve' AND j.target_id=s.id
                   WHERE j.attempts>0 OR j.status='done' ORDER BY s.id'''
        with (output / 'observations.jsonl').open('x', encoding='utf-8') as handle:
            for source in rows(connection, query, json_fields=('payload',)):
                sid = source['source_id']
                context = connection.execute('SELECT candidates FROM tracking_identity_contexts WHERE source_id=?', (sid,)).fetchone()
                updates = list(rows(connection, '''SELECT u.*,d.kind AS dossier_kind
                    FROM tracking_updates u JOIN tracking_dossiers d ON d.id=u.dossier_id
                    WHERE u.source_id=? ORDER BY u.id''', (sid,)))
                entities = list(rows(connection, 'SELECT * FROM tracking_entity_decisions WHERE source_id=? ORDER BY observed_name', (sid,), ('payload',)))
                times = list(rows(connection, 'SELECT * FROM tracking_event_times WHERE source_id=?', (sid,), ('payload',)))
                links = list(rows(connection, 'SELECT * FROM tracking_event_links WHERE source_id=? ORDER BY event_id,target_event_id,relation', (sid,), ('assessment',)))
                # Reviewer actor/identity is product user data: deliberately omit.
                identity_reviews = list(rows(connection, '''SELECT id,observed_name,from_id,to_id,action,
                    before_reviewed,after_reviewed,created_at FROM tracking_identity_reviews
                    WHERE source_id=? ORDER BY id''', (sid,)))
                event_reviews = list(rows(connection, '''SELECT id,event_id,before_state,after_state,
                    proposal,model,prompt_version,created_at FROM tracking_event_reviews
                    WHERE source_id=? ORDER BY id''', (sid,), ('before_state', 'after_state', 'proposal')))
                record = dict(schema_version=VERSION, record_type='myworld_historical_observation',
                              source_id=sid, source_revision=source['source_revision'],
                              source=source['payload'], observed_at=source['observed_at'],
                              candidates=json.loads(context['candidates']) if context else None,
                              job={k: source[k] for k in ('job_id', 'status', 'attempts', 'generation', 'error', 'updated_at')},
                              accepted=dict(updates=updates, entities=entities, times=times, links=links),
                              reviews=dict(identity=identity_reviews, event=event_reviews),
                              capture_completeness='accepted_state_only', calls=[],
                              source_release=source_release)
                handle.write(compact(record) + '\n')
                counts['sources'] += 1
                counts['job_status:' + source['status']] += 1
                counts['identity_context_present'] += context is not None
                counts['entity_decisions'] += len(entities)
                counts['identity_reviews'] += len(identity_reviews)
                counts['event_reviews'] += len(event_reviews)
        connection.rollback()
    finish(output, dict(record_type='myworld_historical_export', counts=dict(counts),
                        source_release=source_release, privacy='private',
                        consistency='single_read_only_sqlite_transaction',
                        limitations=['Current accepted state; historical prompts and failed outputs were not retained.',
                                     'Job status is a snapshot, not an attempt ledger or success-rate denominator.',
                                     'Existing reviews do not establish gold labels for the entire record.']))


def validate_record(record):
    if record.get('schema_version') != VERSION or record.get('record_type') not in (
            'myworld_historical_observation', 'myworld_tracking_attempt'):
        raise ValueError('unsupported_capture_schema')
    source = record.get('source')
    if not isinstance(source, dict) or not all(isinstance(source.get(k), str) for k in ('url', 'title', 'excerpt')):
        raise ValueError('invalid_source_snapshot')
    if type(record.get('source_id')) is not int or type(record.get('source_revision')) is not int:
        raise ValueError('invalid_source_identity')
    candidates = record.get('candidates')
    if candidates is not None and (not isinstance(candidates, list) or any(
            not isinstance(c, dict) or type(c.get('id')) is not int for c in candidates)):
        raise ValueError('invalid_candidate_snapshot')
    if record['record_type'] == 'myworld_tracking_attempt':
        if not isinstance(record.get('capture_id'), str) or not record['capture_id']:
            raise ValueError('missing_capture_identity')
        if not isinstance(record.get('calls'), list):
            raise ValueError('invalid_calls')


def record_id(record):
    if record['record_type'] == 'myworld_tracking_attempt':
        return 'attempt:' + record['capture_id']
    # Keep different historical snapshots separate without claiming new attempts.
    return 'historical:' + str(record['source_id']) + ':' + digest(compact(record))[:24]


def load_records(archives, captures, deliveries=None):
    records = {}
    def add(record):
        validate_record(record)
        key = record_id(record)
        if key in records and records[key] != record:
            raise ValueError('conflicting_capture_id_use_one_frozen_copy')
        records[key] = record
    for archive in archives:
        with archive.open(encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    add(json.loads(line))
    for folder in captures:
        if folder.is_symlink():
            raise ValueError('capture_symlink')
        folder = folder.resolve()
        manifest_path = folder / 'manifest.json'
        if manifest_path.is_symlink():
            raise ValueError('capture_symlink')
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            if (manifest.get('protocol_id') != 'myworld-wdecision-extraction'
                    or manifest.get('protocol_version') != VERSION
                    or not isinstance(manifest.get('source_namespace'), str)
                    or not manifest['source_namespace'].strip()
                    or not isinstance(manifest.get('files'), list)):
                raise ValueError('unsupported_delivery_manifest')
            declared = set()
            for item in manifest['files']:
                relative = Path(item['path'])
                if (relative.is_absolute() or '..' in relative.parts or not relative.parts
                        or relative.as_posix() != item['path'] or item['path'] in declared
                        or relative == Path('manifest.json')):
                    raise ValueError('unsafe_or_duplicate_capture_path')
                declared.add(item['path'])
                path = folder / relative
                if any(p.is_symlink() for p in (path, *path.parents)):
                    raise ValueError('capture_symlink')
                if (not path.is_file() or path.stat().st_size != item['bytes']
                        or checksum(path) != item['sha256']):
                    raise ValueError('capture_integrity_mismatch')
                if item['format'] == 'json':
                    batch = [json.loads(path.read_text(encoding='utf-8'))]
                elif item['format'] == 'jsonl':
                    with path.open(encoding='utf-8') as handle:
                        batch = [json.loads(line) for line in handle if line.strip()]
                else:
                    raise ValueError('unsupported_capture_file_format')
                if len(batch) != item['record_count']:
                    raise ValueError('capture_record_count_mismatch')
                for record in batch:
                    add(record)
            actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*')
                      if p.is_file() or p.is_symlink()} - {'manifest.json'}
            if actual != declared:
                raise ValueError('capture_inventory_mismatch')
            if deliveries is not None:
                deliveries.append(dict(release_id=manifest['release_id'],
                                       source_namespace=manifest['source_namespace'],
                                       sha256=checksum(manifest_path),
                                       records=sum(f['record_count'] for f in manifest['files'])))
            continue
        for path in sorted(folder.rglob('*.json')):
            if path.is_symlink():
                raise ValueError('capture_symlink')
            # Pending worker files retain their explicit incomplete outcome.
            add(json.loads(path.read_text(encoding='utf-8')))
    return records


def group_keys(record):
    source = record['source']
    keys = {'source:' + str(record['source_id']), 'url:' + digest(source['url'])}
    # Conservative exact-normalized repost keys; do not claim semantic dedup.
    for field in ('title', 'excerpt'):
        value = normalized(source[field])
        if len(value) >= 16:
            keys.add(field + ':' + digest(value))
    accepted = record.get('accepted', {})
    for update in accepted.get('updates', []):
        keys.add('dossier:' + str(update['dossier_id']))
    for entity in accepted.get('entities', []):
        keys.add('dossier:' + str(entity['dossier_id']))
    for link in accepted.get('links', []):
        keys.add('source:' + str(link['target_source_id']))
    proposal = record.get('completion', {}).get('validated_proposal') or {}
    for value in [proposal.get('event', {})] + proposal.get('entities', []):
        if value.get('match_id') is not None:
            keys.add('dossier:' + str(value['match_id']))
    # Candidate evidence is part of the input, too. Protect the source documents
    # and candidate entities/events from crossing train/evaluation boundaries.
    for candidate in record.get('candidates') or []:
        keys.add('dossier:' + str(candidate['id']))
        for evidence in candidate.get('evidence', []):
            if evidence.get('source_id') is not None:
                keys.add('source:' + str(evidence['source_id']))
    return sorted(keys)


def partition(key):
    value = int(digest(key)[:8], 16) % 100
    return 'train' if value < 70 else 'dev' if value < 80 else 'calibration' if value < 90 else 'test'


def grouped_splits(groups, previous, previous_components=None):
    parents = {}
    def root(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    def join(first, other):
        first, other = root(first), root(other)
        if first != other:
            first, other = sorted((first, other))
            parents[other] = first

    if previous_components is not None:
        for key, component in previous_components.items():
            join(key, component)
    for keys in groups.values():
        for key in keys:
            join(keys[0], key)
    # Legacy registries only stored split names, losing old connectivity. They
    # can be migrated only with all previous observations present; a partial
    # batch cannot safely infer the absent members of a historical component.
    if previous_components is None and not previous.keys() <= parents.keys():
        raise ValueError('legacy_registry_requires_complete_previous_observations')
    components = defaultdict(list)
    for key in parents:
        components[root(key)].append(key)
    assignments = dict(previous)
    component_splits = {}
    for component, keys in components.items():
        frozen = {previous[k] for k in keys if k in previous}
        # A new bridge may join old held-out and train groups. Quarantine the
        # entire component, including its registry keys, so later incremental
        # batches cannot admit it again merely because the bridge is absent.
        split = next(iter(frozen)) if len(frozen) == 1 else 'quarantine' if frozen else partition(component)
        component_splits[component] = split
        for key in keys:
            if key not in assignments or split == 'quarantine':
                assignments[key] = split
    result = {key: (root(keys[0]), component_splits[root(keys[0])]) for key, keys in groups.items()}
    return result, assignments, {key: root(key) for key in parents}


def supervision(record):
    if record['record_type'] == 'myworld_historical_observation':
        status = record['job']['status']
        committed = status == 'done' and bool(record['accepted']['updates'])
    else:
        status = record.get('coordinator', {}).get('status', 'pending')
        committed = status == 'committed' and record.get('validation', {}).get('passed') is True
    return dict(tier='silver' if committed else 'unresolved', outcome=status,
                semantic_review='required', training_eligible=False,
                license='unknown', license_review='required')


def source_spans(source, quote):
    if not isinstance(quote, str) or not quote:
        return []
    found = []
    for field in ('title', 'excerpt'):
        start = 0
        while True:
            start = source[field].find(quote, start)
            if start < 0:
                break
            found.append(dict(field=field, start=start, end=start + len(quote)))
            start += 1
    return found


def review_items(ident, record, split):
    if record['record_type'] == 'myworld_historical_observation':
        entities = [r['payload'] for r in record['accepted']['entities']]
    else:
        entities = (record.get('completion', {}).get('validated_proposal') or {}).get('entities', [])
    for index, entity in enumerate(entities):
        name = entity.get('observed_name', entity.get('name'))
        kind = entity.get('entity_type')
        candidates = [c for c in record.get('candidates') or [] if c.get('kind') == 'entity' and c.get('entity_type') == kind]
        criteria = {str(c['id']): c['title'] for c in candidates}
        criteria.update(new='No candidate matches; a new identity is supported.',
                        ambiguous='Insufficient evidence to establish identity.',
                        conflict='Evidence contains conflicting identity claims.')
        match = entity.get('proposed_match_id', entity.get('match_id'))
        state = entity.get('state')
        label = state if state in ('new', 'ambiguous', 'conflict') else str(match) if match is not None else 'new'
        quote = entity.get('source_quote', '')
        spans = source_spans(record['source'], quote)
        flags = ['semantic_review_required', 'license_unknown']
        if record.get('candidates') is None:
            flags.append('missing_historical_candidate_context')
        if label not in criteria:
            flags.append('proposed_candidate_not_in_input')
        if quote and not spans:
            flags.append('source_quote_not_verbatim')
        if not quote:
            flags.append('source_quote_missing')
        yield dict(id=ident + ':entity:' + str(index), observation_id=ident,
                   task='myworld_entity_identity', split=split,
                   state=dict(source=record['source'], mention=dict(name=name, entity_type=kind), candidates=candidates),
                   questions={'decision': dict(type='choice', instructions='Resolve the observed identity using only the supplied evidence. Abstain when evidence is insufficient.', criteria=criteria)},
                   weak_label=label,
                   weak_label_origin='accepted_identity_state' if state else 'model_proposed_match_only',
                   source_quote=quote, source_spans=spans,
                   offset_unit='unicode_code_points', quote_presence_is_semantic_support=False,
                   flags=flags, training_eligible=False)


def prepare(archives, captures, output, previous_path=None):
    deliveries = []
    records = load_records(archives, captures, deliveries)
    namespaces = {m['source_namespace'] for m in deliveries}
    if len(namespaces) > 1:
        raise ValueError('mixed_source_namespaces')
    namespace = next(iter(namespaces), None)
    previous = {}
    previous_components = None
    if previous_path:
        registry = json.loads(previous_path.read_text())
        if registry.get('source_namespace') and namespace and registry['source_namespace'] != namespace:
            raise ValueError('incompatible_source_namespace')
        namespace = namespace or registry.get('source_namespace')
        if registry.get('schema_version') != VERSION or registry.get('policy') not in ('myworld-connected-v1', 'myworld-connected-v2'):
            raise ValueError('incompatible_split_registry')
        previous = registry['assignments']
        if any(s not in (*SPLITS, 'quarantine') for s in previous.values()):
            raise ValueError('invalid_previous_split')
        if registry['policy'] == 'myworld-connected-v2':
            previous_components = registry.get('components')
            if (not isinstance(previous_components, dict) or previous.keys() != previous_components.keys()
                    or any(v not in previous for v in previous_components.values())):
                raise ValueError('invalid_previous_components')
    groups = {ident: group_keys(record) for ident, record in records.items()}
    split_map, assignments, components = grouped_splits(groups, previous, previous_components)
    private_output(output)
    counts = Counter()
    sizes = Counter(component for component, _ in split_map.values())
    with ExitStack() as stack:
        data = stack.enter_context((output / 'observations.jsonl').open('x', encoding='utf-8'))
        review = stack.enter_context((output / 'review-queue.jsonl').open('x', encoding='utf-8'))
        handles = {s: stack.enter_context((output / ('candidate-' + s + '.jsonl')).open('x', encoding='utf-8')) for s in (*SPLITS, 'quarantine')}
        for ident, record in sorted(records.items()):
            component, split = split_map[ident]
            label = supervision(record)
            row = dict(id=ident, source_sha256=digest(compact(record['source'])), group_id=component,
                       groups=groups[ident], split=split, supervision=label, record=record)
            data.write(compact(row) + '\n')
            handles[split].write(compact(dict(id=ident, group_id=component, training_eligible=False)) + '\n')
            for item in review_items(ident, record, split):
                review.write(compact(item) + '\n')
                counts['review_items'] += 1
                counts['review_split:' + split] += 1
                counts['weak_identity:' + item['weak_label'] if item['weak_label'] in ('new', 'ambiguous', 'conflict') else 'weak_identity:match'] += 1
                counts['quote_missing_or_nonliteral'] += not bool(item['source_spans'])
            counts['observations'] += 1
            counts['split:' + split] += 1
            counts['split:' + split + ':tier:' + label['tier']] += 1
            counts['tier:' + label['tier']] += 1
            counts['outcome:' + label['outcome']] += 1
    counts['training_eligible'] = 0
    write_json(output / 'split-registry.json', dict(schema_version=VERSION, policy='myworld-connected-v2', source_namespace=namespace, assignments=assignments, components=components))
    finish(output, dict(record_type='myworld_review_dataset', privacy='private', counts=dict(counts),
                        group_count=len(sizes), largest_group=max(sizes.values(), default=0),
                        source_files=[dict(sha256=checksum(p), bytes=p.stat().st_size) for p in archives],
                        delivery_manifests=deliveries, source_namespace=namespace,
                        previous_registry_sha256=checksum(previous_path) if previous_path else None,
                        previous_keys_newly_quarantined=sum(assignments[k] == 'quarantine' and v != 'quarantine' for k, v in previous.items()),
                        split_policy='Connected source IDs, URLs, normalized titles/excerpts, accepted dossiers and candidate/evidence references; 70/10/10/10 hash allocation by component. Frozen split collisions quarantined.',
                        limitations=['Candidate and shared-entity links can form giant components; split ratios and sufficient independent evaluation are not guaranteed.',
                                     'Semantic, translated and otherwise unrecognized near-duplicates still require audit.',
                                     'All outputs are observations for review, without gold fields; no automatic training admission.',
                                     'Failed and pending attempts are retained, never converted into successful labels.',
                                     'The latest registry supersedes older split indexes, including newly quarantined historical groups.',
                                     'Licenses and semantic labels require review before training or public release.']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('--database', type=Path, required=True)
    export.add_argument('--output', type=Path, required=True)
    export.add_argument('--source-release', required=True, help='Version at snapshot time; provenance, not a claim about every historical result.')
    ingest = commands.add_parser('prepare')
    ingest.add_argument('--archive', type=Path, action='append', default=[])
    ingest.add_argument('--captures', type=Path, action='append', default=[], help='Frozen copy of worker capture JSON files; do not read concurrently changing files.')
    ingest.add_argument('--output', type=Path, required=True)
    ingest.add_argument('--previous-registry', type=Path)
    args = parser.parse_args()
    if args.command == 'export':
        export_database(args.database, args.output, args.source_release)
    else:
        if not args.archive and not args.captures:
            parser.error('provide --archive or --captures')
        prepare(args.archive, args.captures, args.output, args.previous_registry)


if __name__ == '__main__':
    main()
