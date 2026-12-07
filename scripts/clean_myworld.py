"""Stream immutable MyWorld source snapshots into a private, auditable text bank.

Does not turn producer proposals into gold. A separate document-time benchmark
excludes every document present in the old connected registry. The old entity /
candidate-assisted benchmark remains unchanged. Source text is never logged.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from prepare_myworld import compact, digest, checksum, normalized, group_keys

POLICY = 'mind-source-document-time-v1'
SPLITS = ('train', 'dev', 'calibration', 'test')


def canonical_url(url):
    u = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True)
             if not k.casefold().startswith('utm_') and k.casefold() not in ('fbclid', 'gclid')]
    return urlunsplit((u.scheme.casefold(), u.netloc.casefold(), u.path, urlencode(query), ''))


def await_file(path, seconds=14400):
    deadline = time.monotonic() + seconds
    while not path.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError('source_part_not_restored')
        time.sleep(5)


def verified_rows(root, release, item):
    path = root / release / item['path']
    await_file(path)
    assert not path.is_symlink() and path.stat().st_size == item['bytes']
    assert checksum(path) == item['sha256'], 'archive_hash_mismatch'
    h = hashlib.sha256(); n = 0; size = 0
    with gzip.open(path, 'rb') as handle:
        for line in handle:
            h.update(line); size += len(line); n += 1
            yield n, line
    assert n == item['rows'] and size == item['uncompressed_bytes']
    assert h.hexdigest() == item['uncompressed_sha256'], 'jsonl_hash_mismatch'


def source_problem(source):
    if not isinstance(source, dict) or not all(isinstance(source.get(k), str) for k in ('title', 'excerpt', 'url')):
        return 'invalid_source_shape'
    text = source['title'] + '\n\n' + source['excerpt']
    if len(text.strip()) < 80 or len(source['excerpt'].strip()) < 40:
        return 'insufficient_source_text'
    if '\x00' in text or text.count('\ufffd') > max(2, len(text) // 100):
        return 'broken_text_encoding'
    if len(text) < 600 and any(x in normalized(text) for x in (
            'checking your browser', 'enable javascript and cookies', 'access denied',
            'verify you are human', '403 forbidden', '404 not found')):
        return 'likely_error_page'
    u = urlsplit(source['url'])
    if u.scheme not in ('https', 'http') or not u.netloc:
        return 'invalid_source_url'
    return None


def prepare(args):
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    assert not str(args.index).startswith('/mnt/'), 'SQLite scratch must be on local NVMe'
    assert not args.index.exists()
    manifest_path = next(args.raw.glob('myworld-text*/manifest.json'))
    manifest = json.loads(manifest_path.read_text())
    registry_path = args.raw / 'cleaning-context/split-registry.json.gz'
    old = json.loads(gzip.decompress(registry_path.read_bytes()))
    assignments = old['assignments']
    counts = Counter(); parents = {}; owners = {}; meta = {}

    def root(k):
        parents.setdefault(k, k)
        while parents[k] != k:
            parents[k] = parents[parents[k]]; k = parents[k]
        return k

    def join(a, b):
        a, b = root(a), root(b)
        if a != b:
            a, b = sorted((a, b)); parents[b] = a

    db = sqlite3.connect(args.index)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE sources (id INTEGER PRIMARY KEY, record TEXT NOT NULL)')
    with (args.output / 'quarantine.jsonl').open('x') as rejected:
        for item in manifest['files']:
            if item.get('table') != 'tracking_sources':
                continue
            for line_no, raw in verified_rows(args.raw, manifest['release_id'], item):
                counts['raw_rows'] += 1
                problem = None
                locator = dict(release=manifest['release_id'], path=item['path'], line=line_no,
                               row_sha256=hashlib.sha256(raw).hexdigest())
                try:
                    row = json.loads(raw); source = json.loads(row['payload'])
                    assert type(row['id']) is int and type(row['revision']) is int
                    assert type(row['observed_at']) is int and row['observed_at'] > 0
                    problem = source_problem(source)
                    if problem:
                        raise ValueError(problem)
                except (ValueError, TypeError, KeyError, AssertionError):
                    counts['quarantined'] += 1
                    rejected.write(compact(dict(locator=locator, reason=problem or 'malformed_native_source'))+'\n')
                    continue
                sid = row['id']; text = source['title'] + '\n\n' + source['excerpt']
                keys = group_keys(dict(source=source, source_id=sid, candidates=[]))
                keys.append('canonical_url:' + digest(canonical_url(source['url'])))
                excerpt = normalized(source['excerpt'])
                if len(excerpt) >= 512:
                    keys.append('excerpt_prefix512:' + digest(excerpt[:512]))
                root(sid)
                for key in keys:
                    if key in owners:
                        join(sid, owners[key])
                    else:
                        owners[key] = sid
                excluded_old = any(k in assignments for k in keys)
                meta[sid] = (row['observed_at'], excluded_old)
                record = dict(id='native-source:'+str(sid)+':'+str(row['revision']),
                    source_id=sid, source_revision=row['revision'], observed_at=row['observed_at'],
                    source={k: source[k] for k in ('title', 'excerpt', 'url', 'domain', 'language', 'reported_at', 'source_class') if k in source},
                    state=dict(text=text), input_sha256=digest(text), locator=locator,
                    observation_sha256=digest(compact(row)), label_tier='unreviewed', training_eligible=False)
                db.execute('INSERT INTO sources VALUES (?,?)', (sid, compact(record)))
                counts['structurally_usable_rows'] += 1
            db.commit()
            print('SOURCE_PART_CLEANED', item['path'], counts['raw_rows'], flush=True)
    assert counts['raw_rows'] == manifest['tables']['tracking_sources']['expected_rows']
    groups = defaultdict(list)
    for sid in meta:
        groups[root(sid)].append(sid)
    available = sorted(t for sid, (t, excluded) in meta.items() if not excluded)
    assert len(available) >= sum(args.counts), 'insufficient_unregistered_source_documents'
    cuts = [available[int(len(available)*q)] for q in (.70, .80, .90)]

    def partition(stamp):
        return SPLITS[sum(stamp >= cut for cut in cuts)]

    eligible = defaultdict(list); registry = {}; reasons = Counter()
    for gid, members in groups.items():
        splits = {partition(meta[s][0]) for s in members}
        old_document = any(meta[s][1] for s in members)
        split = 'quarantine' if old_document or len(splits) != 1 else next(iter(splits))
        reason = 'old_registered_document' if old_document else 'temporal_boundary_group' if len(splits) != 1 else None
        reasons[reason or 'eligible_groups'] += 1
        # One representative per exact/URL/title/long-prefix group. Keep all
        # member references; this does not claim exhaustive semantic dedup.
        representative = min(members)
        registry[str(gid)] = dict(split=split, members=members, reason=reason)
        if split != 'quarantine':
            eligible[split].append((digest(POLICY+':'+str(gid)), representative, gid))
    selected = {}
    for split, n in zip(SPLITS, args.counts):
        assert len(eligible[split]) >= n, ('insufficient_split_groups', split, len(eligible[split]))
        selected.update({sid: (split, gid) for _, sid, gid in sorted(eligible[split])[:n]})
    with (args.output/'sources.jsonl').open('x') as bank, (args.output/'review-queue.jsonl').open('x') as queue:
        for sid, raw in db.execute('SELECT id,record FROM sources ORDER BY id'):
            record = json.loads(raw); record['group_id'] = str(root(sid))
            record['split'] = registry[record['group_id']]['split']
            record['dedup_representative'] = min(groups[root(sid)]) == sid
            bank.write(compact(record)+'\n')
            if sid in selected:
                record['task_id'] = 'primary-event-actor-date-place-v1'
                queue.write(compact(record)+'\n')
    db.close()
    (args.output/'split-registry.json').write_text(compact(dict(policy=POLICY, groups=registry))+'\n')
    result = dict(protocol_id='mind-myworld-source-bank-v1', privacy='private',
        source_manifest_sha256=checksum(manifest_path), previous_registry_sha256=checksum(registry_path),
        counts=dict(counts), groups=len(groups), duplicate_group_members=sum(len(v)-1 for v in groups.values()),
        group_reasons=dict(reasons), eligible_groups={s:len(eligible[s]) for s in SPLITS},
        review_queue_counts=dict(zip(SPLITS, args.counts)), temporal_cutoffs_unix=cuts, policy=POLICY,
        input_track='Frozen source.title + two newlines + source.excerpt only; no analysis/candidates/producer outputs.',
        source_use='User-authorized private local training and evaluation; no redistribution license inferred.',
        label_tier='unreviewed; 27B extraction + critique required before pilot admission; no human gold',
        limitations=['Document-time future-text split; shared entities allowed; NOT an unseen-entity benchmark.',
            'Current frozen source versions only, not reconstructed historic candidate contexts.',
            'Old connected-v2 registry preserved; all direct old document keys excluded from this separate pilot.',
            'Exact normalized text/title, canonical URL and 512-character prefix grouping; not exhaustive semantic dedup.',
            'Text-only extraction pilot; images remain separately archived and are not semantic labels.',
            'This bank is not a full attempt-ledger audit; that audit has a separate receipt.'],
        implementation_sha256=checksum(Path(__file__)))
    result['files']={p.name:dict(bytes=p.stat().st_size,sha256=checksum(p)) for p in args.output.iterdir() if p.is_file()}
    (args.output/'manifest.json').write_text(compact(result)+'\n')
    print('SOURCE_BANK_COMPLETE', compact({k:result[k] for k in ('counts','groups','eligible_groups','review_queue_counts')}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--counts', type=int, nargs=4, default=(768, 96, 96, 128), metavar=('TRAIN','DEV','CAL','TEST'))
    prepare(p.parse_args())
