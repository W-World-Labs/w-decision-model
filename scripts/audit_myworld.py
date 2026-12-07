"""Full immutable archive audit, v1 identity dedup and image integrity checks.

Native partial attempts stay unresolved. No reconstructed calls or semantic gold.
SQLite metadata lives on local NVMe; data and private sidecars remain on NFS.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import sqlite3
import tarfile

from clean_myworld import await_file, verified_rows
from prepare_myworld import compact, checksum, digest, validate_record, record_id, source_spans

JSON_COLUMNS = {
    'news_items':('ai_analysis',), 'news_source_versions':('payload',),
    'tracking_sources':('payload',), 'tracking_entity_decisions':('payload',),
    'tracking_identity_contexts':('candidates',), 'tracking_event_times':('payload',),
    'tracking_event_links':('assessment',), 'tracking_event_link_history':('before_state','after_state'),
    'tracking_event_reviews':('before_state','after_state','proposal'),
}


def main(args):
    os.umask(0o077); args.output.mkdir(parents=True,exist_ok=False)
    assert not str(args.index).startswith('/mnt/') and not args.index.exists()
    db=sqlite3.connect(args.index);db.execute('PRAGMA journal_mode=WAL')
    db.execute('CREATE TABLE observations (id TEXT,sha TEXT,ref TEXT,invalid INTEGER,duplicates INTEGER DEFAULT 0, PRIMARY KEY(id,sha))')
    counts=Counter();table_rows=Counter();states=Counter()
    rejects=(args.output/'issues.jsonl').open('x')
    def issue(ref,reason):
        counts['issue:'+reason]+=1;rejects.write(compact(dict(locator=ref,reason=reason))+'\n')
    def observe(record, ref):
        counts['v1_raw_rows']+=1
        try:
            canonical=compact(record); sha=digest(canonical); ident=record_id(record)
        except (ValueError,TypeError,KeyError):
            counts['v1_unidentifiable_rows']+=1;issue(ref,'unidentifiable_capture');return
        invalid=0
        try:
            validate_record(record)
            if record['record_type']=='myworld_tracking_attempt':
                assert type(record.get('validation',{}).get('passed')) is bool
                assert record.get('coordinator',{}).get('status') in (
                    'pending','committed','retry_or_failed','candidate_context_changed','source_changed','stale')
        except (ValueError,TypeError,KeyError,AssertionError):
            invalid=1;issue(ref,'invalid_v1_structure_or_state')
        old=db.execute('SELECT 1 FROM observations WHERE id=? AND sha=?',(ident,sha)).fetchone()
        if old:
            db.execute('UPDATE observations SET duplicates=duplicates+1 WHERE id=? AND sha=?',(ident,sha))
            counts['v1_exact_duplicates']+=1;return
        db.execute('INSERT INTO observations(id,sha,ref,invalid) VALUES(?,?,?,?)',(ident,sha,compact(ref),invalid))
        proposal=((record.get('completion') or {}).get('validated_proposal') or {}) if not invalid else {}
        for entity in proposal.get('entities',[]):
            quote=entity.get('source_quote')
            if quote:
                counts['producer_entity_quotes']+=1
                if not source_spans(record.get('source',{}),quote):
                    issue(ref,'producer_entity_quote_not_in_frozen_source')
        counts['v1_calls']+=len(record.get('calls',[]))
    manifest_path=next(args.raw.glob('myworld-text*/manifest.json'));manifest=json.loads(manifest_path.read_text())
    mapper_path=args.raw/'cleaning-context/producer-v1-mapper.py'
    spec=importlib.util.spec_from_file_location('frozen_mapper',mapper_path);mapper=importlib.util.module_from_spec(spec);spec.loader.exec_module(mapper)
    ordered=sorted(manifest['files'], key=lambda f:(0,-int(f['path'].split('part-')[1].split('.')[0]))
                   if f['table']=='tracking_worker_attempts' else (1,f['path']))
    for item in ordered:
        table=item['table']
        for line, raw in verified_rows(args.raw,manifest['release_id'],item):
            ref=dict(release=manifest['release_id'],path=item['path'],line=line,row_sha256=hashlib.sha256(raw).hexdigest())
            table_rows[table]+=1
            try:
                row=json.loads(raw)
                assert isinstance(row,dict) and set(row)=={c['name'] for c in manifest['tables'][table]['columns']}
            except (ValueError,AssertionError,TypeError):
                issue(ref,'malformed_native_row');continue
            for column in JSON_COLUMNS.get(table,()):
                value=row.get(column)
                if isinstance(value,str) and value.strip():
                    try:json.loads(value)
                    except ValueError:issue(ref,'malformed_nested_json:'+table+':'+column)
            if table=='tracking_worker_attempts':
                states[str(row.get('capture_state'))]+=1
                if row.get('capture_state')=='execution_result' and row.get('acknowledged_at') is not None:
                    try:record=mapper.observation(row)
                    except (ValueError,TypeError,KeyError):issue(ref,'unmappable_execution_result');continue
                    observe(record,ref)
                else:
                    counts['native_attempts_unresolved']+=1
        db.commit()
        print('NATIVE_PART_AUDITED',table,item['path'],table_rows[table],flush=True)
    for table, definition in manifest['tables'].items():
        assert table_rows[table]==definition['expected_rows'],('native_table_count_mismatch',table)
    legacy=json.loads(next(args.raw.glob('myworld-legacy*/drive-verification.json')).read_text())
    archive=args.raw/legacy['release_id']/legacy['path'];await_file(archive)
    assert archive.stat().st_size==legacy['bytes'] and checksum(archive)==legacy['sha256']
    legacy_rows=0
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            path=PurePosixPath(member.name)
            assert not path.is_absolute() and '..' not in path.parts and (member.isfile() or member.isdir())
            if not member.isfile() or not member.name.endswith('.json'):continue
            raw=tar.extractfile(member).read()
            try:record=json.loads(raw)
            except ValueError:
                issue(dict(release=legacy['release_id'],path=member.name),'malformed_legacy_json');continue
            if isinstance(record,dict) and record.get('record_type')=='myworld_tracking_attempt':
                observe(record,dict(release=legacy['release_id'],path=member.name,row_sha256=hashlib.sha256(raw).hexdigest()))
                legacy_rows+=1
    assert legacy_rows==legacy['summary']['records'];db.commit()
    conflicts=db.execute('SELECT id FROM observations GROUP BY id HAVING COUNT(*)>1').fetchall()
    for (ident,) in conflicts:
        for sha,ref in db.execute('SELECT sha,ref FROM observations WHERE id=?',(ident,)):
            issue(json.loads(ref),'conflicting_capture_id_versions')
        db.execute('UPDATE observations SET invalid=1 WHERE id=?',(ident,))
    db.commit()
    with (args.output/'observation-index.jsonl').open('x') as out:
        for ident,sha,ref,invalid,dups in db.execute('SELECT * FROM observations ORDER BY id,sha'):
            out.write(compact(dict(observation_id=ident,observation_sha256=sha,locator=json.loads(ref),exact_duplicates=dups,
                structurally_usable=not invalid,training_eligible=False,label_tier='unreviewed'))+'\n')
    counts['v1_distinct_versions']=db.execute('SELECT COUNT(*) FROM observations').fetchone()[0]
    counts['v1_distinct_ids']=db.execute('SELECT COUNT(DISTINCT id) FROM observations').fetchone()[0]
    counts['v1_quarantined_versions']=db.execute('SELECT COUNT(*) FROM observations WHERE invalid=1').fetchone()[0]
    counts['v1_accepted_structure_versions']=counts['v1_distinct_versions']-counts['v1_quarantined_versions']
    counts['v1_conflicting_ids']=len(conflicts)
    assert counts['v1_raw_rows']==counts['v1_distinct_versions']+counts['v1_exact_duplicates']+counts['v1_unidentifiable_rows']
    db.close()
    images_path=next(args.raw.glob('myworld-news-images*/manifest.json'));images=json.loads(images_path.read_text())
    from PIL import Image
    image_hashes=set(); image_bytes=0
    with (args.output/'image-index.jsonl').open('x') as image_index:
        for item in images['files']:
            if not item['path'].endswith('.tar.gz'):
                # JSONL reference rows are checked below, including counts/hash.
                for line,raw in verified_rows(args.raw,images['release_id'],item):
                    try:
                        reference=json.loads(raw);assert isinstance(reference,dict)
                    except (ValueError,AssertionError):
                        issue(dict(release=images['release_id'],path=item['path'],line=line),'invalid_image_reference')
                    counts['image_reference_rows']+=1
                continue
            path=args.raw/images['release_id']/item['path'];await_file(path)
            assert path.stat().st_size==item['bytes'] and checksum(path)==item['sha256']
            part_images=0;part_bytes=0
            with tarfile.open(path,'r|gz') as tar:
                for member in tar:
                    name=PurePosixPath(member.name)
                    assert member.isfile() and len(name.parts)==3 and name.parts[0]=='images'
                    sha=name.name;assert len(sha)==64 and all(c in '0123456789abcdef' for c in sha) and name.parts[1]==sha[:2]
                    raw=tar.extractfile(member).read();assert len(raw)==member.size and hashlib.sha256(raw).hexdigest()==sha
                    assert sha not in image_hashes;image_hashes.add(sha);part_images+=1;part_bytes+=len(raw)
                    info=dict(sha256=sha,bytes=len(raw),archive=item['path'],decode_status='valid')
                    try:
                        with Image.open(io.BytesIO(raw)) as im:
                            info.update(width=im.width,height=im.height,format=im.format);im.verify()
                    except Exception:
                        info['decode_status']='invalid';issue(dict(sha256=sha,path=item['path']),'image_decode_failed')
                    image_index.write(compact(info)+'\n')
            assert part_images==item['images'] and part_bytes==item['uncompressed_bytes']
            image_bytes+=part_bytes
            print('IMAGE_PART_AUDITED',item['path'],len(image_hashes),flush=True)
    rejects.close()
    result=dict(protocol_id='mind-myworld-full-archive-audit-v1',privacy='private',counts=dict(counts),
        native_table_rows=dict(table_rows),native_attempt_states=dict(states),legacy_rows=legacy_rows,
        unique_image_files=len(image_hashes),image_bytes=image_bytes,
        source_manifest_sha256=checksum(manifest_path),image_manifest_sha256=checksum(images_path),
        mapper_sha256=checksum(mapper_path),implementation_sha256=checksum(Path(__file__)),
        limitations=['Structural/integrity audit and exact canonical ID dedup only; no semantic gold.',
            'Partial/final-only native attempts remain unresolved; no fabricated source/calls/negative labels.',
            'Decode-valid images are not labeled or admitted to this text-only Mind pilot.',
            'Canonical v1 identities are within the pinned global producer namespace.'])
    result['files']={p.name:dict(sha256=checksum(p),bytes=p.stat().st_size) for p in args.output.iterdir() if p.is_file()}
    (args.output/'manifest.json').write_text(compact(result)+'\n')
    print('FULL_ARCHIVE_AUDIT_COMPLETE',compact(dict(counts=counts,images=len(image_hashes))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--index',type=Path,required=True)
    main(p.parse_args())
