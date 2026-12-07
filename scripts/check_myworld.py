"""Data-boundary, evidence-location and held-out leakage regressions (CPU only)."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import prepare_myworld as dataset


def observation(sid=1):
    return dict(schema_version=1, record_type='myworld_historical_observation',
                source_id=sid, source_revision=0,
                source=dict(url='https://example.test/' + str(sid), title='示例新闻标题',
                            excerpt='🙂甲公司收购乙公司。甲公司收购乙公司。', domain='example.test'),
                candidates=[dict(id=9, kind='entity', entity_type='organization', title='甲公司')],
                job=dict(status='done'),
                accepted=dict(updates=[dict(dossier_id=9)], links=[], entities=[
                    dict(dossier_id=9, payload=dict(observed_name='甲公司', entity_type='organization',
                                                   state='matched', proposed_match_id=9,
                                                   source_quote='甲公司收购乙公司'))]))


class MyWorldDataTests(unittest.TestCase):
    def test_unicode_offsets_are_exact_and_preserve_multiple_occurrences(self):
        source = observation()['source']
        spans = dataset.source_spans(source, '甲公司收购乙公司')
        self.assertEqual([s['start'] for s in spans], [1, 10])
        for span in spans:
            self.assertEqual(source[span['field']][span['start']:span['end']], '甲公司收购乙公司')
        self.assertEqual(dataset.source_spans(source, '甲公司…乙公司'), [])

    def test_transitive_groups_and_candidate_evidence_are_kept_together(self):
        a, b, c = observation(1), observation(2), observation(3)
        b['candidates'] = [dict(id=10, evidence=[dict(source_id=1)])]
        c['candidates'] = [dict(id=10)]
        for r in (b, c):
            r['accepted'] = dict(updates=[], entities=[], links=[])
        groups = {str(r['source_id']): dataset.group_keys(r) for r in (a, b, c)}
        result, _, _ = dataset.grouped_splits(groups, {})
        self.assertEqual(len(set(result.values())), 1)

    def test_later_bridge_quarantines_instead_of_moving_frozen_test(self):
        old = {'source:1': 'train', 'source:2': 'test'}
        result, registry, components = dataset.grouped_splits({'new': ['source:1', 'source:2']}, old)
        self.assertEqual(result['new'][1], 'quarantine')
        self.assertEqual(registry, {'source:1': 'quarantine', 'source:2': 'quarantine'})
        reversed_result, _, _ = dataset.grouped_splits({'new': ['source:2', 'source:1']}, old)
        self.assertEqual(result, reversed_result)
        later, _, _ = dataset.grouped_splits({'later': ['source:1']}, registry, components)
        self.assertEqual(later['later'][1], 'quarantine')

    def test_bridge_also_quarantines_absent_historical_group_members(self):
        old = {'source:1': 'train', 'source:2': 'train', 'source:3': 'test'}
        _, registry, components = dataset.grouped_splits(
            {'old-train': ['source:1', 'source:2'], 'old-test': ['source:3']}, old)
        result, registry, components = dataset.grouped_splits(
            {'bridge': ['source:1', 'source:3']}, registry, components)
        self.assertEqual(result['bridge'][1], 'quarantine')
        self.assertEqual(set(registry.values()), {'quarantine'})
        later, _, _ = dataset.grouped_splits({'absent-before': ['source:2']}, registry, components)
        self.assertEqual(later['absent-before'][1], 'quarantine')
        with self.assertRaisesRegex(ValueError, 'legacy_registry_requires_complete'):
            dataset.grouped_splits({'partial': ['source:1']}, old)

    def test_http_success_and_local_validation_do_not_establish_commit(self):
        r = dict(record_type='myworld_tracking_attempt', validation={'passed': True}, coordinator={'status': 'pending'})
        self.assertEqual(dataset.supervision(r)['tier'], 'unresolved')
        r['coordinator']['status'] = 'committed'
        result = dataset.supervision(r)
        self.assertEqual(result['tier'], 'silver')
        self.assertFalse(result['training_eligible'])
        r['validation']['passed'] = False
        self.assertEqual(dataset.supervision(r)['tier'], 'unresolved')

    def test_pipeline_keeps_failures_and_never_invents_gold_or_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'raw.jsonl'
            accepted = observation()
            failed = observation(2)
            failed['job']['status'] = 'failed'
            failed['candidates'] = None
            failed['accepted'] = dict(updates=[], entities=[], links=[])
            archive.write_text('\n'.join(dataset.compact(r) for r in (accepted, failed)) + '\n')
            output = root / 'prepared'
            dataset.prepare([archive], [], output)
            records = [json.loads(l) for l in (output / 'observations.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 2)
            self.assertIsNone(records[1]['record']['candidates'])
            self.assertEqual(records[1]['supervision']['tier'], 'unresolved')
            manifest = json.loads((output / 'manifest.json').read_text())
            self.assertEqual(manifest['counts']['training_eligible'], 0)
            review = json.loads((output / 'review-queue.jsonl').read_text())
            self.assertNotIn('gold', review)
            self.assertNotIn('output', review)
            self.assertFalse(review['training_eligible'])
            self.assertNotIn('state', review['state']['mention'])
            self.assertEqual(output.stat().st_mode & 0o077, 0)
            for path in output.iterdir():
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError):
                dataset.prepare([archive], [], output)

    def test_unknown_schema_is_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / 'raw.jsonl'
            r = observation()
            r['schema_version'] = 2
            raw.write_text(dataset.compact(r))
            with self.assertRaisesRegex(ValueError, 'unsupported_capture_schema'):
                dataset.prepare([raw], [], root / 'output')
            self.assertFalse((root / 'output').exists())

    def test_export_is_read_only_and_excludes_product_users_and_review_actor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / 'snapshot.db'
            with sqlite3.connect(db) as c:
                c.executescript('''
                    CREATE TABLE tracking_sources(id,url,revision,payload,observed_at);
                    CREATE TABLE tracking_jobs(id,kind,target_id,status,attempts,generation,error,updated_at);
                    CREATE TABLE tracking_identity_contexts(source_id,candidates);
                    CREATE TABLE tracking_dossiers(id,kind);
                    CREATE TABLE tracking_updates(id,source_id,dossier_id);
                    CREATE TABLE tracking_entity_decisions(source_id,observed_name,dossier_id,state,payload);
                    CREATE TABLE tracking_event_times(source_id,payload);
                    CREATE TABLE tracking_event_links(source_id,event_id,target_event_id,relation,assessment);
                    CREATE TABLE tracking_identity_reviews(id,source_id,observed_name,from_id,to_id,action,before_reviewed,after_reviewed,actor,reason,created_at);
                    CREATE TABLE tracking_event_reviews(id,source_id,event_id,before_state,after_state,proposal,model,prompt_version,created_at);
                    CREATE TABLE users(secret);
                    INSERT INTO users VALUES('account-secret-not-for-dataset');
                    INSERT INTO tracking_jobs VALUES(11,'resolve',1,'failed',3,4,'model_validation_failed',100);
                    INSERT INTO tracking_identity_reviews VALUES(1,1,'甲公司',9,10,'confirm',0,1,'private-reviewer-sub','private-reviewer-comment',100);
                ''')
                c.execute('INSERT INTO tracking_sources VALUES(?,?,?,?,?)', (1, 'https://example.test/1', 0, dataset.compact(observation()['source']), 100))
            before = dataset.checksum(db)
            output = root / 'export'
            dataset.export_database(db, output, 'synthetic-release')
            self.assertEqual(before, dataset.checksum(db))
            text = (output / 'observations.jsonl').read_text()
            self.assertNotIn('account-secret', text)
            self.assertNotIn('private-reviewer', text)
            r = json.loads(text)
            self.assertIsNone(r['candidates'])
            self.assertEqual(r['job']['status'], 'failed')
            self.assertEqual(r['calls'], [])


if __name__ == '__main__':
    unittest.main()
