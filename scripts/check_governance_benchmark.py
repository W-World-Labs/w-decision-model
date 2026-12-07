"""CPU regression checks; simulated answers below are fixtures, never model scores."""
from copy import deepcopy
import json
import math
from pathlib import Path
import tempfile
import unittest

import governance_benchmark as bench
from governance_common import decision_prediction, messages


def oracle_answers(rows):
    return [dict(id=row['id'], prediction=dict(decision=row['output']['decision'],
        probabilities={k: float(k == row['output']['decision']) for k in row['questions']['decision']['criteria']}))
        for row in rows]


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)/'data'
        cls.manifest = bench.build(cls.root, groups_per_task=15)
        _, cls.splits = bench.validate(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_build_is_reproducible_and_keeps_groups_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)/'other'
            self.assertEqual(bench.build(other, groups_per_task=15), self.manifest)
            for split in bench.SPLITS:
                self.assertEqual((other/(split+'.jsonl')).read_bytes(), (self.root/(split+'.jsonl')).read_bytes())
        groups = [{r['source_group'] for r in self.splits[s]} for s in bench.SPLITS]
        self.assertTrue(all(not a & b for i, a in enumerate(groups) for b in groups[i+1:]))
        self.assertEqual(sum(len(rows) for rows in self.splits.values()), 150)
        self.assertFalse((self.root/'train.jsonl').exists())
        self.assertTrue(all(not r['training_eligible'] for rows in self.splits.values() for r in rows))

    def test_known_boundary_and_identity_examples(self):
        state = dict(lines=[dict(quantity=3, unit_cents=7)], shipping_cents=2, discount_cents=1, limit_cents=22)
        self.assertEqual(bench.solve('amount_boundary', state), 'within')
        state['limit_cents'] = 21
        self.assertEqual(bench.solve('amount_boundary', state), 'over')
        state = dict(identity_fields=['brand', 'capacity'], record={'brand': ' Beta ', 'capacity': 128, 'price': 30},
                     candidate={'brand': 'BETA', 'capacity': 128, 'price': 999})
        self.assertEqual(bench.solve('entity_attributes', state), 'same')
        state['candidate']['capacity'] = 256
        self.assertEqual(bench.solve('entity_attributes', state), 'different')

    def test_event_checker_uses_dates_and_has_unknown(self):
        state = dict(cutoff='2031-04-03', updates=[{'date': '2031-04-04', 'status': 'cancelled'},
                     {'date': '2031-04-03', 'status': 'completed'}, {'date': '2031-04-01', 'status': 'planned'}])
        self.assertEqual(bench.solve('event_updates', state), 'completed')
        state['cutoff'] = '2031-04-01'
        self.assertEqual(bench.solve('event_updates', state), 'pending')
        state['cutoff'] = '2031-03-31'
        self.assertEqual(bench.solve('event_updates', state), 'unknown')
        state['updates'].append(state['updates'][0])
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            bench.solve('event_updates', state)

    def test_label_group_and_provenance_corruption_fail(self):
        broken = deepcopy(self.splits)
        broken['dev'][0]['gold']['decision'] = 'invented'
        with self.assertRaisesRegex(ValueError, 'disagreement'):
            bench.validate_records(broken)
        broken = deepcopy(self.splits)
        moved = deepcopy(broken['dev'][0])
        moved.update(id='another-id', unit_id='another-id', split='test')
        broken['test'].append(moved)
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            bench.validate_records(broken)
        broken = deepcopy(self.splits)
        broken['dev'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete group'):
            bench.validate_records(broken)
        broken = deepcopy(self.splits)
        broken['dev'][0]['provenance']['teacher'] = 'teacher'
        with self.assertRaisesRegex(ValueError, 'provenance'):
            bench.validate_records(broken)

    def test_checksum_changes_fail_and_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data'
            bench.build(path, groups_per_task=15)
            with self.assertRaises(FileExistsError):
                bench.build(path, groups_per_task=15)
            with (path/'test.jsonl').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                bench.validate(path)

    def test_prompt_never_contains_gold_or_group_metadata(self):
        row = self.splits['test'][0]
        prompt = messages(row, decision_only=True)
        payload = json.loads(prompt[-1]['content'])
        self.assertEqual(set(payload), {'state', 'questions'})
        self.assertNotIn(row['source_group'], json.dumps(prompt))

    def test_complete_oracle_and_group_intervals(self):
        rows = self.splits['test']
        report, _ = bench.evaluate(rows, oracle_answers(rows), resamples=50)
        self.assertEqual(report['macro_task_accuracy'], 1)
        self.assertEqual(report['macro_task_group_accuracy'], 1)
        for result in report['tasks'].values():
            self.assertEqual(result['contrast_pair_accuracy'], 1)
            self.assertEqual(result['probability_metrics_on_available_rows'], {'brier': 0, 'nll': 0, 'ece15': 0})
            self.assertEqual(result['group_bootstrap_95_percentile']['group_accuracy'], [1, 1])
            self.assertEqual(result['risk_coverage'][-1]['coverage'], 1)

    def test_same_answer_fails_groups_and_ties_cannot_cherry_pick(self):
        rows = [r for r in self.splits['test'] if r['task'] == 'amount_boundary']
        answers = [dict(id=r['id'], prediction={'decision': 'within', 'probabilities': {'within': .9, 'over': .1}}) for r in rows]
        report, _ = bench.evaluate(rows, answers, resamples=50)
        m = report['tasks']['amount_boundary']
        self.assertAlmostEqual(m['accuracy'], 2/3)
        self.assertEqual(m['group_accuracy'], 0)
        self.assertEqual(m['contrast_pair_accuracy'], 0)
        self.assertEqual(m['option_permutation_consistency'], 1)  # Consistency alone does not mean correctness.
        self.assertEqual(len(m['risk_coverage']), 1)
        self.assertEqual(m['diagnostic_max_coverage_at_5pct_error'], 0)
        reversed_report, _ = bench.evaluate(list(reversed(rows)), list(reversed(answers)), resamples=50)
        self.assertEqual(report, reversed_report)

    def test_probabilities_and_labels_have_separate_coverage(self):
        rows = self.splits['test']
        answers = [dict(id=r['id'], prediction=r['output']) for r in rows]
        report, _ = bench.evaluate(rows, answers, resamples=0)
        self.assertEqual(report['macro_task_accuracy'], 1)
        for m in report['tasks'].values():
            self.assertEqual(m['probability_rows'], 0)
            self.assertNotIn('probability_metrics_on_available_rows', m)
            self.assertEqual(m['risk_coverage'], [])

    def test_missing_error_invalid_distributions_and_spoofed_gold(self):
        rows = self.splits['test']
        row = rows[0]
        label = row['output']['decision']
        good = oracle_answers([row])[0]
        for p in ({label: 1}, {k: float('nan') for k in good['prediction']['probabilities']},
                  {k: -1 for k in good['prediction']['probabilities']}):
            with self.subTest(p=p):
                answer = {'prediction': {'decision': label, 'probabilities': p}}
                self.assertEqual(bench.prediction(row, answer), (None, None))
        answer = deepcopy(good)
        answer['prediction']['decision'] = next(k for k in answer['prediction']['probabilities'] if k != label)
        self.assertEqual(bench.prediction(row, answer), (None, None))
        self.assertEqual(bench.prediction(row, dict(good, output_budget_exhausted=True)), (None, None))
        answers = oracle_answers(rows)[1:]
        answers[0]['error'] = 'timeout'
        answers[1]['gold'] = {'decision': 'do-not-trust-run-gold'}
        report, _ = bench.evaluate(rows, answers, resamples=0)
        self.assertEqual(report['missing_rows'], 1)
        self.assertEqual(sum(m['invalid_or_missing'] for m in report['tasks'].values()), 2)
        self.assertEqual(sum(m['probability_rows'] for m in report['tasks'].values()), len(rows)-2)

    def test_duplicate_and_unknown_answers_fail(self):
        rows = self.splits['test']
        answers = oracle_answers(rows)
        with self.assertRaisesRegex(ValueError, 'duplicate or unknown'):
            bench.evaluate(rows, answers+[answers[0]])
        with self.assertRaisesRegex(ValueError, 'duplicate or unknown'):
            bench.evaluate(rows, [dict(id='not-an-item')])
        with self.assertRaisesRegex(ValueError, 'duplicate JSON key'):
            bench.loads('{"id":"a","id":"b"}')

    def make_run(self, path, split, predictor=None, answers=None):
        path.mkdir()
        metadata = dict(arguments={'split': split, 'probe_per_task': 0}, data_sha256=self.manifest['sha256'][split],
            predictor_identity=predictor or {'model': 'test-fixture-no-model', 'revision': 'fixture-1'})
        bench.write_json(path/'run.json', metadata)
        (path/'predictions.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in
            (oracle_answers(self.splits[split]) if answers is None else answers)))

    def test_calibration_policy_freezes_identity_and_is_tested_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root/'cal', 'calibration')
            self.make_run(root/'test', 'test')
            policy = bench.calibrate(self.root, root/'cal', root/'policy.json', min_groups=2)
            self.assertTrue(all(setting['threshold'] == 1 for setting in policy['thresholds'].values()))
            report = bench.score(self.root, root/'test', 'test', root/'score.json', root/'policy.json', resamples=20)
            self.assertTrue(all(m['coverage'] == 1 and m['observed_risk'] == 0 for m in report['frozen_policy']['tasks'].values()))
            with self.assertRaisesRegex(ValueError, 'requested full split'):
                bench.calibrate(self.root, root/'test', root/'invalid.json', min_groups=2)
            self.make_run(root/'changed', 'test', predictor={'model': 'test-fixture-no-model', 'revision': 'fixture-2'})
            with self.assertRaisesRegex(ValueError, 'predictor changed'):
                bench.score(self.root, root/'changed', 'test', root/'invalid.json', root/'policy.json')

    def test_no_qualifying_threshold_abstains_and_label_only_cannot_calibrate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root/'cal', 'calibration')
            self.make_run(root/'test', 'test')
            policy = bench.calibrate(self.root, root/'cal', root/'policy.json', min_groups=100)
            self.assertTrue(all(setting is None for setting in policy['thresholds'].values()))
            report = bench.score(self.root, root/'test', 'test', root/'score.json', root/'policy.json', resamples=0)
            self.assertTrue(all(m['accepted'] == 0 and m['observed_risk'] is None for m in report['frozen_policy']['tasks'].values()))
            rows = self.splits['calibration']
            self.make_run(root/'labels', 'calibration', answers=[dict(id=r['id'], prediction=r['output']) for r in rows])
            with self.assertRaisesRegex(ValueError, 'needs model probabilities'):
                bench.calibrate(self.root, root/'labels', root/'invalid.json', min_groups=2)

    def test_test_errors_do_not_refit_frozen_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root/'cal', 'calibration')
            bench.calibrate(self.root, root/'cal', root/'policy.json', min_groups=2)
            answers = []
            for row in self.splits['test']:
                keys = list(row['questions']['decision']['criteria'])
                wrong = next(k for k in keys if k != row['output']['decision'])
                answers.append(dict(id=row['id'], prediction=dict(decision=wrong,
                    probabilities={k: float(k == wrong) for k in keys})))
            self.make_run(root/'test', 'test', answers=answers)
            report = bench.score(self.root, root/'test', 'test', root/'score.json', root/'policy.json', resamples=0)
            self.assertTrue(all(m['coverage'] == 1 and m['observed_risk'] == 1 for m in report['frozen_policy']['tasks'].values()))
            self.make_run(root/'partial', 'calibration', answers=oracle_answers(self.splits['calibration'])[1:])
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                bench.calibrate(self.root, root/'partial', root/'invalid.json', min_groups=2)


class ProbabilityTests(unittest.TestCase):
    def test_temperature_stability_order_and_raw_logits(self):
        result = decision_prediction(['second', 'first'], [1001, 1000], 2)
        self.assertEqual(result['decision'], 'second')
        self.assertEqual(result['option_ids'], ['second', 'first'])
        self.assertEqual(result['logits'], [1001, 1000])
        self.assertEqual(result['temperature'], 2)
        self.assertAlmostEqual(result['probabilities']['second'], 1/(1+math.exp(-.5)))
        self.assertAlmostEqual(sum(result['probabilities'].values()), 1)
        self.assertEqual(decision_prediction(['z', 'a'], [1, 1], 1)['decision'], 'z')

    def test_invalid_logits_and_temperature_fail(self):
        for keys, logits, temperature in [(['a'], [1, 2], 1), (['a', 'a'], [1, 2], 1),
            (['a'], [float('nan')], 1), (['a'], [1], 0), (['a'], [1], float('inf'))]:
            with self.subTest(keys=keys, logits=logits, temperature=temperature):
                with self.assertRaises(ValueError):
                    decision_prediction(keys, logits, temperature)


if __name__ == '__main__':
    unittest.main()
