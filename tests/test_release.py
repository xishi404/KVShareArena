import json
import subprocess
import sys
import unittest
from pathlib import Path

from kvsharearena.data import ANCHOR_SLUGS, FROZEN_N, check_manifest, load_anchors, load_queryset
from kvsharearena.schema import validate
from kvsharearena.scoring import paired, pgr, qa_f1, score_doc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/queryset'


class ReleaseTests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(check_manifest(DATA), {})

    def test_frozen_sets(self):
        for subset, n in FROZEN_N.items():
            rows, meta = load_queryset(subset, DATA)
            self.assertEqual(len(rows), n)
            self.assertEqual(len({r['_id'] for r in rows}), n)
            self.assertTrue(meta['manifest_checked'])
            for r in rows:
                self.assertTrue({'_id', 'context', 'input', 'answers', 'chunks'} <= set(r))

    def test_anchors_every_model(self):
        for slug in ANCHOR_SLUGS:
            anchors, _ = load_anchors(slug)
            for subset, n in FROZEN_N.items():
                a = anchors['tracks']['re'][subset]
                self.assertEqual(a['n'], n)
                self.assertGreater(a['oracle_mean'], a['floor_mean'])

    def test_per_question_references(self):
        anchors, _ = load_anchors('qwen3-8b')
        for subset in FROZEN_N:
            rows, _ = load_queryset(subset, DATA, n=100)
            ids = {r['_id'] for r in rows}
            for ref in ('floor', 'oracle', 'naive_pos'):
                self.assertEqual(ids, set(anchors['tracks']['re'][subset][ref]))

    def test_scoring(self):
        self.assertEqual(qa_f1('The cat.', ['cat']), 1)
        self.assertEqual(qa_f1('', ['cat']), 0)
        self.assertEqual(pgr(0.1, 0.2, 0.6), -0.25)
        self.assertIsNone(pgr(0.1, 0.2, 0.2))
        result = paired({'a': 1, 'b': 0}, {'a': 1, 'b': 0}, 'same')
        self.assertEqual(result['ci95'], [0, 0])
        self.assertTrue(result['ci_contains_zero'])

    def test_real_example(self):
        doc = json.loads((ROOT / 'examples/position_alignment_hotpotqa.json').read_text())
        anchors, _ = load_anchors()
        result = score_doc(doc, anchors, 're', 'hotpotqa')
        self.assertEqual(result['n'], 100)
        self.assertAlmostEqual(result['f1_mean'], 0.2740, places=4)
        self.assertAlmostEqual(result['pgr'], -0.1961, places=4)
        self.assertEqual(result['pgr_basis'], 'per-question references on the same questions')
        self.assertEqual(result['self_reported_f1_drift_items'], 0)
        # A historical quality-only record must not pass as a complete submission.
        self.assertTrue(validate(doc))

    def test_full_set_means(self):
        rows, _ = load_queryset('multifieldqa_en', DATA)
        doc = {'results': [{'_id': r['_id'], 'pred': r['answers'][0], 'golds': r['answers'], 'f1_raw': 1.0}
                           for r in rows]}
        anchors, _ = load_anchors('llama-3.1-8b-instruct')
        result = score_doc(doc, anchors, 're', 'multifieldqa_en')
        self.assertEqual(result['pgr_basis'], 'full-set means')
        self.assertAlmostEqual(result['f1_mean'], 1.0)
        self.assertIsNotNone(result['pgr'])

    def test_partial_run_without_references(self):
        rows, _ = load_queryset('qasper', DATA)
        doc = {'results': [{'_id': r['_id'], 'pred': '', 'golds': r['answers'], 'f1_raw': 0.0}
                           for r in rows[500:510]]}
        anchors, _ = load_anchors('qwen3-14b')
        self.assertIsNone(score_doc(doc, anchors, 're', 'qasper')['pgr'])

    def test_report_coverage(self):
        notes = [json.loads(s) for s in (DATA / 'agent_reports/hotpotqa_notes.jsonl').read_text().splitlines()]
        questions, _ = load_queryset('hotpotqa', DATA, n=100)
        self.assertEqual({r['_id'] for r in notes}, {r['_id'] for r in questions})
        anchors, _ = load_anchors('qwen3-8b')
        for ref in ('floor', 'oracle', 'naive_pos'):
            self.assertEqual({r['_id'] for r in notes}, set(anchors['tracks']['ar']['hotpotqa'][ref]))

    def test_cli_cpu_only(self):
        result = subprocess.run([sys.executable, '-m', 'kvsharearena.cli', '--help'], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode())


if __name__ == '__main__':
    unittest.main()
