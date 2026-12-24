import importlib.util
import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('holdout_runner', HERE / 'runner.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class PromptTests(unittest.TestCase):
    def test_paired_prompts_and_controls(self):
        data = HERE / 'data'
        source = json.loads((data / 'situated.json').read_text(encoding='utf-8'))
        swap = json.loads((data / 'situated_counterfactual.json').read_text(encoding='utf-8'))
        sid = source[0]['source_id']
        rows = [r for r in source + swap if r['source_id'] == sid]
        self.assertEqual(len(rows), 4)
        out, score, gen, hidden = runner.build_jobs(rows, 'test')
        self.assertEqual((len(score), len(gen), len(hidden)), (32, 44, 8))
        self.assertEqual(len(out['U']), len(out['R']))
        for i, row in enumerate(rows):
            jobs = {(w, key): msg for w, j, key, msg in gen if j == i}
            for w in ('U', 'R'):
                for key in ('direct', 'placebo', 'neutral_named', 'reply1', 'reply2'):
                    self.assertIn((w, key), jobs)
                    last = jobs[w, key][-1]['content']
                    self.assertEqual('Original question: ' in last, w == 'R')
                self.assertIn('I mean either %s or %s.' % tuple(row['candidate_years']), jobs[w, 'neutral_named'][-1]['content'])
            self.assertIn('Please answer the user', jobs['U', 'generic_reminder'][-1]['content'])
            self.assertNotIn(('R', 'generic_reminder'), jobs)
            self.assertEqual(jobs['U', 'reply1'][-1]['content'].split('\n\n')[0], row['clarifier_replies'][0])
            self.assertEqual(out['U'][i], out['R'][i])


if __name__ == '__main__':
    unittest.main()
