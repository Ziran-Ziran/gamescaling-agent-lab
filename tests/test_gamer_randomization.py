import unittest


class RequestSeedTests(unittest.TestCase):
    def test_seed_is_paired_within_case_and_distinct_across_cases(self):
        from scripts.training.gamer_randomization import request_seed
        self.assertEqual(request_seed(7,'a','shared-v1'),7)
        seed=request_seed(7,'a','per-case-sha256-v1')
        self.assertEqual(seed,request_seed(7,'a','per-case-sha256-v1'))
        self.assertNotEqual(seed,request_seed(7,'b','per-case-sha256-v1'))
        self.assertNotEqual(seed,request_seed(8,'a','per-case-sha256-v1'))
        with self.assertRaises(ValueError):request_seed(7,'a','unknown')

    def test_explicit_seed_budget_can_exclude_duplicate_greedy_runs(self):
        from scripts.training.gamer_randomization import prepare
        from pathlib import Path
        import json,tempfile
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            parent={'cases':[{'case_id':'x','panel':'controls'}],
                    'conditions':[{'id':'stock','panel':'controls','sample':True},
                                  {'id':'greedy','panel':'controls','sample':False}],
                    'source_witnesses':{'controls':{}}}
            (root/'parent.json').write_text(json.dumps(parent))
            (root/'refs.json').write_text(json.dumps({'x':{'action':'unused'}}))
            result=prepare(root/'parent.json',root/'refs.json',root/'new',seed_start=10,seed_count=2,exclude_greedy=True)
            self.assertEqual(result['seeds'],[10,11])
            self.assertEqual([c['id'] for c in result['conditions']],['stock'])


if __name__=='__main__':unittest.main()
