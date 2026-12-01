import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class AutoReasoningCohortTests(unittest.TestCase):
    def test_variant_preserves_cases_opaque_references_and_single_greedy_seed(self):
        from scripts.training.gamer_auto_cases import prepare
        from scripts.training.gamer_constraint_cases import conditions
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);parent=root/'parent.json';refs=root/'references.json'
            original={'cases':[{'case_id':'private-example'}],'conditions':conditions('controls',0),
                      'seeds':[3,4,5,6],'selection_kind':'test-only','comparison_pairs':[]}
            parent.write_text(json.dumps(original));refs.write_bytes(b'opaque-private-targets')
            with patch('scripts.training.gamer_auto_cases.validate_selection'):
                result=prepare(parent,refs,root/'new')
            self.assertEqual(result['cases'],original['cases']);self.assertEqual(result['seeds'],[3])
            self.assertEqual([c['id'] for c in result['conditions']],['empty-greedy','auto-greedy'])
            self.assertEqual([c['reasoning'] for c in result['conditions']],[False,True])
            self.assertTrue(all(c['decoder']=='none' and c['sample'] is False for c in result['conditions']))
            self.assertTrue(all(c['seeds']==[3] for c in result['conditions']))
            self.assertEqual(result['max_new_tokens'],512);self.assertEqual(result['per_request_max_seconds'],10)
            self.assertEqual((root/'new/references.json').read_bytes(),refs.read_bytes())


if __name__=='__main__':unittest.main()
