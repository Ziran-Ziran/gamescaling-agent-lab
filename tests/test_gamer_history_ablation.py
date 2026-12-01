import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class HistoryAblationTests(unittest.TestCase):
    def test_same_current_cases_and_opaque_targets_only_past_context_changes(self):
        from scripts.training.gamer_history_ablation import prepare
        from scripts.training.gamer_constraint_cases import conditions
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);parent=root/'parent.json';refs=root/'refs.json'
            cases=[{'panel':'history','case_id':'same-current','history':[{'action':'private-past'}]}]
            original={'cases':cases,'conditions':conditions('history',1),'seeds':[3,4],
                      'max_new_tokens':2048,'per_request_max_seconds':30}
            parent.write_text(json.dumps(original));refs.write_bytes(b'opaque-current-target')
            with patch('scripts.training.gamer_history_ablation.validate_selection'):
                result=prepare(parent,refs,root/'new')
            self.assertEqual(result['cases'],cases)
            self.assertEqual(result['seeds'],[3])
            self.assertEqual([c['history_len'] for c in result['conditions']],[0,1])
            left,right=result['conditions']
            self.assertEqual({k:v for k,v in left.items() if k not in ['id','history_len']},
                             {k:v for k,v in right.items() if k not in ['id','history_len']})
            self.assertFalse(left['sample']);self.assertFalse(left['reasoning'])
            self.assertEqual(left['decoder'],'none')
            self.assertEqual(result['max_new_tokens'],2048)
            self.assertEqual(result['per_request_max_seconds'],30)
            self.assertEqual((root/'new/references.json').read_bytes(),refs.read_bytes())


if __name__=='__main__':unittest.main()
