"""Frozen cohort byte identity must survive Windows/Linux serialization."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_gamer_cases import sample


class FrozenCohortByteTests(unittest.TestCase):
    def test_all_cohort_writers_use_utf8_lf_and_hash_the_actual_parent(self):
        from scripts.training import gamer_cases,gamer_history_cohort,gamer_randomization
        from scripts.training.data import sha256_file
        initial=[];historical=[]
        for task in ['reach','hazard','keydoor']:
            for index in range(8):
                row=copy.deepcopy(sample());row.update(task=task,episode_id=f'{task}-{index}',
                     sample_id=f'{task}-{index}:0',frame_id=0,history=[])
                initial.append(row)
        for index in range(12):
            row=copy.deepcopy(sample());row.update(episode_id=f'past-{index}',sample_id=f'past-{index}:2')
            historical.append(row)
        def audited(root,*args):
            return (historical if Path(root).name=='behavior' else initial+historical),{
                'root':str(root),'splits_path':str(Path(root)/'splits.json'),
                'episodes_sha256':'a'*64,'splits_sha256':'b'*64,'report':{}}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);template=root/'template.txt';template.write_bytes(b'template')
            with patch.object(gamer_cases,'audited_rows',side_effect=audited),\
                 patch.object(gamer_history_cohort,'audited_rows',side_effect=audited):
                gamer_cases.prepare(root/'expert',root/'behavior',template,root/'main')
                gamer_history_cohort.prepare(root/'expert',template,root/'history')
            gamer_randomization.prepare(root/'main/cases.json',root/'main/references.json',root/'paired')
            for folder in ['main','history','paired']:
                for path in (root/folder).glob('*.json'):
                    raw=path.read_bytes()
                    with self.subTest(folder=folder,file=path.name):
                        self.assertNotIn(b'\r\n',raw)
                        self.assertEqual(raw,json.dumps(json.loads(raw),indent=2).encode('utf-8'))
            paired=json.loads((root/'paired/cases.json').read_bytes())
            self.assertEqual(paired['parent_manifest_sha256'],sha256_file(root/'main/cases.json'))


if __name__=='__main__':unittest.main()
