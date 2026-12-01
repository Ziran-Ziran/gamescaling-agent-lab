import copy
import unittest


class FreshFrameSelectionTests(unittest.TestCase):
    def test_selection_uses_source_order_and_excludes_used_episode_or_any_history_rgb(self):
        from scripts.training.gamer_constraint_cases import select_fresh
        known=[{'episode_id':'used','rgb':{'sha256':'old'},'history':[{'rgb':{'sha256':'past'}}]}]
        rows=[{'episode_id':ep,'task':task,'history':history,'rgb':{'sha256':digest},'sample_id':ep+':0'}
              for ep,task,history,digest in [('used','reach',[],'new'),('another','reach',[],'past'),
                ('wrong','hazard',[],'a'),('later','reach',[{}],'b'),('fresh1','reach',[],'c'),
                ('duplicate','reach',[],'c'),('fresh2','reach',[],'d')]]
        # Deliberately omit action/reward/outcome: selection must never need them.
        self.assertEqual([r['episode_id'] for r in select_fresh(rows,known,2)],['fresh1','fresh2'])
        changed=copy.deepcopy(rows)
        for index,row in enumerate(changed):row.update(action='secret'+str(index),reward=100-index)
        self.assertEqual([r['sample_id'] for r in select_fresh(rows,known,2)],
                         [r['sample_id'] for r in select_fresh(changed,known,2)])
        with self.assertRaises(ValueError):select_fresh(rows,known,3)
        with self.assertRaises(ValueError):select_fresh(rows,known,0)


if __name__=='__main__':unittest.main()
