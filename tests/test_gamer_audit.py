import copy
from pathlib import Path
import unittest
from test_gamer_cases import sample, ACTION


def fixture():
    from scripts.training.gamer_cases import case_from_row
    from scripts.training.gamer_compare import assess
    case = case_from_row(sample(), 'controls', Path('.'))
    condition = dict(id='stock', panel='controls', explicit=False, reasoning=True, history_len=0, sample=True)
    manifest = {'cases': [case], 'conditions': [condition], 'seeds': [1]}
    full = '<think></think>' + ACTION
    row = {'case_id': case['case_id'], 'condition': 'stock', 'seed': 1, 'full_text': full,
           'runtime_error': None, 'history_count': 0, 'start_ns': 10, 'encoded_ns': 20,
           'end_ns': 30, 'encode_ms': .00001, 'inference_ms': .00001, 'total_ms': .00002,
           'peak_cuda_allocated_mib': 1, 'peak_cuda_reserved_mib': 2}
    row.update(assess(full, case))
    return manifest, [row], {case['case_id']: {'action': ACTION, 'kind': 'expert-action-agreement'}}


class GamerAuditTests(unittest.TestCase):
    def api(self):
        from scripts.training import gamer_audit
        return gamer_audit

    def test_recomputes_scores_and_rejects_modified_flags(self):
        m = self.api(); manifest, rows, refs = fixture()
        report = m.verify_rows(manifest, rows, refs)
        self.assertEqual(report['groups']['stock']['control_valid'], 1)
        self.assertEqual(report['groups']['stock']['reference_match'], 1)
        bad = copy.deepcopy(rows); bad[0]['control_valid'] = False
        with self.assertRaises(ValueError): m.verify_rows(manifest, bad, refs)

    def test_missing_duplicate_or_unplanned_request_is_rejected(self):
        m = self.api(); manifest, rows, refs = fixture()
        for bad in [[], rows + rows, [dict(rows[0], seed=999)]]:
            with self.subTest(bad=bad), self.assertRaises(ValueError): m.verify_rows(manifest, bad, refs)

    def test_cannot_forge_history_count_or_timing(self):
        m = self.api(); manifest, rows, refs = fixture()
        for field, value in [('history_count', 5), ('total_ms', 20), ('end_ns', 0)]:
            bad = copy.deepcopy(rows); bad[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): m.verify_rows(manifest, bad, refs)

    def test_encoded_input_identity_rejects_token_or_grid_substitution(self):
        m=self.api()
        from scripts.training.gamer_compare import digest_json
        import hashlib
        row={'rendered_sha256':hashlib.sha256(b'prompt').hexdigest(),
             'input_ids_sha256':digest_json([1,2,3]),'input_tokens':3,
             'image_grid_thw':[[1,16,16]],'image_sizes':[[256,256]]}
        m.validate_encoded_input(row,'prompt',[1,2,3],[[1,16,16]],[[256,256]])
        for key,value in [('input_ids_sha256',digest_json([1,9,3])),('input_tokens',2),
                          ('image_grid_thw',[[1,32,32]]),('image_sizes',[[128,128]])]:
            bad=dict(row);bad[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                m.validate_encoded_input(bad,'prompt',[1,2,3],[[1,16,16]],[[256,256]])
        tensors={'pixel_values':{'dtype':'torch.float32','shape':[1,3],'sha256':'a'*64}}
        recorded=dict(row,input_tensor_fingerprints=tensors)
        m.validate_encoded_input(recorded,'prompt',[1,2,3],[[1,16,16]],[[256,256]],tensors)
        changed={'pixel_values':dict(tensors['pixel_values'],sha256='b'*64)}
        with self.assertRaises(ValueError):
            m.validate_encoded_input(recorded,'prompt',[1,2,3],[[1,16,16]],[[256,256]],changed)

    def test_greedy_seed_subset_is_not_duplicated_or_paired_with_missing_runs(self):
        m=self.api();manifest,rows,refs=fixture()
        manifest['seeds']=[1,2]
        explicit=dict(manifest['conditions'][0],id='explicit')
        greedy=dict(explicit,id='greedy',sample=False,seeds=[1])
        manifest['conditions']=[explicit,greedy]
        planned=[dict(rows[0],condition='explicit',seed=1),
                 dict(rows[0],condition='greedy',seed=1),
                 dict(rows[0],condition='explicit',seed=2)]
        report=m.verify_rows(manifest,planned,refs)
        self.assertEqual(report['groups']['greedy']['requests'],1)
        self.assertEqual(report['paired']['explicit->greedy']['pairs'],1)

    def test_explicit_frozen_pairs_are_scored_and_unknown_pairs_rejected(self):
        m=self.api();manifest,rows,refs=fixture()
        first=dict(manifest['conditions'][0],id='left');second=dict(first,id='right')
        manifest['conditions']=[first,second];manifest['comparison_pairs']=[['left','right']]
        rows=[dict(rows[0],condition='left'),dict(rows[0],condition='right')]
        report=m.verify_rows(manifest,rows,refs)
        self.assertEqual(report['paired']['left->right']['pairs'],1)
        manifest['comparison_pairs']=[['left','missing']]
        with self.assertRaises(ValueError):m.verify_rows(manifest,rows,refs)

    def test_retained_inactive_panel_does_not_waive_active_coverage(self):
        manifest,rows,refs=fixture()
        inactive=copy.deepcopy(manifest['cases'][0])
        inactive.update(panel='history',case_id='retained-history')
        manifest['cases'].append(inactive);refs[inactive['case_id']]=dict(next(iter(refs.values())))
        report=self.api().verify_rows(manifest,rows,refs)
        self.assertEqual(report['requests'],1)
        self.assertEqual(report['unique_cases'],2)
        self.assertEqual(report['groups']['stock']['requests'],1)
        with self.assertRaises(ValueError):self.api().verify_rows(manifest,[],refs)


if __name__ == '__main__': unittest.main()
