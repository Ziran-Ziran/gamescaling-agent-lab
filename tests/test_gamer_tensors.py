import unittest

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'optional torch CPU dependency unavailable')
class InputTensorFingerprintTests(unittest.TestCase):
    def test_pixel_mask_and_multimodal_substitutions_change_identity(self):
        from scripts.training.gamer_tensors import tensor_fingerprints
        batch={'input_ids':torch.tensor([[1,2]]),'attention_mask':torch.ones(1,2,dtype=torch.long),
               'mm_token_type_ids':torch.zeros(1,2,dtype=torch.long),
               'pixel_values':torch.tensor([[.1,.2,.3]]),'image_grid_thw':torch.tensor([[1,1,1]])}
        expected=tensor_fingerprints(batch)
        self.assertEqual(expected,tensor_fingerprints({k:v.clone() for k,v in batch.items()}))
        for key in ['pixel_values','attention_mask','mm_token_type_ids']:
            bad={k:v.clone() for k,v in batch.items()};bad[key].reshape(-1)[0]+=1
            with self.subTest(key=key):self.assertNotEqual(expected[key],tensor_fingerprints(bad)[key])
        with self.assertRaises(ValueError):tensor_fingerprints(dict(batch,labels=torch.tensor([1])))

    def test_bfloat16_is_hashed_as_bytes_without_precision_conversion(self):
        from scripts.training.gamer_tensors import tensor_fingerprints
        value=torch.tensor([[1.,2.]],dtype=torch.bfloat16)
        result=tensor_fingerprints({'pixel_values':value})['pixel_values']
        self.assertEqual(result['dtype'],'torch.bfloat16')
        self.assertEqual(result['shape'],[1,2])
        self.assertNotEqual(result,tensor_fingerprints({'pixel_values':value.float()})['pixel_values'])


if __name__=='__main__':unittest.main()
