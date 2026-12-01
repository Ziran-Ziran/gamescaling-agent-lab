"""Content identity of every declared model input BEFORE device transfer."""
import hashlib

from scripts.training.data import require

INPUT_KEYS={'input_ids','attention_mask','mm_token_type_ids','pixel_values','image_grid_thw'}


def tensor_fingerprints(batch):
    import torch
    require(batch and set(batch)<=INPUT_KEYS,'unexpected model input; labels are forbidden')
    result={}
    for name,value in batch.items():
        require(isinstance(value,torch.Tensor),'model inputs must be tensors')
        value=value.detach().cpu().contiguous()
        # Byte view also supports BF16 without a lossy float conversion.
        raw=value.reshape(-1).view(torch.uint8).numpy().tobytes()
        result[name]={'dtype':str(value.dtype),'shape':list(value.shape),
                      'sha256':hashlib.sha256(raw).hexdigest()}
    return result
