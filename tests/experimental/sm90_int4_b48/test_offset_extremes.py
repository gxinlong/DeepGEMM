"""Exercise offset cancellation at INT4 endpoints, including checkpoint packing."""
import os
import torch
import test_sm90_int4_mega_moe as test

make_original = test.make_weights
mode = os.environ.get('B48_WEIGHT_PATTERN', 'zero')

def make_weights(e, h, i, seed):
    raw = make_original(e, h, i, seed)
    for w, sf in raw:
        if mode == 'zero':
            w.zero_()
        elif mode == 'minus8':
            w.fill_(-120)  # 0x88: two signed -8 nibbles.
        elif mode == 'plus7':
            w.fill_(119)   # 0x77: two signed +7 nibbles.
        elif mode == 'ramp':
            # Every consecutive K16 covers all signed INT4 values.
            values = torch.arange(16, device=w.device, dtype=torch.int16)
            packed = (values[::2] | (values[1::2] << 4)).to(torch.int8)
            w.copy_(packed.repeat(w.size(-1) // 8).expand_as(w))
        else:
            raise ValueError(mode)
    return raw

test.make_weights = make_weights
if os.environ.get('B48_CHECKPOINT_PACKING') == '1':
    transform_original = test.deep_gemm.transform_weights_for_fp8_int4_mega_moe_sm90
    def transform(l1, l2, **kwargs):
        pairs = []
        for w, sf in (l1, l2):
            offset_bytes = w.contiguous().view(torch.uint8) ^ 0x88
            pairs.append((offset_bytes.view(torch.int32), sf))
        return transform_original(*pairs, packing='compressed-tensors')
    test.deep_gemm.transform_weights_for_fp8_int4_mega_moe_sm90 = transform

if __name__ == '__main__':
    test.main()
