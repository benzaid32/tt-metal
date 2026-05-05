# MoE BSPM Sweep

Real-weights BSPM correctness sweep for `test_moe_fused_with_reduce`. For each (MoE layer, chunk of 8 experts), loads only those 8 real experts at kernel slot indices `[0..7]`, rigs the gate to deterministically pick all 8 slots, and validates the device output against:

- the **per-device golden** (`Reduce PCC`), and
- the **`DeepseekV3MoE` reference** (`Reference PCC`).

`reconfig_moe_cbs=True` only. 32 chunks × 1 reconfig per layer.

## Setup

```bash
export BSPM_DIR=/data/bliu/bit_sculpt/results/
export DEEPSEEK_V3_HF_MODEL=/mnt/models/deepseek-ai/DeepSeek-R1-0528-dequantized

# All chunks for one layer with reconfig=True:
TT_METAL_CLEAR_L1=1 TT_METAL_SLOW_DISPATCH_MODE=1 TT_METAL_ALLOCATOR_MODE_HYBRID=1 \
pytest --timeout=0 \
  models/demos/deepseek_v3_b1/tests/unit_tests/test_moe_mlp.py::test_moe_fused_with_reduce \
  -k 'layer{NN} and -True-fabric_2d'
```

`{NN}` is the zero-padded layer index (e.g. `layer04`). One pytest invocation runs all 32 chunks (~2 min each, ~65 min/layer).

## Results

Each row is one (layer, chunk) test. PCC values rounded to 7 decimals.

### Layer 3 — 32/32 passed (55:47 total)

| Chunk | Real expert IDs | Reduce PCC | Reference PCC |
|------:|-----------------|-----------:|--------------:|
| 0   | [0..7]     | 0.9999983 | 0.9999979 |
| 8   | [8..15]    | 0.9999984 | 0.9999979 |
| 16  | [16..23]   | 0.9999983 | 0.9999979 |
| 24  | [24..31]   | 0.9999984 | 0.9999979 |
| 32  | [32..39]   | 0.9999984 | 0.9999979 |
| 40  | [40..47]   | 0.9999984 | 0.9999979 |
| 48  | [48..55]   | 0.9999984 | 0.9999980 |
| 56  | [56..63]   | 0.9999984 | 0.9999979 |
| 64  | [64..71]   | 0.9999984 | 0.9999979 |
| 72  | [72..79]   | 0.9999985 | 0.9999980 |
| 80  | [80..87]   | 0.9999983 | 0.9999979 |
| 88  | [88..95]   | 0.9999984 | 0.9999979 |
| 96  | [96..103]  | 0.9999984 | 0.9999980 |
| 104 | [104..111] | 0.9999984 | 0.9999979 |
| 112 | [112..119] | 0.9999983 | 0.9999978 |
| 120 | [120..127] | 0.9999982 | 0.9999978 |
| 128 | [128..135] | 0.9999984 | 0.9999979 |
| 136 | [136..143] | 0.9999984 | 0.9999979 |
| 144 | [144..151] | 0.9999984 | 0.9999979 |
| 152 | [152..159] | 0.9999984 | 0.9999980 |
| 160 | [160..167] | 0.9999984 | 0.9999980 |
| 168 | [168..175] | 0.9999983 | 0.9999978 |
| 176 | [176..183] | 0.9999984 | 0.9999979 |
| 184 | [184..191] | 0.9999984 | 0.9999980 |
| 192 | [192..199] | 0.9999984 | 0.9999979 |
| 200 | [200..207] | 0.9999983 | 0.9999978 |
| 208 | [208..215] | 0.9999984 | 0.9999979 |
| 216 | [216..223] | 0.9999984 | 0.9999979 |
| 224 | [224..231] | 0.9999984 | 0.9999979 |
| 232 | [232..239] | 0.9999984 | 0.9999979 |
| 240 | [240..247] | 0.9999984 | 0.9999979 |
| 248 | [248..255] | 0.9999983 | 0.9999979 |

Min/max Reduce PCC: 0.9999982 / 0.9999985. Min/max Reference PCC: 0.9999978 / 0.9999980.
