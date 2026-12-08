# qwen4_exp: Qwen4Exp (Qwen3.8-Flash-Next) on vllm-torchtpu

Serves `Qwen/Qwen3.8-Flash-Next-FP8` (`Qwen4ExpForConditionalGeneration`, text
only). Qwen4-MoE configs (`Qwen/Qwen4-35B-A3B`) load through the same package;
only their config parsing is tested (`tests/models/qwen4_exp/test_qwen4_moe_config.py`).

Supported: the `default` variant in [variants.py](variants.py), with the
parallel plans in [plans.py](plans.py). A plan is a description, not a launch
config: nothing reads it at serve time. Each plan has a reviewed copy under
`validation/plan_snapshots/<plan>.json`, and `tests/models/qwen4_exp/test_plans.py`
fails when the two differ, so editing a plan means editing its snapshot in the
same change.

| plan | slice | layout | KV cache | weights |
|---|---|---|---|---|
| `tp8_ep8` | tpu7x 2x2x1 | TP 8, expert parallel over the 8 devices | fp8 | fp8 (block 128) |

The `tp8_ep8` plan as a launch:

    vllm serve <checkpoint dir> --tensor-parallel-size 8 --enable-expert-parallel \
        --kv-cache-dtype fp8 --language-model-only

Not supported yet (`config.py` refuses them at startup): speculative decoding
(MTP), data, pipeline and context parallelism.

`experimental/` is a sandbox that nothing outside it imports (the
`qwen4-exp-core-isolation` import contract). `experimental/variants.py` and
`experimental/profiles.py` list candidate variants and launch profiles; no
launch flag selects them yet. To promote one, move its variant into
`variants.py`, add its plan to `plans.py`, and commit the plan's snapshot.
