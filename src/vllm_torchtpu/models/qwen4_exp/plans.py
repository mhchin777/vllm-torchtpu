# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Parallel plans Qwen4Exp is served with, described as plain data.

Nothing reads PLANS at serve time. Each plan equals its reviewed snapshot under
validation/plan_snapshots/ and is named by its layout; it stays a literal so
tools read it without importing the package.
"""

PLANS = {
    "tp8_ep8": {
        "accelerator": "tpu7x",
        "topology": "2x2x1",
        "tp": 8,
        "dp": 1,
        "ep": 8,
        "pp": 1,
        "enable_expert_parallel": True,
        "kv_cache_dtype": "fp8",
        "quantization": "fp8",
        "variant": "default",
    },
}
