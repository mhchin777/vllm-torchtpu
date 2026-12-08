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
"""Host-to-device weight uploads that finish before the host copy is released."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch_tpu._internal import sync

if TYPE_CHECKING:
    import torch


def upload(tensors: list[torch.Tensor], device: torch.device) -> list[torch.Tensor]:
    """Copies of ``tensors`` on ``device``, materialized before this returns.

    TPU eager mode defers device work, so the copies are synchronized here
    rather than after their host sources may have been freed.
    """
    copies = [t.to(device, copy=True) for t in tensors]
    if device.type == "tpu":
        sync.synchronize(tensors=copies, wait=True)
    return copies
