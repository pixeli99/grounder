# Copyright 2025 the LlamaFactory team.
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

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F


@dataclass
class DreamGenerationOutput:
    sequences: torch.Tensor  # [B, L]


def _make_bidirectional_4d_mask(attn2d: torch.Tensor, model_dtype: torch.dtype) -> torch.Tensor:
    """Expand 2D attention mask to 4D additive mask without causal triangular.

    Input:  attn2d (bsz, seq_len) int/long tensor. 0 = pad, equal non-zero values = same packed segment.
    Output: (bsz, 1, seq_len, seq_len) float mask, allowed positions are 0, disallowed are -inf.
    """
    device = attn2d.device
    zero = torch.tensor(0.0, dtype=model_dtype, device=device)
    neg_inf = torch.tensor(torch.finfo(model_dtype).min, dtype=model_dtype, device=device)

    non_padding = (attn2d != 0).unsqueeze(1).unsqueeze(2)
    indices = attn2d.unsqueeze(1).unsqueeze(2)
    indices_t = attn2d.unsqueeze(1).unsqueeze(3)
    allowed = (indices == indices_t) & non_padding
    return torch.where(allowed, zero, neg_inf)


def _filter_logits(logits: torch.Tensor, top_k: Optional[int], top_p: Optional[float]) -> torch.Tensor:
    """Apply top-k and/or top-p filtering to logits.

    Args:
        logits: [..., V]
    Returns:
        filtered logits with -inf on filtered tokens.
    """
    if top_k is not None and top_k > 0:
        topk_vals, _ = torch.topk(logits, k=min(top_k, logits.size(-1)))
        kth = topk_vals[..., -1, None]
        logits = torch.where(logits < kth, torch.tensor(float('-inf'), device=logits.device, dtype=logits.dtype), logits)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        # Mask tokens with cumulative prob > top_p
        mask = cumprobs > top_p
        # Keep first token above the threshold
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_logits = torch.where(mask, torch.tensor(float('-inf'), device=logits.device, dtype=logits.dtype), sorted_logits)
        # Unsort back
        logits = torch.empty_like(sorted_logits).scatter_(-1, sorted_indices, sorted_logits)

    return logits


@torch.inference_mode()
def diffusion_generate(
    model: "torch.nn.Module",
    tokenizer: "Any",
    input_ids: torch.Tensor,  # [B, L_prompt]
    attention_mask_2d: Optional[torch.Tensor] = None,  # [B, L_prompt]
    mm_inputs: Optional[dict[str, Any]] = None,
    max_new_tokens: int = 128,
    steps: int = 16,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    eos_token_id: Optional[int] = None,
    alg: str = "entropy",
    alg_temp: float = 0.0,
) -> DreamGenerationOutput:
    """Dream-style non-AR iterative masked generation with fully bidirectional attention.

    Notes:
    - Mirrors Dream eval interface minimally: supports steps/temperature/top_p/top_k/alg/alg_temp.
    - Uses shift alignment: logits[:, :-1] predict tokens at positions 1..L-1.
    - Only supports batch size 1 for simplicity.
    """
    assert input_ids.dim() == 2 and input_ids.size(0) == 1, "Only batch=1 is supported in this simple decoder."
    device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype

    x = input_ids.to(device)
    bsz, prompt_len = x.size(0), x.size(1)

    # Build target range: append mask tokens
    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is None:
        raise RuntimeError("Tokenizer has no mask_token_id; ensure <mask> was added at load time.")

    target_len = max_new_tokens
    tgt = torch.full((bsz, target_len), mask_token_id, dtype=x.dtype, device=device)
    x = torch.cat([x, tgt], dim=1)  # [1, prompt_len + target_len]

    # Build 2D mask (all ones for simple case)
    if attention_mask_2d is None:
        attn2d = torch.ones_like(x)
    else:
        attn2d = torch.cat([attention_mask_2d.to(device), torch.ones_like(tgt)], dim=1)

    # Prepare static mm inputs (use prompt-only bounds; safe since we only append at tail)
    static_mm = {}
    if mm_inputs is not None:
        for k, v in mm_inputs.items():
            if isinstance(v, torch.Tensor):
                static_mm[k] = v.to(device)
            else:
                static_mm[k] = v

    # Track which positions are still masked (only target range)
    gen_range = torch.arange(prompt_len, prompt_len + target_len, device=device)
    masked = torch.ones(target_len, dtype=torch.bool, device=device)

    attn_impl = getattr(getattr(model, "config", None), "_attn_implementation", None)
    can_use_4d = attn_impl != "flash_attention_2"

    for t in range(1, steps + 1):
        # Build attention mask (4D additive if supported)
        inputs = {"input_ids": x}
        if can_use_4d:
            attn4d = _make_bidirectional_4d_mask(attn2d, model_dtype)
            inputs["attention_mask"] = attn4d
        else:
            # Fallback: pass 2D mask; model might still apply causal mask internally.
            inputs["attention_mask"] = attn2d

        if static_mm:
            inputs.update(static_mm)

        outputs = model(**inputs)
        logits = outputs.logits  # [1, L, V]
        logits = logits[:, :-1, :]  # shift: predict token at pos i using logits at i-1

        # Consider only target positions
        prevpos = gen_range - 1  # logits positions
        pos_logits = logits[0, prevpos, :]  # [target_len, V]

        # Temperature + filtering for candidate sampling
        if temperature and temperature > 0:
            pos_logits = pos_logits / temperature
        pos_logits = _filter_logits(pos_logits, top_k=top_k, top_p=top_p)

        probs = F.softmax(pos_logits, dim=-1)
        p_max, tokens = torch.max(probs, dim=-1)  # [target_len]

        # Selection schedule: linear fraction; rank by entropy (Dream default)
        if alg == "entropy":
            entropy = -(probs * (probs.clamp_min(1e-12).log())).sum(dim=-1)  # [target_len]
            conf_rank = torch.argsort(entropy)  # low entropy first
        else:
            # fallback: rank by confidence (1 - p_max)
            conf_rank = torch.argsort(-p_max)

        num_should_lock = int((t / steps) * target_len)
        num_locked = (~masked).sum().item()
        num_select = max(0, num_should_lock - num_locked)
        if num_select > 0:
            # pick among currently masked positions only
            masked_indices = torch.nonzero(masked, as_tuple=False).squeeze(-1)
            # retain order per ranking
            masked_rank = [idx for idx in conf_rank.tolist() if idx in masked_indices.tolist()]
            pick = masked_rank[:num_select]
            if pick:
                pick = torch.tensor(pick, device=device, dtype=torch.long)
                x[0, gen_range[pick]] = tokens[pick]
                masked[pick] = False

        # Early stop if no masked tokens left
        if not masked.any():
            break

    # Finalize: replace remaining masks with top-1 predictions of the last step
    if masked.any():
        x[0, gen_range[masked]] = tokens[masked]

    # Truncate at eos if provided
    # if eos_token_id is not None:
    #     seq = x[0, :]
    #     eos_locs = (seq == eos_token_id).nonzero(as_tuple=False)
    #     if eos_locs.numel() > 0:
    #         end = eos_locs[0].item() + 1
    #         x = x[:, :end]

    return DreamGenerationOutput(sequences=x)

