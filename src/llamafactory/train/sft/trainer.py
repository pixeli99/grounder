# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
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

import json
import os
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ...extras.packages import is_transformers_version_greater_than
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import PreTrainedTokenizer, ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> None:
        # Configure FP8 environment if enabled
        if model_args is not None and model_args.fp8:
            configure_fp8_environment(model_args)
        if is_transformers_version_greater_than("4.46"):
            kwargs["processing_class"] = kwargs.pop("tokenizer")
        else:
            self.processing_class: PreTrainedTokenizer = kwargs.get("tokenizer")

        super().__init__(**kwargs)
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        # Verify FP8 status after trainer initialization (accelerator should be available)
        if model_args is not None and model_args.fp8 and hasattr(self, "accelerator"):
            verify_fp8_status(self.accelerator, model_args)

    @override
    def create_optimizer(self) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer()

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(self, model, inputs, *args, **kwargs):
        """Minimal diffusion-style denoising loss.

        If a mask token is available (either tokenizer.mask_token_id or token "<mask>" was added),
        run diffusion loss by randomly masking response tokens (labels != IGNORE_INDEX) and
        reconstructing them with CE over masked positions only. Otherwise fallback to SFT loss.
        """
        mask_token_id = self._get_mask_token_id()
        if mask_token_id is None:
            assert False
            return super().compute_loss(model, inputs, *args, **kwargs)

        labels = inputs.get("labels", None)
        src_mask = (labels == IGNORE_INDEX) if labels is not None else None

        final_loss, _ = self.diffusion_forward(
            model=model,
            x=inputs["input_ids"],
            batch_inputs=inputs,
            src_mask=src_mask,
            mask_token_id=mask_token_id,
        )
        return final_loss

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        mask_token_id = self._get_mask_token_id()
        if mask_token_id is None:
            loss, generated_tokens, _ = super().prediction_step(
                model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
            )
            if generated_tokens is not None and self.args.predict_with_generate:
                generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
                generated_tokens = generated_tokens.contiguous()
            return loss, generated_tokens, labels

        src_mask = (labels == IGNORE_INDEX) if labels is not None else None
        loss, _ = self.diffusion_forward(
            model=model,
            x=inputs["input_ids"],
            batch_inputs=inputs,
            src_mask=src_mask,
            mask_token_id=mask_token_id,
        )
        return loss, None, None

    # ======== Minimal DLM helpers (no time/focal reweighting) ========
    def _get_mask_token_id(self) -> Optional[int]:
        """Return tokenizer.mask_token_id if available; otherwise None.

        The mask token is added at tokenizer load time if missing.
        """
        tok = getattr(self, "processing_class", None)
        if tok is None:
            return None
        mtid = getattr(tok, "mask_token_id", None)
        if isinstance(mtid, int) and mtid >= 0:
            return mtid
        return None

    def transition(self, x_0: torch.Tensor, sigma: torch.Tensor, maskable_mask: torch.Tensor, mask_token_id: int) -> torch.Tensor:
        """Apply random masking at rate `sigma` on maskable positions."""
        move_indices = (torch.rand_like(x_0, dtype=torch.float, device=x_0.device) < sigma) & maskable_mask
        return torch.where(move_indices, torch.tensor(mask_token_id, device=x_0.device, dtype=x_0.dtype), x_0)

    def diffusion_forward(
        self,
        model: "torch.nn.Module",
        x: torch.Tensor,
        batch_inputs: dict[str, Union["torch.Tensor", Any]],
        src_mask: Optional[torch.Tensor] = None,
        mask_token_id: int = -1,
        sampling_eps: float = 1e-3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute diffusion denoising loss with minimal masking only.

        - Sample t ~ U[e, 1-e]; sigma = t
        - Mask response tokens (labels != IGNORE_INDEX) at probability sigma
        - Forward with replaced input_ids; preserve all other multimodal/attention fields
        - CE over masked positions only (no time/focal reweighting)
        Returns (final_loss, unweighted_loss)
        """
        bsz = x.size(0)
        device = x.device
        if src_mask is None:
            src_mask = torch.zeros_like(x, dtype=torch.bool, device=device)

        # Sample noise level
        t = (1 - sampling_eps) * torch.rand(bsz, device=device) + sampling_eps
        sigma = t[:, None]  # (B, 1)

        # Apply noise to input (only where labels are valid)
        maskable_mask = ~src_mask
        x_t = self.transition(x, sigma, maskable_mask=maskable_mask, mask_token_id=mask_token_id)

        # Prepare model inputs: replace input_ids only; do not pass labels to model
        model_inputs = {k: v for k, v in batch_inputs.items() if k != "labels"}
        model_inputs["input_ids"] = x_t

        # Override attention mask to be bidirectional (non-causal) if backend supports 4D/boolean mask.
        attn2d = batch_inputs.get("attention_mask", None)
        attn_impl = getattr(getattr(self, "model", None), "config", None)
        attn_impl = getattr(attn_impl, "_attn_implementation", None)
        if isinstance(attn2d, torch.Tensor) and attn2d.dim() == 2 and attn_impl != "flash_attention_2":
            # Build 4D boolean mask with block-diagonal segments and without lower-tri constraint
            model_inputs["attention_mask"] = self._make_bidirectional_4d_mask(attn2d)
        elif attn_impl == "flash_attention_2":
            # FA2 does not currently accept custom 4D additive masks; training remains causal in this mode.
            # For true bidirectional DLM behavior, prefer sdpa/eager attention implementation.
            logger.warning_rank0_once(
                "flash_attention_2 backend detected: bidirectional DLM attention mask not applied. "
                "Consider switching to sdpa/eager for proper DLM denoising."
            )

        outputs = model(**model_inputs)
        logits = outputs.logits  # [B, T, V]

        # Shift for teacher-forcing alignment
        logits = logits[:, :-1]
        x_target = x[:, 1:]
        loss_mask = (x_t == mask_token_id)[:, 1:]

        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_target = x_target.reshape(-1)
        token_loss = F.cross_entropy(flat_logits, flat_target, reduction="none").float().view(bsz, -1)
        token_loss = token_loss.masked_fill(~loss_mask, 0)

        denom = loss_mask.sum().clamp(min=1)
        final_loss = token_loss.sum() / denom
        unweighted_loss = token_loss.sum() / denom  # identical here (no reweighting)
        return final_loss, unweighted_loss

    def _make_bidirectional_4d_mask(self, attention_mask_with_indices: torch.Tensor) -> torch.Tensor:
        """Expand 2D attention mask-with-indices to 4D additive mask without causal triangular.

        Semantics follow LLaMA-Factory's prepare_4d_attention_mask, but we drop the tril (causal) constraint
        and return a float mask compatible with both eager and SDPA backends.

        Input:  (bsz, seq_len) int tensor. 0 = pad, equal non-zero values = same packed segment.
        Output: (bsz, 1, seq_len, seq_len) float mask, where allowed positions are 0, disallowed are -inf.
        """
        # Determine dtype for attention mask additions
        try:
            model_dtype = next(self.model.parameters()).dtype  # type: ignore[attr-defined]
        except Exception:
            model_dtype = torch.bfloat16

        zero = torch.tensor(0.0, dtype=model_dtype, device=attention_mask_with_indices.device)
        neg_inf = torch.tensor(torch.finfo(model_dtype).min, dtype=model_dtype, device=attention_mask_with_indices.device)

        non_padding = (attention_mask_with_indices != 0).unsqueeze(1).unsqueeze(2)
        indices = attention_mask_with_indices.unsqueeze(1).unsqueeze(2)
        indices_t = attention_mask_with_indices.unsqueeze(1).unsqueeze(3)

        # Allowed positions: same segment AND non-padding (no lower-triangular/causal restriction)
        allowed = (indices == indices_t) & non_padding
        mask4d = torch.where(allowed, zero, neg_inf)
        return mask4d

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        decoded_inputs = self.processing_class.batch_decode(dataset["input_ids"], skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
