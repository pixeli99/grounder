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

"""
HuggingFace inference script with dataset loop, designed for multimodal models
like Qwen2.5-VL. It mirrors scripts/vllm_infer.py but runs on transformers
generate() via the ChatModel abstraction, and saves predictions as JSONL.

Usage example:

  python scripts/hf_infer.py \
    --model_name_or_path saves/qwen2_5vl-3b/full/sft_jedi_mix \
    --template qwen2_vl \
    --dataset your_dataset_name \
    --dataset_dir data \
    --save_name generated_predictions.jsonl \
    --max_new_tokens 512 --temperature 0.0 --top_p 1.0

Notes:
- Works with image/video/audio examples if your dataset provides them.
- For labels, it decodes tokens with IGNORE_INDEX masked out, like vllm_infer.
- This script focuses on single-sample generation per loop to keep the
  multimodal collation simple and robust across varying media shapes.
"""

from __future__ import annotations

import json
from typing import Optional

import fire
from tqdm import tqdm
from transformers import Seq2SeqTrainingArguments

from llamafactory.chat import ChatModel
from llamafactory.data import get_dataset
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.hparams import get_infer_args


def hf_infer(
    model_name_or_path: str,
    adapter_name_or_path: str | None = None,
    dataset: str = "alpaca_en_demo",
    dataset_dir: str = "data",
    template: str = "default",
    cutoff_len: int = 2048,
    max_samples: Optional[int] = None,
    save_name: str = "generated_predictions.jsonl",
    temperature: float = 0.95,
    top_p: float = 0.7,
    top_k: int = 50,
    max_new_tokens: int = 1024,
    repetition_penalty: float = 1.0,
    skip_special_tokens: bool = True,
    default_system: Optional[str] = None,
    enable_thinking: bool = True,
):
    """Batch inference using HuggingFace backend over a tokenized dataset.

    Parameters largely mirror scripts/vllm_infer.py for familiarity.
    """
    # Build a ChatModel for generation (HF backend).
    chat_model = ChatModel(
        dict(
            model_name_or_path=model_name_or_path,
            adapter_name_or_path=adapter_name_or_path,
            template=template,
            infer_backend="huggingface",
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            trust_remote_code=True,
        )
    )

    # Reuse infer args to construct dataset arguments; use the same template.
    model_args, data_args, _, _ = get_infer_args(
        dict(
            model_name_or_path=model_name_or_path,
            adapter_name_or_path=adapter_name_or_path,
            dataset=dataset,
            dataset_dir=dataset_dir,
            template=template,
            cutoff_len=cutoff_len,
            max_samples=max_samples,
            preprocessing_num_workers=16,
            default_system=default_system,
            enable_thinking=enable_thinking,
        )
    )

    # Load tokenized dataset consistent with factory preprocessing
    training_args = Seq2SeqTrainingArguments(output_dir="dummy_dir")
    dataset_module = get_dataset(
        chat_model.engine.template,
        model_args,
        data_args,
        training_args,
        stage="ppo",  # matches scripts/vllm_infer.py behavior
        tokenizer=chat_model.engine.tokenizer,
        processor=chat_model.engine.processor,
    )
    train_dataset = dataset_module["train_dataset"]

    # Iterate samples and generate
    all_prompts, all_preds, all_labels = [], [], []
    for i in tqdm(range(len(train_dataset)), desc="HF inference"):
        sample = train_dataset[i]

        # Decode prompt exactly as stored (keep special tokens to preserve placeholders)
        prompt_text = chat_model.engine.tokenizer.decode(
            sample["input_ids"], skip_special_tokens=False
        )

        # Prepare media objects as lists for ChatModel
        images = sample.get("images") or []
        videos = sample.get("videos") or []
        audios = sample.get("audios") or []

        # Single-turn message with the fully materialized prompt (includes any placeholders)
        messages = [{"role": "user", "content": prompt_text}]

        responses = chat_model.chat(messages, images=images, videos=videos, audios=audios)
        pred = responses[0].response_text if responses else ""

        # Optional label decode (mask IGNORE_INDEX)
        labels_ids = sample.get("labels")
        if labels_ids is not None:
            label_tokens = list(filter(lambda x: x != IGNORE_INDEX, labels_ids))
            label_text = chat_model.engine.tokenizer.decode(label_tokens, skip_special_tokens=skip_special_tokens)
        else:
            label_text = ""

        all_prompts.append(prompt_text if not skip_special_tokens else chat_model.engine.tokenizer.decode(
            sample["input_ids"], skip_special_tokens=True
        ))
        all_preds.append(pred)
        all_labels.append(label_text)

    # Write outputs
    with open(save_name, "w", encoding="utf-8") as f:
        for text, pred, label in zip(all_prompts, all_preds, all_labels):
            f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")

    print("*" * 70)
    print(f"{len(all_prompts)} total generated results have been saved at {save_name}.")
    print("*" * 70)


if __name__ == "__main__":
    fire.Fire(hf_infer)

