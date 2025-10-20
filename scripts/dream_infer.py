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
Dream-style non-AR inference for Qwen-VL (and similar) using full bidirectional attention.

Example:
  python scripts/dream_infer.py \
    --model_name_or_path saves/qwen2_5vl-3b/full/sft_jedi_mix \
    --template qwen2_vl \
    --prompt "描述这张图片" \
    --image /path/to/image.jpg \
    --max_new_tokens 128 --steps 16 --temperature 0.0 --top_p 1.0

Notes:
- This script does not run evaluation. It generates a single response for a given prompt (+ optional media).
- It mirrors Dream’s key parameters (steps/temperature/top_p/top_k/alg/alg_temp) without adding extras.
"""

from __future__ import annotations

import fire
import torch

from llamafactory.chat.hf_engine import HuggingfaceEngine
from llamafactory.chat import ChatModel
from llamafactory.generation.dream import diffusion_generate


def dream_infer(
    model_name_or_path: str = "/zju_0038/pengxiang/LLaMA-Factory/saves/qwen2_5vl-3b/full/sft_jedi_mix/checkpoint-3000",
    template: str = "qwen2_vl",
    prompt: str = "turn off the item above the rate this app app",
    image: str | None = "/data/pengxiang/hf_data/aguvis-stage1/ricosca/images/37515.jpg",
    video: str | None = None,
    audio: str | None = None,
    max_new_tokens: int = 128,
    steps: int = 128,
    temperature: float = 0.0,
    top_p: float | None = None,
    top_k: int | None = None,
    alg: str = "entropy",
    alg_temp: float = 0.0,
    trust_remote_code: bool = True,
):
    # Load HF backend via ChatModel for tokenizer/processor/template/model
    chat = ChatModel(
        dict(
            model_name_or_path=model_name_or_path,
            template=template,
            infer_backend="huggingface",
            trust_remote_code=trust_remote_code,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_new_tokens=max_new_tokens,
        )
    )
    engine = chat.engine  # type: ignore[attr-defined]
    assert isinstance(engine, HuggingfaceEngine)

    # Prepare single-turn messages; mm placeholders are auto-added if missing
    messages = [{"role": "user", "content": prompt}]
    images = [image] if image else []
    videos = [video] if video else []
    audios = [audio] if audio else []

    # Reuse HF engine’s preprocessing to get prompt ids + mm inputs
    gen_kwargs, prompt_len = HuggingfaceEngine._process_args(
        engine.model,
        engine.tokenizer,
        engine.processor,
        engine.template,
        engine.generating_args,
        messages,
        system="You are a helpful assistant.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"mobile_use\", \"description\": \"Use a touchscreen to interact with a mobile device, and take screenshots.\\n* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, swiping, etc.\\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions.\\n* The screen's resolution is 1092x1932.\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.\", \"parameters\": {\"properties\": {\"action\": {\"description\": \"The action to perform. The available actions are:\\n* `key`: Perform a key event on the mobile device.\\n    - This supports adb's `keyevent` syntax.\\n    - Examples: \\\"volume_up\\\", \\\"volume_down\\\", \\\"power\\\", \\\"camera\\\", \\\"clear\\\".\\n* `click`: Click the point on the screen with coordinate (x, y).\\n* `long_press`: Press the point on the screen with coordinate (x, y) for specified seconds.\\n* `swipe`: Swipe from the starting point with coordinate (x, y) to the end point with coordinates2 (x2, y2).\\n* `type`: Input the specified text into the activated input box.\\n* `system_button`: Press the system button.\\n* `open`: Open an app on the device.\\n* `wait`: Wait specified seconds for the change to happen.\\n* `terminate`: Terminate the current task and report its completion status.\", \"enum\": [\"key\", \"click\", \"long_press\", \"swipe\", \"type\", \"system_button\", \"open\", \"wait\", \"terminate\"], \"type\": \"string\"}, \"coordinate\": {\"description\": \"(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=click`, `action=long_press`, and `action=swipe`.\", \"type\": \"array\"}, \"coordinate2\": {\"description\": \"(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=swipe`.\", \"type\": \"array\"}, \"text\": {\"description\": \"Required only by `action=key`, `action=type`, and `action=open`.\", \"type\": \"string\"}, \"time\": {\"description\": \"The seconds to wait. Required only by `action=long_press` and `action=wait`.\", \"type\": \"number\"}, \"button\": {\"description\": \"Back means returning to the previous interface, Home means returning to the desktop, Menu means opening the application background menu, and Enter means pressing the enter. Required only by `action=system_button`\", \"enum\": [\"Back\", \"Home\", \"Menu\", \"Enter\"], \"type\": \"string\"}, \"status\": {\"description\": \"The status of the task. Required only by `action=terminate`.\", \"type\": \"string\", \"enum\": [\"success\", \"failure\"]}}, \"required\": [\"action\"], \"type\": \"object\"}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
        tools=None,
        images=images,
        videos=videos,
        audios=audios,
        input_kwargs={},
    )

    input_ids: torch.Tensor = gen_kwargs["inputs"]  # [1, L_prompt]
    attn2d: torch.Tensor = gen_kwargs["attention_mask"]  # [1, L_prompt]

    # Extract mm inputs prepared by _process_args (already moved to device/dtype)
    mm_keys = set(gen_kwargs.keys()) - {"inputs", "attention_mask", "generation_config"}
    mm_inputs = {k: gen_kwargs[k] for k in mm_keys}

    eos_id = engine.template.get_stop_token_ids(engine.tokenizer)
    eos_id = eos_id[0] if isinstance(eos_id, list) and len(eos_id) else None

    out = diffusion_generate(
        model=engine.model,
        tokenizer=engine.tokenizer,
        input_ids=input_ids,
        attention_mask_2d=attn2d,
        mm_inputs=mm_inputs,
        max_new_tokens=max_new_tokens,
        steps=steps,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        eos_token_id=eos_id,
        alg=alg,
        alg_temp=alg_temp,
    )

    # Decode response after the prompt
    seq = out.sequences[0]
    resp_ids = seq[prompt_len:]
    text = engine.tokenizer.decode(resp_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    print('answer:' + text)


if __name__ == "__main__":
    fire.Fire(dream_infer)

