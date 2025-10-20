  python scripts/dream_infer.py \
    --model_name_or_path saves/qwen2_5vl-3b/full/sft_jedi_mix/checkpoint-3000 \
    --template qwen2_vl \
    --prompt "The position of this Button icon can be described as:\nLocated in the top-right corner of the product card for 'Chanise Cabbage' priced at $14.99. The icon appears next to the product's 4-star rating, overlaying the product image.\n\nHow this Button icon works:\nClicking this icon adds the selected product (Chanise Cabbage) to the shopping cart. It's a quick-action button that allows users to purchase items without navigating to the product detail page." \
    --image /data/pengxiang/hf_data/Jedi/images/figma400k/074ba6fb1b0013b749a5d9e6aea9ad4969d7fc4a91b37fbf85424119f301e060.png \
    --max_new_tokens 128 --steps 128 --temperature 0.0 --top_p 1.0