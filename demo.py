from transformers import AutoProcessor
aa = AutoProcessor.from_pretrained("/zju_0038/zeyuliu/train_model/Qwen2.5-VL-3B-Instruct", trust_remote_code=True)
print(aa)