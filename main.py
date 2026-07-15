from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

model = Qwen3VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen3-VL-8B-Instruct", dtype="auto",
        device_map="auto",              # Splits model across GPU/CPU automatically
    trust_remote_code=True  
)
