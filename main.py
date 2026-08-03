import torch
from PIL import Image
# from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor

# model = ColQwen3_5.from_pretrained(
#     "athrael-soju/colqwen3.5-4.5B-v3",
#     torch_dtype=torch.bfloat16,
#     device_map="cuda",
#     attn_implementation="sdpa",
# )
# processor = ColQwen3_5Processor.from_pretrained("athrael-soju/colqwen3.5-4.5B-v3")

from colpali_engine.models import ColPali, ColPaliProcessor
model_name = "vidore/colpali-v1.3"

model = ColPali.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",  # or "mps" if on Apple Silicon
).eval()


from colpali_engine.models import ColPaliProcessor
processor = ColPaliProcessor.from_pretrained(model_name)