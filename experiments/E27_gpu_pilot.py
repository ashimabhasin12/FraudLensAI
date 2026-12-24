import torch
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification

assert torch.cuda.is_available()

name = "distilbert-base-uncased"

print("Loading tokenizer...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(name)

print("Loading model...", flush=True)
model = AutoModelForSequenceClassification.from_pretrained(
    name,
    num_labels=2
).cuda()

model.train()

texts = [
    "Software developer with Python experience required.",
    "Earn money immediately with no experience required."
] * 4

inputs = tokenizer(
    texts,
    padding="max_length",
    truncation=True,
    max_length=256,
    return_tensors="pt"
)

inputs = {
    k: v.cuda() for k, v in inputs.items()
}

labels = torch.tensor([0, 1] * 4).cuda()

optimizer = torch.optim.AdamW(
    model.parameters(), lr=2e-5
)

torch.cuda.reset_peak_memory_stats()

with torch.autocast(
    device_type="cuda",
    dtype=torch.float16
):
    output = model(**inputs, labels=labels)

scaler = torch.amp.GradScaler("cuda")
scaler.scale(output.loss).backward()
scaler.step(optimizer)
scaler.update()

torch.cuda.synchronize()

print("Loss:", output.loss.item())
print("Peak allocated GPU memory (GB):",
      round(torch.cuda.max_memory_allocated() / 1024**3, 3))
print("Peak reserved GPU memory (GB):",
      round(torch.cuda.max_memory_reserved() / 1024**3, 3))
print("E27 GPU PILOT COMPLETE")
