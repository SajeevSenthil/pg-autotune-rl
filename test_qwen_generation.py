from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

p = r".\models\Qwen2.5-1.5B-Instruct"

print("Loading tokenizer...", flush=True)
tok = AutoTokenizer.from_pretrained(
    p,
    local_files_only=True
)

print("Loading Qwen 1.5B...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    p,
    local_files_only=True,
    dtype=torch.float16
).to("cuda")

print("Model loaded on:", next(model.parameters()).device, flush=True)

messages = [
    {
        "role": "user",
        "content": (
            "You are a PostgreSQL tuning agent. "
            "Given a database workload with high latency, "
            "suggest one PostgreSQL tuning action in JSON format."
        )
    }
]

text = tok.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tok(
    text,
    return_tensors="pt"
).to("cuda")

print("Generating response...", flush=True)

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False
    )

response = tok.decode(
    output[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True
)

print("\n===== QWEN RESPONSE =====")
print(response)
print("=========================")

print(
    "GPU memory used:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)