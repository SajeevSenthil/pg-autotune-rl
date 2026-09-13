"""Standalone Qwen disk-offload diagnostic; run this file directly when needed."""
import os


def main() -> None:
    from accelerate import init_empty_weights, load_checkpoint_and_dispatch
    from transformers import AutoConfig, AutoModelForCausalLM

    model_path = r"C:\Users\josep\.cache\huggingface\hub\models--Qwen--Qwen2.5-7B-Instruct\snapshots\a09a35458c702b33eeacc393d103063234e8bc28"
    offload_dir = r"C:\Users\josep\OneDrive\Desktop\RL project 1\pg-autotune-rl\qwen_offload_test"
    os.makedirs(offload_dir, exist_ok=True)
    print("1. Loading config...", flush=True)
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    print("2. Creating empty model on meta device...", flush=True)
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(config)
    print("3. Empty model created successfully!", flush=True)
    print("4. Loading checkpoint with disk offloading...", flush=True)
    model = load_checkpoint_and_dispatch(
        model, model_path, device_map="auto", offload_folder=offload_dir, offload_state_dict=True,
    )
    print("5. QWEN OFFLOAD LOAD SUCCESS!", flush=True)
    print(type(model).__name__, flush=True)


if __name__ == "__main__":
    main()
