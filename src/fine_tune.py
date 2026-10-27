"""Stages 3-4: tokenize the audio with Spark-TTS BiCodec and fine-tune the 0.5B language model.

    python -m src.fine_tune --dataset YOUR_USER/Elara-TTS-Data --push-to YOUR_USER/Elara-TTS-Egyptian

Requires a GPU, `unsloth`, `trl`, the Spark-TTS code (`git clone https://github.com/SparkAudio/Spark-TTS`) and the
weights (downloaded automatically). The dataset must already be normalized (see src/prepare_dataset.py); text is not
normalized again here. Tokens: HF_TOKEN / WANDB_API_KEY environment variables.
"""
import argparse
import os
import sys

SPARK_REPO_DIR = "Spark-TTS"
SPARK_MODEL_DIR = "Spark-TTS-0.5B"
MAX_SEQ_LENGTH = 2048
WAV2VEC_LAYERS = (11, 14, 16)  # hidden states averaged into the acoustic feature

audio_tokenizer = None  # set in init_audio_tokenizer()


def init_audio_tokenizer(device="cuda"):
    global audio_tokenizer
    sys.path.append(SPARK_REPO_DIR)
    from sparktts.models.audio_tokenizer import BiCodecTokenizer

    audio_tokenizer = BiCodecTokenizer(SPARK_MODEL_DIR, device)
    return audio_tokenizer


def extract_wav2vec2_features(wavs):
    """Average of Wav2Vec2 hidden states 11, 14 and 16 for a batch of one waveform."""
    if wavs.shape[0] != 1:
        raise ValueError(f"Expected batch size 1, but got shape {wavs.shape}")
    processed = audio_tokenizer.processor(wavs.squeeze(0).cpu().numpy(), sampling_rate=16000,
                                          return_tensors="pt", padding=True)
    input_values = processed.input_values.to(audio_tokenizer.feature_extractor.device)
    output = audio_tokenizer.feature_extractor(input_values)
    if output.hidden_states is None:
        raise ValueError("Wav2Vec2Model did not return hidden states (set output_hidden_states=True).")
    if any(layer >= len(output.hidden_states) for layer in WAV2VEC_LAYERS):
        raise IndexError(f"Layers {WAV2VEC_LAYERS} out of range for {len(output.hidden_states)} hidden states.")
    return sum(output.hidden_states[layer] for layer in WAV2VEC_LAYERS) / len(WAV2VEC_LAYERS)


def formatting_audio_func(example):
    """Turn (audio, text) into one training string with BiCodec global + semantic tokens."""
    import torch
    import torchaudio.transforms as T
    from sparktts.utils.audio import audio_volume_normalize

    text = f"{example['source']}: {example['text']}" if "source" in example else example["text"]
    audio = example["audio"]["array"]
    sampling_rate = example["audio"]["sampling_rate"]
    target_sr = audio_tokenizer.config["sample_rate"]
    if sampling_rate != target_sr:
        audio = T.Resample(orig_freq=sampling_rate, new_freq=target_sr)(torch.from_numpy(audio).float()).numpy()
    if audio_tokenizer.config["volume_normalize"]:
        audio = audio_volume_normalize(audio)

    ref_wav = audio_tokenizer.get_ref_clip(audio)
    device = audio_tokenizer.device
    wav_tensor = torch.from_numpy(audio).unsqueeze(0).float().to(device)
    ref_tensor = torch.from_numpy(ref_wav).unsqueeze(0).float().to(device)
    feat = extract_wav2vec2_features(wav_tensor)

    semantic_ids, global_ids = audio_tokenizer.model.tokenize(
        {"wav": wav_tensor, "ref_wav": ref_tensor, "feat": feat.to(device)})
    global_tokens = "".join(f"<|bicodec_global_{i}|>" for i in global_ids.squeeze().cpu().numpy())
    semantic_tokens = "".join(f"<|bicodec_semantic_{i}|>" for i in semantic_ids.squeeze().cpu().numpy())

    return {"text": "".join([
        "<|task_tts|>", "<|start_content|>", text, "<|end_content|>",
        "<|start_global_token|>", global_tokens, "<|end_global_token|>",
        "<|start_semantic_token|>", semantic_tokens, "<|end_semantic_token|>", "<|im_end|>",
    ])}


def tokenize_dataset(dataset_id, push_to=None):
    import torch
    from datasets import load_dataset

    dataset = load_dataset(dataset_id, split="train")
    init_audio_tokenizer()
    dataset = dataset.map(formatting_audio_func, remove_columns=["audio"])
    audio_tokenizer.model.cpu()  # free VRAM for training
    audio_tokenizer.feature_extractor.cpu()
    torch.cuda.empty_cache()
    if push_to:  # keep the tokenized data so a failed run does not repeat this slow step
        dataset.push_to_hub(push_to, private=True)
    return dataset


def load_model(mode):
    import torch
    from huggingface_hub import snapshot_download
    from unsloth import FastModel

    snapshot_download("SparkAudio/Spark-TTS-0.5B", local_dir=SPARK_MODEL_DIR)
    model, tokenizer = FastModel.from_pretrained(
        model_name=f"{SPARK_MODEL_DIR}/LLM", max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.float32,  # Spark-TTS is only stable in float32 here
        full_finetuning=(mode == "full"), load_in_4bit=False)
    if mode == "lora":
        model = FastModel.get_peft_model(
            model, r=128, lora_alpha=128, lora_dropout=0, bias="none", random_state=3407,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth")
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="normalized text+audio dataset on the Hub")
    parser.add_argument("--tokenized-repo", help="Hub repo to cache the tokenized dataset in (optional)")
    parser.add_argument("--push-to", help="Hub repo for the fine-tuned model (optional)")
    parser.add_argument("--mode", choices=["full", "lora"], default="full")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, help="default: 2e-5 for full fine-tuning, 2e-4 for LoRA")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--bf16", action="store_true", help="bf16 mixed precision (default: pure float32)")
    parser.add_argument("--output-dir", default="spark-tts-elara-egy")
    args = parser.parse_args()

    from trl import SFTConfig, SFTTrainer

    if not os.path.isdir(SPARK_REPO_DIR):
        sys.exit(f"Clone the Spark-TTS code first: git clone https://github.com/SparkAudio/Spark-TTS {SPARK_REPO_DIR}")

    dataset = tokenize_dataset(args.dataset, args.tokenized_repo)
    model, tokenizer = load_model(args.mode)
    lr = args.lr or (2e-5 if args.mode == "full" else 2e-4)

    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=dataset, dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH, packing=False,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
            warmup_steps=5, num_train_epochs=args.epochs, learning_rate=lr,
            fp16=False, bf16=args.bf16, logging_steps=100, optim="adamw_8bit", weight_decay=0.001,
            lr_scheduler_type="linear", seed=3407, output_dir=args.output_dir,
            push_to_hub=bool(args.push_to), hub_model_id=args.push_to, hub_strategy="end",
            report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none"),
    )
    stats = trainer.train()
    print(f"Training took {stats.metrics['train_runtime'] / 60:.1f} minutes")
    if args.push_to:
        trainer.push_to_hub(args.push_to)


if __name__ == "__main__":
    main()
