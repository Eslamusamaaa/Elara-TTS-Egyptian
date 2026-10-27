"""Generate Egyptian Arabic speech with the fine-tuned model.

    python -m src.inference --model YOUR_USER/Elara-TTS-Egyptian --text "الساعة 10:45 والسعر 25 جنيه" --out speech.wav

The input text is normalized first (digits, currencies and times become spoken words), because the model was trained
on normalized text. Needs a GPU, the Spark-TTS code in ./Spark-TTS and the BiCodec weights in ./Spark-TTS-0.5B.
"""
import argparse
import re
import sys

from src.egyptian_text_normalizer import normalize_text_for_tts_egyptian

SPARK_REPO_DIR = "Spark-TTS"
SPARK_MODEL_DIR = "Spark-TTS-0.5B"


def generate_speech(model, tokenizer, audio_tokenizer, text, temperature=0.4, top_k=50, top_p=1.0,
                    max_new_tokens=1024, device="cuda"):
    """Return the waveform (numpy array) for `text`, or an empty array when no audio tokens were produced."""
    import numpy as np
    import torch

    text = normalize_text_for_tts_egyptian(text)
    prompt = "".join(["<|task_tts|>", "<|start_content|>", text, "<|end_content|>", "<|start_global_token|>"])
    inputs = tokenizer([prompt], return_tensors="pt").to(device)

    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                                   top_k=top_k, top_p=top_p, eos_token_id=tokenizer.eos_token_id,
                                   pad_token_id=tokenizer.pad_token_id)
    decoded = tokenizer.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=False)[0]

    semantic = re.findall(r"<\|bicodec_semantic_(\d+)\|>", decoded)
    if not semantic:
        print("Warning: no semantic tokens in the output.")
        return np.array([], dtype=np.float32)
    glob = re.findall(r"<\|bicodec_global_(\d+)\|>", decoded)
    if not glob:
        print("Warning: no global tokens in the output; falling back to zeros.")
    semantic_ids = torch.tensor([int(t) for t in semantic]).long().unsqueeze(0)
    global_ids = (torch.tensor([int(t) for t in glob]).long() if glob else torch.zeros(1, dtype=torch.long)).reshape(1, 1, -1)

    audio_tokenizer.device = device
    audio_tokenizer.model.to(device)
    return audio_tokenizer.detokenize(global_ids.to(device).squeeze(0), semantic_ids.to(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="fine-tuned model (Hub id or local path)")
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", default="speech.wav")
    args = parser.parse_args()

    import soundfile as sf
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.append(SPARK_REPO_DIR)
    from sparktts.models.audio_tokenizer import BiCodecTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(device).eval()
    audio_tokenizer = BiCodecTokenizer(SPARK_MODEL_DIR, device)

    wav = generate_speech(model, tokenizer, audio_tokenizer, args.text, device=device)
    if wav.size == 0:
        sys.exit("Audio generation failed (no tokens found).")
    sf.write(args.out, wav, audio_tokenizer.config.get("sample_rate", 16000))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
