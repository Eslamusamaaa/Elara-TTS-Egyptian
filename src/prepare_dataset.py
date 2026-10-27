"""Stage 2: normalize the transcripts and publish the audio + text dataset to the Hugging Face Hub.

    python -m src.prepare_dataset --data-dir dataset --repo-id YOUR_USER/Elara-TTS-Data

Reads `<data-dir>/metadata.csv` (pipe-separated: audio_file|text), expands numbers, currencies, dates and times into
Egyptian spoken words, drops empty rows and missing audio, and uploads a private dataset with 24 kHz audio (the
BiCodec tokenizer's native rate). The token is read from the HF_TOKEN environment variable.
"""
import argparse
import os

import pandas as pd

from src.egyptian_text_normalizer import normalize_text_for_tts_egyptian

SAMPLE_RATE = 24_000


def build_frame(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "metadata.csv"), sep="|")
    df.columns = ["audio_file", "transcript"]  # also handles files saved without a header
    print(f"Samples before cleaning: {len(df)}")
    df["text"] = df["transcript"].fillna("").astype(str).apply(normalize_text_for_tts_egyptian)
    df = df[df["text"] != ""]

    rows = []
    for _, row in df.iterrows():
        path = os.path.join(data_dir, row["audio_file"])
        if os.path.exists(path) and os.path.getsize(path) > 0:
            rows.append({"audio": path, "text": row["text"]})
    print(f"Samples with valid audio: {len(rows)}")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--repo-id", required=True, help="Hub dataset id, e.g. username/Elara-TTS-Data")
    parser.add_argument("--public", action="store_true", help="make the dataset public (default: private)")
    args = parser.parse_args()

    from datasets import Audio, Dataset

    frame = build_frame(args.data_dir)
    dataset = Dataset.from_pandas(frame).cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))
    dataset.push_to_hub(args.repo_id, private=not args.public, token=os.environ.get("HF_TOKEN"))
    print(f"Pushed to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
