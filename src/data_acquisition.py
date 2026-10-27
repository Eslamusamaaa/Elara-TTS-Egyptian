"""Stage 1: collect and segment Egyptian speech.

    python -m src.data_acquisition download  --playlists URL [URL ...] --out raw_audio
    python -m src.data_acquisition estimate  --playlists URL [URL ...]
    python -m src.data_acquisition segment   --raw raw_audio --out dataset

`download` extracts 16 kHz mono WAV from YouTube playlists, `segment` transcribes with faster-whisper (large-v3, VAD)
and writes 1.5-15 s chunks plus a pipe-separated metadata.csv (`|` avoids clashes with Arabic punctuation).
`segment` is resumable: it keeps resume_state.json and processed_files.txt next to the dataset.
"""
import argparse
import json
import os

MIN_SECONDS, MAX_SECONDS = 1.5, 15.0


def download(playlists, out_dir):
    import yt_dlp

    os.makedirs(out_dir, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav", "preferredquality": "192"}],
        "postprocessor_args": ["-ar", "16000", "-ac", "1"],
        "outtmpl": f"{out_dir}/%(id)s.%(ext)s",
        "ignoreerrors": True,
        "quiet": False,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        for url in playlists:
            ydl.download([url])


def estimate(playlists):
    """Total video count and duration of the playlists, without downloading."""
    import yt_dlp

    total, count = 0, 0
    with yt_dlp.YoutubeDL({"extract_flat": True, "quiet": True}) as ydl:
        for url in playlists:
            info = ydl.extract_info(url, download=False)
            for entry in info.get("entries") or []:
                if entry and entry.get("duration"):
                    total += entry["duration"]
                    count += 1
    print(f"{count} videos, about {int(total // 3600)} h {int(total % 3600 // 60)} min")


def segment(raw_dir, dataset_dir, device="cpu", compute_type="int8"):
    import pandas as pd
    from faster_whisper import WhisperModel
    from pydub import AudioSegment
    from tqdm import tqdm

    wavs_dir = os.path.join(dataset_dir, "wavs")
    os.makedirs(wavs_dir, exist_ok=True)
    csv_path = os.path.join(dataset_dir, "metadata.csv")
    state_path = os.path.join(dataset_dir, "resume_state.json")
    log_path = os.path.join(dataset_dir, "processed_files.txt")
    temp_path = os.path.join(dataset_dir, "temp_resume.wav")

    model = WhisperModel("large-v3", device=device, compute_type=compute_type)

    existing, last_text = set(), ""
    if not os.path.exists(csv_path):
        pd.DataFrame(columns=["audio_file", "text"]).to_csv(csv_path, index=False, sep="|", encoding="utf-8-sig")
    else:
        try:
            old = pd.read_csv(csv_path, sep="|")
            existing = set(old["audio_file"])
            if not old.empty:
                last_text = str(old.iloc[-1]["text"])
        except pd.errors.EmptyDataError:
            pass

    resume = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else {}
    done = set(open(log_path, encoding="utf-8").read().splitlines()) if os.path.exists(log_path) else set()
    todo = [f for f in sorted(os.listdir(raw_dir)) if f.endswith(".wav") and f not in done]

    for raw_file in tqdm(todo, desc="Segmenting"):
        state = resume.get(raw_file, {})
        offset = state.get("last_end_time", 0.0)
        last_index = state.get("last_index", -1)
        try:
            audio = AudioSegment.from_wav(os.path.join(raw_dir, raw_file))
            if offset > 0:  # continue an interrupted file from where it stopped
                audio = audio[int(offset * 1000):]
                audio.export(temp_path, format="wav")
                source, prompt = temp_path, last_text or None
            else:
                source, prompt = os.path.join(raw_dir, raw_file), None

            segments, _ = model.transcribe(source, beam_size=5, language="ar", vad_filter=True,
                                           vad_parameters=dict(min_silence_duration_ms=500), initial_prompt=prompt)
            for i, seg in enumerate(segments):
                index = last_index + 1 + i
                name = f"{raw_file[:-4]}_{index:04d}.wav"
                key = f"wavs/{name}"
                text, duration = seg.text.strip(), seg.end - seg.start
                if key in existing or not text or not MIN_SECONDS <= duration <= MAX_SECONDS:
                    continue
                audio[int(seg.start * 1000):int(seg.end * 1000)].export(os.path.join(wavs_dir, name), format="wav")
                pd.DataFrame([{"audio_file": key, "text": text}]).to_csv(
                    csv_path, mode="a", header=False, index=False, sep="|", encoding="utf-8-sig")
                existing.add(key)
                last_text = text
                resume[raw_file] = {"last_end_time": offset + seg.end, "last_index": index}
                json.dump(resume, open(state_path, "w", encoding="utf-8"))

            with open(log_path, "a", encoding="utf-8") as f:
                f.write(raw_file + "\n")
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception as exc:  # keep going; the file stays unprocessed and is retried on the next run
            print(f"Failed on {raw_file}: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "estimate"):
        p = sub.add_parser(name)
        p.add_argument("--playlists", nargs="+", required=True)
        if name == "download":
            p.add_argument("--out", default="raw_audio")
    p = sub.add_parser("segment")
    p.add_argument("--raw", default="raw_audio")
    p.add_argument("--out", default="dataset")
    p.add_argument("--device", default="cpu")
    p.add_argument("--compute-type", default="int8")
    args = parser.parse_args()

    if args.command == "download":
        download(args.playlists, args.out)
    elif args.command == "estimate":
        estimate(args.playlists)
    else:
        segment(args.raw, args.out, args.device, args.compute_type)


if __name__ == "__main__":
    main()
