# Elara-TTS: Egyptian Arabic Speech Synthesis Engine

LinkedIn post: https://www.linkedin.com/posts/eslam-osama-b30a4631b_machinelearning-nlp-texttospeech-ugcPost-7439014881602871296-RpCg

Elara-TTS is the text-to-speech engine of the Elara educational platform. It adapts **Spark-TTS (0.5B)** to the
**Egyptian Arabic dialect**: a 14-hour speech corpus, a rule-based Egyptian text normalizer, BiCodec audio tokenization
and fine-tuning of the language model.

```
YouTube playlists ─► download (16 kHz mono) ─► faster-whisper + VAD segmentation ─► metadata.csv
      ─► Egyptian text normalizer ─► HF dataset (24 kHz) ─► Wav2Vec2 + BiCodec tokens ─► fine-tuning ─► inference
```

## Project structure

```
├── src/
│   ├── data_acquisition.py          # download, estimate, segment (resumable)
│   ├── egyptian_text_normalizer.py  # numbers, currency, dates, times -> Egyptian spoken words (no GPU needed)
│   ├── prepare_dataset.py           # normalize transcripts and push the dataset to the Hub
│   ├── fine_tune.py                 # BiCodec tokenization + full fine-tuning (or LoRA) of Spark-TTS
│   └── inference.py                 # text -> normalized text -> speech
├── tests/test_normalizer.py         # 15 unit tests for the normalizer
└── requirements.txt
```

## Pipeline

### Stage 1: data acquisition and pre-processing
A curated 14-hour dataset of natural Egyptian speech (about 18,900 samples after filtering).

1. **Extraction:** audio is extracted and standardized to 16 kHz mono WAV (`data_acquisition.py download`).
2. **Segmentation:** `faster-whisper` (large-v3) transcribes and slices the audio; a VAD filter
   (`min_silence_duration_ms=500`) trims long silences so the model does not learn dead air.
3. **Duration constraint:** chunks are kept only between 1.5 and 15.0 seconds for stable attention during training.
4. **Metadata:** a pipe-separated (`|`) CSV avoids clashes with Arabic punctuation. Segmentation is resumable.

<img width="649" height="675" alt="Screenshot 2026-03-09 085448" src="https://github.com/user-attachments/assets/4bc47aa2-69b5-4578-b78e-f4314c5df76e" />
<img width="700" height="692" alt="Screenshot 2026-03-09 085352" src="https://github.com/user-attachments/assets/2251ed69-223e-4a7e-9d0c-d77446b2974a" />

### Stage 2: Egyptian linguistic normalization
A TTS model says exactly what it reads, so `src/egyptian_text_normalizer.py` expands written forms into spoken Egyptian:

| Input | Output |
|---|---|
| `15` | خمستاشر |
| `200` | ميتين |
| `2 جنيه` / `5 جنيه` / `25 جنيه` | اتنين جنيهين / خمسة جنيهات / خمسة وعشرين جنيه |
| `$12.50` | اتناشر دولار وخمسين سنت |
| `10:45` | حداشر إلا ربع |
| `50%` | خمسين في المية |
| `1,500,000` | مليون وخمسمية ألف |
| `01012345678` | read digit by digit |

Counted nouns follow the Egyptian rule (1 singular, 2 dual, 3-10 plural, 11+ singular).

### Stage 3: neural tokenization
Spark-TTS uses discrete audio tokens. Features are the average of Wav2Vec2 hidden states 11, 14 and 16, and the audio
is compressed by **BiCodec** into semantic tokens (content and pronunciation) and global tokens (timbre and prosody).
Audio is resampled to 24 kHz to match the tokenizer.

### Stage 4: fine-tuning
- `--mode full` (default) updates all weights so the model learns the dialect rather than overlaying an accent;
  `--mode lora` (rank 128) is available when memory is limited. Defaults: learning rate 2e-5 (full) or 2e-4 (LoRA),
  6 epochs, batch 2 x 4 accumulation.
- Unsloth `FastModel` reduces VRAM use. Training runs in float32 because Spark-TTS was unstable in lower precision in
  this setup; `--bf16` enables bf16 where the hardware allows it.
- Each example is `<|task_tts|><|start_content|>text<|end_content|><|start_global_token|>...<|start_semantic_token|>...`.

## Usage

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v                       # normalizer tests (no GPU)

python -m src.data_acquisition download --playlists URL --out raw_audio
python -m src.data_acquisition segment  --raw raw_audio --out dataset
python -m src.prepare_dataset --data-dir dataset --repo-id YOUR_USER/Elara-TTS-Data

git clone https://github.com/SparkAudio/Spark-TTS
python -m src.fine_tune --dataset YOUR_USER/Elara-TTS-Data --push-to YOUR_USER/Elara-TTS-Egyptian
python -m src.inference --model YOUR_USER/Elara-TTS-Egyptian --text "الساعة 10:45 والسعر 25 جنيه"
```

Tokens are read from the `HF_TOKEN` and `WANDB_API_KEY` environment variables; nothing is stored in the code.

## Normalizer tests

`tests/test_normalizer.py` covers numbers, the counted-noun rule, currencies (with word boundaries), thousands separators,
decimals, percentages, dates, times, ranges and scores, phone numbers, Arabic-Indic digits and empty input
(`python -m unittest discover -s tests -v`).

## Notes

- **Normalize once:** transcripts are normalized at upload (`prepare_dataset.py`) and the text is used as-is for
  tokenization and training; `inference.py` normalizes the input text so digits and currencies are spoken correctly.
- **Credentials and repositories** come from environment variables and command-line arguments
  (`HF_TOKEN`, `WANDB_API_KEY`, `--repo-id`, `--push-to`).
- **Training mode:** `--mode full` updates all weights; `--mode lora` is available for limited memory.
- **Data refresh:** regenerate the dataset with the current normalizer (`python -m src.prepare_dataset`) and re-tokenize it
  before the next training run, so the training text matches the tested normalizer.

## Project outcome
The resulting dataset (about 18,900 samples) and the fine-tuning process shift the Spark-TTS latent space toward natural,
educational-grade Egyptian Arabic speech for the Elara platform.
