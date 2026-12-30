# Amharic speech recognition benchmark

Four open Amharic speech-to-text models, tested on the same 180 clips with the same scoring.
December 2026.

## Results

Word error rate (WER): the share of words the model got wrong, so lower is better. Brackets show
the 95% range. The lowest score in each column is <ins>underlined</ins>.

| Model | Size | LesanAI/Horn-ASR | google/WaxalNLP | snapwre/amharic-speech | Average |
|---|---|---|---|---|---|
| [snapwre/hohe-asr-amharic](https://huggingface.co/snapwre/hohe-asr-amharic) + LM | 3 GB | 28.9% (23-34) | 25.7% (19-32) | 16.3% (14-19) | <ins>23.6%</ins> |
| [SaarAI/Amharic-ASR-v3](https://huggingface.co/SaarAI/Amharic-ASR-v3) + LM | 3 GB | 32.6% (26-39) | <ins>24.5%</ins> (18-31) | <ins>14.1%</ins> (12-17) | 23.7% |
| [addisai/addis-scribe-streaming](https://huggingface.co/addisai/addis-scribe-streaming) | 2.5 GB | <ins>27.6%</ins> (23-32) | 28.1% (22-35) | 15.9% (13-19) | 23.8% |
| [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (`am`) | 37 MB | 29.9% (25-35) | 25.8% (20-31) | 20.0% (17-23) | 25.2% |
| [snapwre/hohe-asr-amharic](https://huggingface.co/snapwre/hohe-asr-amharic) | 2.4 GB | 29.4% (24-34) | 27.2% (20-34) | 19.3% (17-22) | 25.3% |
| [SaarAI/Amharic-ASR-v3](https://huggingface.co/SaarAI/Amharic-ASR-v3) | 2.4 GB | 33.4% (27-39) | 24.9% (18-32) | 17.5% (15-20) | 25.3% |

**+ LM** is the same model with a language model added: a separate file, shipped by the same team,
that knows which Amharic words usually follow each other and helps choose between words that sound
alike. Two of the four models ship one, so they were run both ways to show what it adds.

- No model wins everywhere. The top three averages are within 0.3 points, and the order changes
  with the dataset.
- LesanAI/Horn-ASR (spontaneous interviews) is the hardest: even the lowest score gets more than
  one word in four wrong.
- The language model helps by about 3 points on snapwre/amharic-speech, with no clear effect on
  LesanAI/Horn-ASR.
- TelegramMessenger/TinyASR is far smaller, yet ties with snapwre/hohe-asr-amharic + LM on
  LesanAI/Horn-ASR and google/WaxalNLP. It is behind on snapwre/amharic-speech.

Letter error rates and every model-against-model comparison are in [results.txt](results.txt).

## Test audio

60 clips from the **test** split of each dataset. No audio or transcripts are stored here:
`get_clips.py` downloads them from the original datasets, and `clips.json` lists which clips, with
checksums.

| Dataset | Kind of speech | Speakers | Minutes |
|---|---|---|---|
| [LesanAI/Horn-ASR](https://huggingface.co/datasets/LesanAI/Horn-ASR) | Spontaneous talk from public interviews | 58 | 16.4 |
| [google/WaxalNLP](https://huggingface.co/datasets/google/WaxalNLP) (`amh_asr`) | People describing a picture | 24 | 17.4 |
| [snapwre/amharic-speech](https://huggingface.co/datasets/snapwre/amharic-speech) | Volunteers reading a sentence | 60 | 11.1 |

Clips from google/WaxalNLP and snapwre/amharic-speech are a random draw with a fixed seed, spread
evenly over speakers. From LesanAI/Horn-ASR it is every 16th clip.

## Scoring

The target is the human transcript that comes with each clip in its dataset. `get_clips.py` saves
it as `ref` in `audio/clips.json`. `wer.py` compares it with what the model wrote, in `outputs/`.
The models are used as published; nothing was trained or changed.

- WER = (wrong + missing + extra words) / words in the human transcript.
- Both texts are cleaned the same way first: punctuation is removed, and letters that sound the
  same count as equal (ሐ ኀ ኸ → ሀ, ሠ → ሰ, ዐ → አ, ፀ → ጸ).
- Without merging those letters, every score is 2 to 5 points higher, but the order of the averages
  is the same. Punctuation matters more: if it counted, TelegramMessenger/TinyASR would have the
  lowest average, because some models write little or none.
- The 95% range comes from redrawing the speakers 1,000 times. Two models tie when the range of
  their difference includes zero.

## Run it

Everything ran on one MacBook Air: Apple M4, 24 GB memory, macOS 27.0.1. You need
[uv](https://docs.astral.sh/uv/), Python 3.12, ffmpeg and about 10 GB of disk.

```bash
# 1. Create and activate the Python environment
uv venv --python 3.12 venv && source venv/bin/activate
uv pip install -r requirements.txt

# 2. Download the clips (up to 1.5 GB) and the models (8 GB)
uv run get_clips.py
./get_models.sh

# 3. Run the models (add --lm to use the language model)
python run_tinyasr.py
python run_ctc.py snapwre/hohe-asr-amharic
python run_ctc.py snapwre/hohe-asr-amharic --lm
python run_ctc.py SaarAI/Amharic-ASR-v3
python run_ctc.py SaarAI/Amharic-ASR-v3 --lm
python run_addis.py   # slow without an NVIDIA GPU

# 4. Score
python wer.py
```

What each model wrote is already in `outputs/`, so to only check the scores, run `get_clips.py`
and `wer.py`.

## Limits

- 60 clips per dataset shows big differences, not one-point ones.
- Two models have links to the test data. snapwre made both hohe-asr-amharic and
  amharic-speech. SaarAI/Amharic-ASR-v3 trained on snapwre/amharic-speech, and on other recordings
  of speakers in the google/WaxalNLP test set.
- addisai/addis-scribe-streaming ran in live mode, in 1.12-second chunks. The others hear the whole
  clip.
- Numbers must match as written: 12 and አስራ ሁለት count as different. 22 transcripts contain digits,
  and only TelegramMessenger/TinyASR ever writes them.
- TelegramMessenger/TinyASR returned nothing for one LesanAI/Horn-ASR clip (`am_0329`), counted as
  all words missing.

## Licence

[MIT](LICENSE). The models and datasets keep their own licences.
