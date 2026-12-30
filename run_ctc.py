"""Transcribe the clips with snapwre/hohe-asr-amharic or SaarAI/Amharic-ASR-v3.
Usage: python run_ctc.py <model> [--lm]   (--lm adds the model's own language model)"""
import json, os, sys, time

import numpy as np, soundfile as sf, torch
from transformers import AutoFeatureExtractor, AutoModelForCTC

name, use_lm = sys.argv[1], "--lm" in sys.argv
folder = f"models/{name}"
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
features = AutoFeatureExtractor.from_pretrained(folder)
model = AutoModelForCTC.from_pretrained(folder, dtype=torch.float32).eval().to(device)
vocab = {**json.load(open(f"{folder}/vocab.json")), **json.load(open(f"{folder}/added_tokens.json"))}
token = {i: t for t, i in vocab.items()}
blank = model.config.pad_token_id


def greedy(logits):
    """Take the most likely letter at each moment, then drop repeats and blanks."""
    out, prev = [], None
    for i in logits.argmax(-1).tolist():
        if i != prev and i != blank:
            out.append(token[i])
        prev = i
    return "".join(" " if t == "|" else "" if t[0] in "[<" else t for t in out)


def lm_decoder():
    """Use the language model to choose between likely texts, with each team's own settings."""
    from pyctcdecode import build_ctcdecoder
    labels = [""] * model.config.vocab_size
    for i, t in token.items():
        if i < len(labels):
            labels[i] = " " if t == "|" else "" if i == blank else t
    if name == "snapwre/hohe-asr-amharic":
        cfg = json.load(open(f"{folder}/lm/decoder.json"))
        dec = build_ctcdecoder(labels, f"{folder}/lm/am-5gram.bin", alpha=cfg["alpha"], beta=cfg["beta"])
    else:
        words = open(f"{folder}/language_model/unigrams.txt").read().split("\n")
        dec = build_ctcdecoder(labels, f"{folder}/language_model/amh_4gram.bin", unigrams=words, alpha=0.5, beta=1.5)
    return lambda logits: dec.decode(logits.numpy().astype(np.float32), beam_width=100)


decode = lm_decoder() if use_lm else greedy
out, seconds, start = {}, 0, time.time()
for clip in json.load(open("audio/clips.json")):
    audio, rate = sf.read(clip["wav"], dtype="float32")
    seconds += len(audio) / rate
    x = features(audio, sampling_rate=16000, return_tensors="pt").to(device)
    with torch.inference_mode():
        logits = torch.log_softmax(model(**x).logits[0].float().cpu(), -1)
    text = decode(logits)
    for tag in ("[AMH]", "[PAD]", "[UNK]", "<s>", "</s>"):
        text = text.replace(tag, "")
    out[clip["id"]] = " ".join(text.split())
file = f"outputs/{name}{'+lm' if use_lm else ''}.json"
os.makedirs(os.path.dirname(file), exist_ok=True)
json.dump(out, open(file, "w"), ensure_ascii=False, indent=1)
print(f"{file}: {len(out)} clips, {seconds / (time.time() - start):.0f}x real time on {device}")
