# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==27.0.0", "fsspec==2026.9.0", "aiohttp==3.14.5"]
# ///
"""Download the 180 test clips, 60 per dataset, and check them against clips.json.
Saves the audio in audio/ and the transcripts in audio/clips.json.
Usage: uv run get_clips.py (needs ffmpeg)"""
import collections, csv, hashlib, io, json, os, random, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor

import fsspec
import pyarrow.parquet as pq

N, SEED = 60, 2026
HORN = "https://huggingface.co/datasets/LesanAI/Horn-ASR/resolve/a2a8ab2f09e715256a1b43db572d6abedd1a8129/am/test/"
HF = "https://huggingface.co/datasets/"
SOURCES = {  # dataset: (transcript column, files at a fixed version)
    "google/WaxalNLP": ("transcription", [HF + "google/WaxalNLP/resolve/bc7b22e6177b86aeb9a30f70ebc40b05fcdaf3cf/data/ASR/amh/amh-test-%05d.parquet" % i for i in range(2)]),
    "snapwre/amharic-speech": ("sentence", [HF + "snapwre/amharic-speech/resolve/4861d6445842ad365e8a3cd29025bb401b7b37e7/data/test-%05d-of-00004.parquet" % i for i in range(4)]),
}


def read_text(url, text):
    """Read the speaker and transcript of every clip, without the audio."""
    f = pq.ParquetFile(fsspec.open(url).open())
    out = []
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=["speaker_id", text]).to_pylist()
        out += [dict(ref=r[text], speaker=r["speaker_id"], url=url, group=g, row=i) for i, r in enumerate(t)]
    return out


def read_audio(url, picked):
    """Read the audio of the picked clips in one file."""
    f = pq.ParquetFile(fsspec.open(url).open())
    for g in sorted({c["group"] for c in picked}):
        col = f.read_row_group(g, columns=["audio"]).column("audio")
        for c in picked:
            if c["group"] == g:
                c["data"] = col[c["row"]].as_py()["bytes"]


def pick(all_rows, speaker):
    """Pick N clips at random, spread evenly over the speakers."""
    rng, by = random.Random(SEED), collections.defaultdict(list)
    for r in all_rows:
        by[r[speaker]].append(r)
    names = sorted(by)
    rng.shuffle(names)
    for n in names:
        rng.shuffle(by[n])
    out = []
    while len(out) < N:
        for n in names:
            if by[n] and len(out) < N:
                out.append(by[n].pop())
    return out


def save(c):
    if "data" not in c:
        c["data"] = subprocess.run(["curl", "-sfL", "--retry", "3", "-m", "60", c["url"]], check=True, capture_output=True).stdout
    c["wav"] = f"audio/{c['id']}.wav"
    with open(c["wav"] + ".src", "wb") as f:
        f.write(c.pop("data"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", c["wav"] + ".src", "-ar", "16000", "-ac", "1", "-bitexact", c["wav"]], check=True)
    os.remove(c["wav"] + ".src")
    c["sha256"] = hashlib.sha256(open(c["wav"], "rb").read()).hexdigest()
    return {k: c[k] for k in ("set", "id", "speaker", "ref", "wav", "sha256")}


os.makedirs("audio", exist_ok=True)
clips = []
# Horn-ASR: every 16th clip
table = list(csv.DictReader(io.StringIO(urllib.request.urlopen(HORN + "metadata.csv").read().decode())))
for r in table[8::len(table) // N][:N]:
    clips.append(dict(set="LesanAI/Horn-ASR", id=r["utterance_id"], ref=r["transcript"], speaker=r["speaker_id"], url=HORN + r["file_name"]))
for name, (text, urls) in SOURCES.items():
    with ThreadPoolExecutor(4) as pool:
        every = [r for part in pool.map(lambda u: read_text(u, text), urls) for r in part]
    for i, r in enumerate(every):
        r.update(set=name, id=f"{name.split('/')[1]}_{i}")
    print(name, len(every), "test clips,", len({e["speaker"] for e in every}), "speakers", flush=True)
    picked = pick(every, "speaker")
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda u: read_audio(u, [c for c in picked if c["url"] == u]), urls))
    clips += picked
with ThreadPoolExecutor(5) as pool:
    clips = list(pool.map(save, clips))
if os.path.exists("clips.json"):
    want = {c["id"]: c["sha256"] for c in json.load(open("clips.json"))}
    got = {c["id"]: c["sha256"] for c in clips}
    bad = sorted(i for i in want.keys() | got.keys() if want.get(i) != got.get(i))
    if bad:
        raise SystemExit(f"{len(bad)} clips differ from clips.json: {bad[:5]}")
    print("all clips match clips.json")
else:
    json.dump([{k: c[k] for k in ("set", "id", "sha256")} for c in clips], open("clips.json", "w"), indent=1)
json.dump(clips, open("audio/clips.json", "w"), ensure_ascii=False, indent=1)
for name in ("LesanAI/Horn-ASR", *SOURCES):
    s = [c for c in clips if c["set"] == name]
    print(name, len(s), "clips,", len({c["speaker"] for c in s}), "speakers")
