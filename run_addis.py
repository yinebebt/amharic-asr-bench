"""Transcribe the clips with addisai/addis-scribe-streaming, 1.12 seconds of audio at a time."""
import json, os, sys, time

import soundfile as sf, torch

sys.path.insert(0, "models/addisai/addis-scribe-streaming")
from stream_infer import AmharicStreamer

torch.set_num_threads(3)
scribe = AmharicStreamer("models/addisai/addis-scribe-streaming/addis-scribe-streaming.nemo", chunk="1120ms",
                         device="cuda" if torch.cuda.is_available() else "cpu")
file = "outputs/addisai/addis-scribe-streaming.json"
os.makedirs(os.path.dirname(file), exist_ok=True)
clips = json.load(open("audio/clips.json"))
out = json.load(open(file)) if os.path.exists(file) else {}  # continue an unfinished run
if all(c["id"] in out for c in clips):
    out = {}  # already complete: start again
seconds, start = 0, time.time()
for clip in clips:
    if clip["id"] in out:
        continue
    scribe.reset()
    scribe.audio, _ = sf.read(clip["wav"], dtype="float32")
    out[clip["id"]] = scribe.finish()
    seconds += len(scribe.audio) / 16000
    with open(file + ".part", "w") as f:  # so stopping halfway never damages the saved file
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(file + ".part", file)
print(f"{file}: {len(out)} clips, {seconds / (time.time() - start):.1f}x real time")
