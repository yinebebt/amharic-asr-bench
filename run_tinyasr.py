"""Transcribe the clips with TelegramMessenger/TinyASR.
Its program is made for browsers (WebAssembly); wasmtime runs it from Python."""
import gzip, json, os, time

import soundfile as sf, wasmtime

DIR, BEAM = "models/TelegramMessenger/TinyASR/", 4
store = wasmtime.Store()
module = wasmtime.Module.from_file(store.engine, DIR + "tinyasr-relaxed.wasm")
now = wasmtime.Func(store, wasmtime.FuncType([], [wasmtime.ValType.f64()]), time.perf_counter)
exports = wasmtime.Instance(store, module, [now]).exports(store)
memory = exports["memory"]


def call(name, *args):
    return exports["tinyasr_" + name](store, *args)


def put(data):
    """Copy bytes into the program's memory; return their address and length."""
    p = call("alloc", len(data))
    memory.write(store, data, p)
    return p, len(data)


def text(p):
    """Read text from the program's memory."""
    out = b""
    while b"\0" not in out:
        out += memory.read(store, p + len(out), p + len(out) + 4096)
    return out.split(b"\0")[0].decode()


err = put(bytes(512))[0]
lang = put(b"am\0")[0]
model = call("load", *put(gzip.open(DIR + "am.tzf.gz").read()), *put(gzip.open(DIR + "silero_vad.onnx.gz").read()), err, 512)
if not model:
    raise SystemExit(text(err))


def transcribe(audio):
    job, words = call("file_new", model, lang, BEAM, err, 512), []
    if not job:
        raise SystemExit(text(err))

    def drain():
        while p := call("file_next", job):
            words.extend(w["text"] for w in json.loads(text(p)))

    for i in range(0, len(audio), 80000):
        part = audio[i:i + 80000]
        p, size = put(part.tobytes())
        call("file_push", job, p, len(part))
        call("dealloc", p, size)
        drain()
    call("file_finish", job)
    drain()
    call("file_free", job)
    return " ".join(words)


out, seconds, start = {}, 0, time.time()
for clip in json.load(open("audio/clips.json")):
    audio, rate = sf.read(clip["wav"], dtype="float32")
    seconds += len(audio) / rate
    out[clip["id"]] = transcribe(audio)
file = "outputs/TelegramMessenger/TinyASR.json"
os.makedirs(os.path.dirname(file), exist_ok=True)
json.dump(out, open(file, "w"), ensure_ascii=False, indent=1)
print(f"{file}: {len(out)} clips, {seconds / (time.time() - start):.0f}x real time on one thread")
