"""Compare what each model wrote (outputs/) with the human transcripts (audio/clips.json).
In file names, +lm means the model ran with its language model."""
import glob, itertools, json, random, unicodedata

# Letters that sound the same count as equal: ሐ ኀ ኸ -> ሀ, ሠ -> ሰ, ዐ -> አ, ፀ -> ጸ
SAME = {}
for a, b in (("ሐ", "ሀ"), ("ኀ", "ሀ"), ("ኸ", "ሀ"), ("ሠ", "ሰ"), ("ዐ", "አ"), ("ፀ", "ጸ")):
    for i in range(7):
        SAME[ord(a) + i] = ord(b) + i
SAME |= {ord(c): ord("ሀ") for c in "ሃሓኃ"} | {ord(c): ord("አ") for c in "ኣዓ"} | {ord("ዉ"): ord("ው")}


def words(text):
    text = unicodedata.normalize("NFC", text).lower().translate(SAME)
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split()


def edits(ref, hyp):
    """Count the wrong, missing and extra words (or letters)."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref):
        diag, row[0] = row[0], i + 1
        for j, h in enumerate(hyp):
            up = row[j + 1]
            row[j + 1] = min(up + 1, row[j] + 1, diag + (r != h))
            diag = up
    return row[-1]


def rate(rows, k=0):
    return 100 * sum(r[k] for r in rows) / sum(r[k + 1] for r in rows)


def spread(by_speaker, score):
    """95% range, from drawing the speakers again at random 1000 times."""
    rng, names = random.Random(1), sorted(by_speaker)
    s = sorted(score([r for n in rng.choices(names, k=len(names)) for r in by_speaker[n]]) for _ in range(1000))
    return s[25], s[974]


if __name__ == "__main__":
    clips = json.load(open("audio/clips.json"))
    hyps = {p[8:-5]: json.load(open(p)) for p in sorted(glob.glob("outputs/*/*.json"))}
    for name in dict.fromkeys(c["set"] for c in clips):
        mine = [c for c in clips if c["set"] == name]
        print(f"\n{name}: {len(mine)} clips, {len({c['speaker'] for c in mine})} speakers, "
              f"{sum(len(words(c['ref'])) for c in mine)} words")
        done = {}
        for model, hyp in hyps.items():
            missing = [c["id"] for c in mine if c["id"] not in hyp]
            if missing:
                print(f"  {model:32} {len(missing)} clips not run yet")
                continue
            done[model] = by = {}
            for c in mine:
                r, h = words(c["ref"]), words(hyp[c["id"]])
                by.setdefault(c["speaker"], []).append((edits(r, h), len(r), edits("".join(r), "".join(h)), len("".join(r))))
            rows = [x for v in by.values() for x in v]
            lo, hi = spread(by, rate)
            print(f"  {model:32} WER {rate(rows):.1f} ({lo:.0f}-{hi:.0f})  CER {rate(rows, 2):.1f}")
        for a, b in itertools.combinations(done, 2):
            both = {n: [(x[0] - y[0], x[1]) for x, y in zip(done[a][n], done[b][n])] for n in done[a]}
            d, (lo, hi) = rate([x for v in both.values() for x in v]), spread(both, rate)
            verdict = "one speaker, can't tell" if len(both) < 2 else "tie" if lo <= 0 <= hi else f"{a if d < 0 else b} better"
            print(f"    {a} - {b}: {d:+.1f} ({lo:+.1f} to {hi:+.1f})  {verdict}")
