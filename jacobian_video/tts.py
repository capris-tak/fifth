"""Synthesize every narration line with Open JTalk and record durations."""
import json, subprocess, wave, pathlib

ROOT = pathlib.Path(__file__).parent
DIC = "/var/lib/mecab/dic/open-jtalk/naist-jdic"
script = json.loads((ROOT / "script.json").read_text())
out = ROOT / "audio"
out.mkdir(exist_ok=True)
SPEED = {"mei": 1.0, "takumi": 1.05}
durations = {}
for sc in script["scenes"]:
    durations[sc["id"]] = []
    for i, ln in enumerate(sc["lines"]):
        voice = ROOT / "voices" / (script["speakers"][ln["sp"]]["voice"] + ".htsvoice")
        wav = out / f"{sc['id']}_{i:02d}.wav"
        subprocess.run(["open_jtalk", "-x", DIC, "-m", str(voice), "-r", str(SPEED[ln["sp"]]),
                        "-ow", str(wav)], input=ln.get("yomi", ln["text"]).encode(), check=True)
        with wave.open(str(wav)) as w:
            durations[sc["id"]].append(round(w.getnframes() / w.getframerate(), 3))
(ROOT / "durations.json").write_text(json.dumps(durations, indent=1))
for k, v in durations.items():
    print(k, len(v), "lines", round(sum(v), 1), "s")
print("total", round(sum(sum(v) for v in durations.values()), 1))
