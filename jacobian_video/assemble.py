"""Concatenate scene renders, mix in BGM ducked under the narration, write chapters."""
import json, pathlib, subprocess

ROOT = pathlib.Path(__file__).resolve().parent
R = ROOT / "renders"
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
script = json.loads((ROOT / "script.json").read_text())
ids = [s["id"] for s in script["scenes"]]


def dur(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", str(p)]).decode())


# 1) normalise every scene to identical streams, then concat
parts, chapters, t = [], [], 0.0
for sid in ids:
    src = R / f"{sid}.mp4"
    norm = OUT / f"_{sid}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src),
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                    "-filter_complex", "[0:a]aresample=48000,aformat=channel_layouts=stereo[a0];"
                    "[a0][1:a]amix=inputs=2:duration=first:normalize=0[a]",
                    "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "192k", str(norm)], check=True)
    d = dur(norm)
    title = next(s["title"] for s in script["scenes"] if s["id"] == sid)
    chapters.append((t, title))
    t += d
    parts.append(norm)
lst = OUT / "_list.txt"
lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
voice = OUT / "_voice.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                str(voice)], check=True)
total = dur(voice)

# 2) BGM: trim, fade, duck under speech with a sidechain compressor
bgm = ROOT / "music" / "bgm.wav"
final = OUT / "jacobian_conjecture_explained.mp4"
if bgm.exists():
    fc = (f"[1:a]atrim=0:{total:.2f},volume=0.55,afade=t=in:d=2,afade=t=out:st={total-6:.2f}:d=6[m];"
          "[0:a]asplit=2[v1][v2];"
          "[m][v1]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=600:makeup=1[md];"
          "[v2][md]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[a]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(voice), "-i", str(bgm), "-filter_complex", fc,
                    "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", str(final)], check=True)
else:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(voice), "-c", "copy", "-movflags", "+faststart",
                    str(final)], check=True)

# 3) chapters (YouTube style) + embed as mp4 chapters
lines = [f"{int(s)//60}:{int(s)%60:02d} {title}" for s, title in chapters]
(OUT / "chapters.txt").write_text("\n".join(lines) + "\n")
meta = [";FFMETADATA1", "title=ヤコビアン予想を初心者向けに解説"]
for i, (s, title) in enumerate(chapters):
    e = chapters[i + 1][0] if i + 1 < len(chapters) else total
    meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(s*1000)}", f"END={int(e*1000)}", f"title={title}"]
(OUT / "_meta.txt").write_text("\n".join(meta) + "\n")
tmp = OUT / "_final_ch.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(final), "-i", str(OUT / "_meta.txt"),
                "-map_metadata", "1", "-map_chapters", "1", "-c", "copy", "-movflags", "+faststart", str(tmp)],
               check=True)
tmp.replace(final)
for p in OUT.glob("_*"):
    p.unlink()
print("\n".join(lines))
print(f"total {total:.1f}s ->", final)
