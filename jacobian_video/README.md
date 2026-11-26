# ヤコビアン予想 解説動画（初心者向け）

完成動画: `output/jacobian_conjecture_explained.mp4`（1920×1080 / 30fps / 約6分48秒、日本語音声・字幕・BGM・チャプター付き）

チャプターは `output/chapters.txt` を参照してください。

## 作り方（再生成）

```bash
python3 tts.py                                   # script.json → audio/*.wav, durations.json (Open JTalk)
/opt/mvenv/bin/python music/make_bgm.py          # オリジナルBGMを合成 → music/bgm.wav
for s in scenes/s*.py; do                       # 各シーンを manim でレンダリング → renders/<id>.mp4
  /opt/mvenv/bin/manim --disable_caching -r 1920,1080 --fps 30 $s
done
/opt/mvenv/bin/python assemble.py                # 結合 + BGM（ナレーションに合わせて自動で音量を下げる）+ チャプター
```

- `script.json` — 台本（字幕テキスト `text` と読み上げ用 `yomi`）
- `common.py` — 共通デザイン、字幕、口パクするキャラクター（音声の音量に連動）、タイミング制御
- `scenes/` — 10シーンの manim アニメーション

## クレジット
- 音声合成: Open JTalk, HTS Voice "Mei" / "Takumi"（MMDAgent, Nagoya Institute of Technology, CC BY 3.0）
- アニメーション: Manim Community
- BGM: numpy/scipy によるオリジナル合成
