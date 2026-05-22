# Stem Separator

Demucs を使って音源を **Vocals / Drums / Bass / Other** の4トラックに分離するWebアプリ。

## 機能

- 音源ファイルをドロップするだけで自動分離
- 全トラック一括再生・一時停止（トグル）
- 全トラック停止＆先頭に戻る
- 再生速度変更（0.5x〜2.0x）
- 入力音源の波形をクリックすると全出力トラックが同じ位置にシーク

## 必要環境

- Python 3.10+
- ffmpeg（パスが通っていること）

## インストール

```bash
pip install gradio demucs soundfile torch
```

## 起動

```bash
python app.py
```

ブラウザで `http://127.0.0.1:7860` を開く。

## 使い方

1. 「音源をドロップ」に音声ファイル（MP3/WAV等）をドロップ
2. 「分離する」をクリック（数分かかります）
3. 完了するとビープ音が鳴り、4トラックが表示される
4. 「▶ 全トラック再生」で一括再生、「■ 停止」で先頭に戻る
5. 入力音源の波形をクリックして再生位置を変更すると全トラックが同期

## 使用技術

- [Demucs](https://github.com/facebookresearch/demucs) — 音源分離モデル（htdemucs）
- [Gradio](https://gradio.app/) — Web UI
- [WaveSurfer.js](https://wavesurfer.xyz/) — 波形表示（Gradio内蔵）
