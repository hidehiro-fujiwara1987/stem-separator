# Stem Separator

Demucs を使って音源を **Vocals / Drums / Bass / Other**（または Guitar / Piano を含む6トラック）に分離するWebアプリ。

## 機能

- 音源ファイルをドロップするだけで自動分離
- **YouTube URL から直接ダウンロード＆分離**（yt-dlp）
- **モデル選択** — 4ステム (htdemucs) / 6ステム (htdemucs_6s)
- **Shifts スライダー** — 品質調整（0=標準 / 2=高品質 / 10=最高品質・低速）
- **BPM / キー解析** — 分離後に自動表示、BPM は直接入力可
- **変換履歴** — 過去の分離結果を再分離なしで即ロード
- **📂 フォルダを開く** — 分離済みファイルをFinderで確認
- **全トラック一括再生 / 一時停止**（トグル）
- **全トラック停止 & 先頭に戻る**
- **マスターシークバー** — 全トラックの再生位置を一括変更
- **波形表示 & クリックシーク** — 分離後に波形を表示、クリックで再生位置を変更
- **再生速度変更**（0.5x〜2.0x）、BPM 入力と双方向同期
- **ミュート（M）/ ソロ（S）ボタン** — トラックの抜き差し
- **個別音量スライダー** — 各トラックを0〜100%で調整

## 必要環境

- Python 3.10+
- ffmpeg（パスが通っていること）
- yt-dlp（YouTube機能を使う場合）

## インストール

```bash
pip install gradio demucs soundfile torch librosa
pip install yt-dlp  # YouTube機能を使う場合
```

## 起動

```bash
python app.py
```

ブラウザで `http://127.0.0.1:7860` を開く。

## 使い方

1. モデルと Shifts を選択（品質優先なら shifts=2 推奨）
2. 音声ファイルをドロップ、または YouTube URL を入力して「⬇ ダウンロード」
3. 「分離する」をクリック（数分かかります）
4. 完了するとビープ音が鳴り、波形が表示される
5. 波形をクリック、またはシークバーをドラッグして再生位置を変更
6. M / S ボタンと音量スライダーで各トラックをミックス
7. 過去の分離結果は「変換履歴」から再ロード可能

## Shifts の目安

| Shifts | 処理時間 | 品質 |
|--------|---------|------|
| 0 | 1倍（基準） | 標準 |
| 2 | 約3倍 | 高品質（推奨） |
| 5 | 約6倍 | より高品質 |
| 10 | 約11倍 | 最高品質 |

## 対応音声形式

ffmpeg が対応している形式であればほぼすべて利用可能。

`MP3` `WAV` `FLAC` `M4A` `AAC` `OGG` `OPUS` `AIFF` `WMA` など

## 使用技術

- [Demucs](https://github.com/facebookresearch/demucs) — 音源分離モデル（htdemucs / htdemucs_6s）
- [Gradio](https://gradio.app/) — Web UI
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) — YouTube ダウンロード
- [librosa](https://librosa.org/) — BPM / キー解析
- Web Audio API — 波形デコード・描画
