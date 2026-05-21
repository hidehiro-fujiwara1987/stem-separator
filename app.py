import gradio as gr
import subprocess
import os
import shutil
import tempfile
from pathlib import Path

OUTPUT_DIR = Path("separated")


def separate(audio_path: str) -> tuple:
    if audio_path is None:
        return None, None, None, None

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Demucs で分離（htdemucs モデル）
    subprocess.run(
        ["python3", "-m", "demucs", "--out", str(OUTPUT_DIR), audio_path],
        check=True,
    )

    # 出力ファイルを探す
    stem_name = Path(audio_path).stem
    result_dir = OUTPUT_DIR / "htdemucs" / stem_name

    vocals = str(result_dir / "vocals.wav")
    drums  = str(result_dir / "drums.wav")
    bass   = str(result_dir / "bass.wav")
    other  = str(result_dir / "other.wav")

    return vocals, drums, bass, other


with gr.Blocks(title="Stem Separator") as demo:
    gr.Markdown("# Stem Separator\n音源を **Vocals / Drums / Bass / Other** の4トラックに分離します。")

    with gr.Row():
        audio_in = gr.Audio(label="音源をドロップ", type="filepath")

    btn = gr.Button("分離する", variant="primary")

    with gr.Row():
        out_vocals = gr.Audio(label="Vocals")
        out_drums  = gr.Audio(label="Drums")
    with gr.Row():
        out_bass   = gr.Audio(label="Bass")
        out_other  = gr.Audio(label="Other")

    btn.click(
        fn=separate,
        inputs=audio_in,
        outputs=[out_vocals, out_drums, out_bass, out_other],
    )

if __name__ == "__main__":
    demo.launch()
