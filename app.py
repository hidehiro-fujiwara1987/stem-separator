import gradio as gr
from pathlib import Path
import tempfile
import subprocess
import json
import socket
import socketserver
import threading
import os
import mimetypes
from http.server import BaseHTTPRequestHandler
import soundfile as sf
import torch

BASE_DIR   = Path(__file__).parent.resolve()
OUTPUT_DIR = BASE_DIR / "separated"
URLS_FILE  = BASE_DIR / "track_urls.json"


# ── 空きポートを自動検出 ──────────────────────────────────────────
def _find_port():
    for p in range(7861, 7880):
        try:
            with socket.socket() as s:
                s.bind(("127.0.0.1", p))
                return p
        except OSError:
            pass
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]

STATIC_PORT = _find_port()
print(f"[server] static file server port: {STATIC_PORT}")


# ── Range 対応静的ファイルサーバー ────────────────────────────────
class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        rel  = self.path.split("?")[0].lstrip("/")
        path = os.path.normpath(os.path.join(str(BASE_DIR), rel))
        if not os.path.isfile(path):
            self.send_error(404); return
        size = os.path.getsize(path)
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        if rng:
            r = rng.replace("bytes=", "").split("-")
            start = int(r[0]) if r[0] else 0
            end   = int(r[1]) if r[1] else size - 1
            self.send_response(206)
        else:
            self.send_response(200)
        length = end - start + 1
        ct = mimetypes.guess_type(path)[0] or "application/octet-stream"
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(length))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            rem = length
            while rem:
                chunk = f.read(min(65536, rem))
                if not chunk: break
                try: self.wfile.write(chunk)
                except: break
                rem -= len(chunk)
    def log_message(self, *_): pass

class _Server(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True

threading.Thread(
    target=lambda: _Server(("127.0.0.1", STATIC_PORT), _Handler).serve_forever(),
    daemon=True
).start()


# ── 音声変換 ─────────────────────────────────────────────────────
def load_audio(path: str):
    tmp = Path(tempfile.mktemp(suffix=".wav"))
    try:
        r = subprocess.run(
            ["ffmpeg", "-i", path, "-ar", "44100", "-ac", "2", str(tmp), "-y"],
            capture_output=True, text=True
        )
        if r.returncode != 0:
            raise gr.Error(f"変換失敗\n{r.stderr[-400:]}")
        data, sr = sf.read(str(tmp), always_2d=True)
        return torch.from_numpy(data.T).float(), sr
    finally:
        tmp.unlink(missing_ok=True)


# ── 分離処理 ─────────────────────────────────────────────────────
def separate(audio_path: str, progress=gr.Progress(track_tqdm=True)):
    if audio_path is None:
        return None, None, None, None

    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    OUTPUT_DIR.mkdir(exist_ok=True)
    progress(0.05, desc="読み込み中...")
    model = get_model("htdemucs")
    model.eval()

    progress(0.10, desc="変換中...")
    wav, sr = load_audio(audio_path)
    wav = convert_audio(wav, sr, model.samplerate, model.audio_channels).unsqueeze(0)

    progress(0.15, desc="分離中（数分かかります）...")
    with torch.no_grad():
        sources = apply_model(model, wav, progress=True)[0]

    progress(0.95, desc="保存中...")
    sources = sources.cpu()
    result_dir = OUTPUT_DIR / "htdemucs" / Path(audio_path).stem
    result_dir.mkdir(parents=True, exist_ok=True)

    out = {}
    for name, src in zip(model.sources, sources):
        p = result_dir / f"{name}.wav"
        sf.write(str(p), src.numpy().T, model.samplerate)
        out[name] = str(p)

    # 静的サーバー経由の URL を JSON に保存
    def url(p):
        rel = Path(p).relative_to(BASE_DIR).as_posix()
        return f"http://127.0.0.1:{STATIC_PORT}/{rel}"

    with open(URLS_FILE, "w") as f:
        json.dump({k: url(v) for k, v in out.items()}, f)

    return out["vocals"], out["drums"], out["bass"], out["other"]


# ── JavaScript ────────────────────────────────────────────────────
# 分離完了後: URL保存 + ビープ（非同期OK。再生ボタン押下より前に完了する）
SET_URLS_JS = f"""
() => {{
    fetch('http://127.0.0.1:{STATIC_PORT}/track_urls.json?' + Date.now())
    .then(function(r){{ return r.json(); }})
    .then(function(d){{
        window._track_urls = [d.vocals, d.drums, d.bass, d.other];
    }});
    var ctx = new AudioContext();
    [0,.18,.36].forEach(function(t){{
        var o=ctx.createOscillator(), g=ctx.createGain();
        o.connect(g); g.connect(ctx.destination);
        o.frequency.value=880;
        g.gain.setValueAtTime(.3,ctx.currentTime+t);
        g.gain.exponentialRampToValueAtTime(.001,ctx.currentTime+t+.15);
        o.start(ctx.currentTime+t); o.stop(ctx.currentTime+t+.15);
    }});
}}
"""

PLAY_JS = """
() => {
    // Gradio 5+ はシャドウDOMなし → document を直接使う
    var app = document.querySelector('gradio-app');
    var root = (app && app.shadowRoot) ? app.shadowRoot : document;

    var btns = Array.from(root.querySelectorAll('button'));
    // aria-label="Play" のボタン（再生待機中）を探す
    var playBtns = btns.filter(function(b) {
        var label = b.getAttribute('aria-label') || '';
        return label === '再生' || label.toLowerCase() === 'play';
    });

    // 入力音源プレーヤーを除いた最後の4つ（出力トラック）
    var targets = playBtns.length > 4 ? playBtns.slice(-4) : playBtns;
    targets.forEach(function(b) { b.click(); });

    if (targets.length === 0) {
        // デバッグ: 全ボタンの aria-label を確認
        var labels = btns.map(function(b){ return b.getAttribute('aria-label'); }).join(', ');
        alert('再生ボタンが見つかりません。ボタンのaria-label: ' + labels);
    }
}
"""

STOP_JS = """
() => {
    var app = document.querySelector('gradio-app');
    var root = (app && app.shadowRoot) ? app.shadowRoot : document;
    Array.from(root.querySelectorAll('button')).filter(function(b) {
        var label = b.getAttribute('aria-label') || '';
        return label === '一時停止' || label.toLowerCase() === 'pause';
    }).forEach(function(b) { b.click(); });
}
"""

# ── Gradio UI ─────────────────────────────────────────────────────
with gr.Blocks(title="Stem Separator") as demo:
    gr.Markdown("# Stem Separator\n音源を **Vocals / Drums / Bass / Other** に分離します。")

    audio_in = gr.Audio(label="音源をドロップ", type="filepath")
    btn = gr.Button("分離する", variant="primary")

    with gr.Row():
        out_v = gr.Audio(label="Vocals")
        out_d = gr.Audio(label="Drums")
    with gr.Row():
        out_b = gr.Audio(label="Bass")
        out_o = gr.Audio(label="Other")

    with gr.Row():
        play_btn = gr.Button("▶ 全トラック再生", variant="primary")
        stop_btn = gr.Button("■ 停止")

    btn.click(
        fn=separate, inputs=audio_in,
        outputs=[out_v, out_d, out_b, out_o]
    ).then(fn=None, inputs=None, js=SET_URLS_JS)

    play_btn.click(fn=None, inputs=None, js=PLAY_JS)
    stop_btn.click(fn=None, inputs=None, js=STOP_JS)

if __name__ == "__main__":
    demo.launch()
