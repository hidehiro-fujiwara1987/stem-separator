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
from urllib.parse import unquote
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
        rel  = unquote(self.path.split("?")[0].lstrip("/"))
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


YTDLP = "/Users/fujiwaraeidai/Library/Python/3.10/bin/yt-dlp"

# ── YouTube ダウンロード ──────────────────────────────────────────
def download_youtube(url: str) -> str:
    """YouTube URL から音声をダウンロードしてパスを返す"""
    url = url.strip()
    if not url:
        raise gr.Error("URLを入力してください")
    tmp_dir = Path(tempfile.mkdtemp())
    out_tmpl = str(tmp_dir / "%(title)s.%(ext)s")
    # wav変換はせず最良音質のまま落とす（load_audioがffmpegで変換）
    r = subprocess.run(
        [YTDLP, "-x", "--no-playlist",
         "-o", out_tmpl, url],
        capture_output=True, text=True,
        timeout=300
    )
    if r.returncode != 0:
        raise gr.Error(f"ダウンロード失敗\n{r.stderr[-400:]}")
    files = [f for f in tmp_dir.iterdir() if f.is_file()]
    if not files:
        raise gr.Error("ダウンロードしたファイルが見つかりません")
    return str(files[0])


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


# ── BPM / キー解析 ───────────────────────────────────────────────
def analyze_audio(path: str) -> str:
    try:
        import librosa
        import numpy as np
        y, sr = librosa.load(path, mono=True, duration=60)

        # BPM
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = round(float(np.atleast_1d(tempo)[0]), 1)

        # キー推定（Krumhansl-Schmuckler プロファイル）
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
        major = [6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88]
        minor = [6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17]
        notes = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
        best_score, best_key, best_mode = -999, 0, 'Major'
        for i in range(12):
            rot = np.roll(chroma, -i)
            for prof, mode in [(major,'Major'),(minor,'minor')]:
                score = float(np.corrcoef(rot, prof)[0, 1])
                if score > best_score:
                    best_score, best_key, best_mode = score, i, mode
        key_str = f"{notes[best_key]} {best_mode}"
        print(f"[analyze] BPM: {bpm} / Key: {key_str}")
        return (f'<p style="margin:4px 0;font-size:14px;display:flex;align-items:center;gap:6px;">'
                f'BPM: <input id="bpm_val" type="number" data-orig="{bpm}" value="{bpm}" min="20" max="300" step="0.1"'
                f' style="width:70px;font-weight:bold;font-size:14px;padding:2px 4px;border-radius:4px;border:1px solid #888;background:#2a2a3e;color:#eee;"'
                f' onchange="window._bpmInput&&window._bpmInput(this.value)">'
                f'&nbsp;/ Key: <strong>{key_str}</strong></p>')
    except Exception as e:
        print(f"[analyze] error: {e}")
        return f'<p style="color:#e74c3c;">解析エラー: {e}</p>'


# ── 変換履歴 ─────────────────────────────────────────────────────
STEMS_4 = ["vocals", "drums", "bass", "other"]
STEMS_6 = ["vocals", "drums", "bass", "other", "guitar", "piano"]

def get_history():
    htdemucs_dir = OUTPUT_DIR / "htdemucs"
    if not htdemucs_dir.exists():
        return []
    folders = [
        f for f in sorted(htdemucs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        if f.is_dir() and all((f / f"{s}.wav").exists() for s in STEMS_4)
    ]
    return [f.name for f in folders]

def load_history(name):
    if not name:
        return None, None, None, None, None, None, ""
    folder = OUTPUT_DIR / "htdemucs" / name
    def url(p):
        rel = Path(p).relative_to(BASE_DIR).as_posix()
        return f"http://127.0.0.1:{STATIC_PORT}/{rel}"
    is_6s = all((folder / f"{s}.wav").exists() for s in STEMS_6)
    stems = STEMS_6 if is_6s else STEMS_4
    out = {s: str(folder / f"{s}.wav") for s in stems if (folder / f"{s}.wav").exists()}
    with open(URLS_FILE, "w") as f:
        json.dump({k: url(v) for k, v in out.items()}, f)
    analysis = analyze_audio(out["vocals"])
    return (
        out.get("vocals"), out.get("drums"), out.get("bass"), out.get("other"),
        out.get("guitar"), out.get("piano"), analysis
    )

def refresh_history():
    return gr.Dropdown(choices=get_history())

def open_folder(name):
    if name:
        target = OUTPUT_DIR / "htdemucs" / name
    else:
        target = OUTPUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(["open", str(target)])


# ── 分離処理 ─────────────────────────────────────────────────────
def separate(audio_path: str, model_choice: str, shifts: int, progress=gr.Progress(track_tqdm=True)):
    if audio_path is None:
        return None, None, None, None, None, None, ""

    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    model_name = "htdemucs_6s" if "6" in model_choice else "htdemucs"
    shifts = int(shifts)

    OUTPUT_DIR.mkdir(exist_ok=True)
    progress(0.05, desc="読み込み中...")
    model = get_model(model_name)
    model.eval()

    progress(0.10, desc="変換中...")
    wav, sr = load_audio(audio_path)
    wav = convert_audio(wav, sr, model.samplerate, model.audio_channels).unsqueeze(0)

    desc = f"分離中（{model_name}, shifts={shifts}）..."
    progress(0.15, desc=desc)
    with torch.no_grad():
        sources = apply_model(model, wav, progress=True, shifts=shifts)[0]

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

    progress(0.98, desc="解析中...")
    analysis = analyze_audio(audio_path)

    return (
        out.get("vocals"), out.get("drums"), out.get("bass"), out.get("other"),
        out.get("guitar"), out.get("piano"), analysis
    )


# ── JavaScript ────────────────────────────────────────────────────
ALL_STEMS = ['vocals', 'drums', 'bass', 'other', 'guitar', 'piano']

# 分離完了後: 自前の<audio>要素を生成して window._audios に格納 + ビープ
SET_URLS_JS = f"""
() => {{
    fetch('http://127.0.0.1:{STATIC_PORT}/track_urls.json?' + Date.now())
    .then(function(r){{ return r.json(); }})
    .then(function(d){{
        var allStems = {json.dumps(ALL_STEMS)};
        var activeStems = allStems.filter(function(s){{ return !!d[s]; }});
        var is6s = activeStems.length > 4;

        // 既存の自前audioを破棄
        (window._audios || []).forEach(function(a){{ a.pause(); a.src=''; }});
        window._audios = activeStems.map(function(name){{
            var a = document.createElement('audio');
            a.src = d[name];
            a.preload = 'auto';
            document.body.appendChild(a);
            return a;
        }});
        window._stemNames = activeStems;

        // 終了時にシークバーをリセット
        window._audios[0].addEventListener('ended', function(){{
            window._audiosPlaying = false;
            var seekEl = document.getElementById('master_seek');
            if (seekEl) seekEl.value = 0;
        }});
        window._audiosPlaying = false;

        // Guitar / Piano 行の表示切替
        [4, 5].forEach(function(i){{
            var wfRow  = document.getElementById('wf-row-' + i);
            var ctrlEl = document.getElementById('track-ctrl-' + i);
            var show = is6s && !!d[allStems[i]];
            if (wfRow)  wfRow.style.display  = show ? 'flex' : 'none';
            if (ctrlEl) ctrlEl.style.display = show ? 'flex' : 'none';
        }});

        // 波形を描画
        if (window._drawWaveforms) {{
            var urls = activeStems.map(function(s){{ return d[s]; }});
            window._drawWaveforms(urls);
        }}
    }});
    // ビープ音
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

# 再生/一時停止トグル（window._audiosを直接制御）
PLAY_JS = """
() => {
    var as = window._audios;
    if (!as || !as.length) { alert('先に音源を分離してください'); return; }
    if (window._audiosPlaying) {
        as.forEach(function(a) { a.pause(); });
        window._audiosPlaying = false;
    } else {
        var t = as[0].currentTime;
        var errors = [];
        as.forEach(function(a, i) {
            a.currentTime = t;
            var p = a.play();
            if (p) p.catch(function(e) { errors.push(i + ': ' + e.message + ' src=' + a.src.slice(-40)); });
        });
        setTimeout(function() {
            if (errors.length) alert('再生エラー:\\n' + errors.join('\\n'));
        }, 500);
        window._audiosPlaying = true;
    }
}
"""

# 停止して先頭に戻る
STOP_JS = """
() => {
    var as = window._audios;
    if (!as) return;
    as.forEach(function(a) { a.pause(); a.currentTime = 0; });
    window._audiosPlaying = false;
    var seekEl = document.getElementById('master_seek');
    var curEl  = document.getElementById('master_cur');
    if (seekEl) seekEl.value = 0;
    if (curEl)  curEl.textContent = '0:00';
}
"""

CTRL_HEAD = """<script>
(function() {
    function fmt(s) {
        if (!isFinite(s)) return '--:--';
        return Math.floor(s/60) + ':' + ('0'+Math.floor(s%60)).slice(-2);
    }

    // ミュート・音量状態（最大6トラック）
    window._muted   = [false,false,false,false,false,false];
    window._volumes = [1,1,1,1,1,1];

    function _trackCount() {
        return (window._audios || []).length;
    }

    function _applyVolume(i) {
        var as = window._audios;
        if (as && as[i]) as[i].volume = window._muted[i] ? 0 : window._volumes[i];
    }

    // 音量スライダー（0〜100）
    window._setVolume = function(i, val) {
        window._volumes[i] = parseFloat(val) / 100;
        window._muted[i] = false;
        var btn = document.getElementById('mute_' + i);
        if (btn) btn.style.background = '#555';
        _applyVolume(i);
        _updateSoloBtns();
    };

    // ミュートボタン
    window._toggleMute = function(i) {
        window._muted[i] = !window._muted[i];
        _applyVolume(i);
        var btn = document.getElementById('mute_' + i);
        if (btn) btn.style.background = window._muted[i] ? '#e74c3c' : '#555';
        _updateSoloBtns();
    };

    // ソロボタン
    window._toggleSolo = function(i) {
        var n = _trackCount();
        var indices = Array.from({length:n}, function(_,j){return j;});
        var othersAllMuted = indices.filter(function(j){return j!==i;})
                                   .every(function(j){return window._muted[j];});
        indices.forEach(function(j) {
            window._muted[j] = (j !== i) ? !othersAllMuted : false;
            _applyVolume(j);
            var mb = document.getElementById('mute_' + j);
            if (mb) mb.style.background = window._muted[j] ? '#e74c3c' : '#555';
        });
        _updateSoloBtns();
    };

    function _updateSoloBtns() {
        var n = _trackCount();
        var indices = Array.from({length:n}, function(_,j){return j;});
        indices.forEach(function(i) {
            var isSolo = !window._muted[i] &&
                indices.filter(function(j){return j!==i;}).every(function(j){return window._muted[j];});
            var sb = document.getElementById('solo_' + i);
            if (sb) sb.style.background = isSolo ? '#f39c12' : '#555';
        });
    }

    // シークバー操作
    window._masterSeek = function(val) {
        var as = window._audios;
        if (!as || !as[0] || !as[0].duration) return;
        var t = (val / 1000) * as[0].duration;
        as.forEach(function(a) { a.currentTime = t; });
    };

    // 再生位置・時刻表示を100msごとに更新
    setInterval(function() {
        var as = window._audios;
        if (!as || !as[0]) return;
        var a0 = as[0];
        var seekEl = document.getElementById('master_seek');
        var curEl  = document.getElementById('master_cur');
        var durEl  = document.getElementById('master_dur');
        if (durEl)  durEl.textContent = fmt(a0.duration);
        if (curEl)  curEl.textContent = fmt(a0.currentTime);
        if (seekEl && !seekEl._dragging && a0.duration) {
            seekEl.value = (a0.currentTime / a0.duration) * 1000;
        }
        // 波形カーソル更新
        if (a0.duration) _updateWfCursors(a0.currentTime / a0.duration);
    }, 50);

    // ── 波形描画 ──────────────────────────────────────────
    var WF_COLORS = ['#4CAF50','#2196F3','#FF9800','#9C27B0','#F44336','#00BCD4'];
    var _wfImages = [null, null, null, null]; // 静的波形のImageData

    function _drawWf(canvas, audioBuffer, color) {
        canvas.width  = canvas.offsetWidth  || 800;
        canvas.height = canvas.offsetHeight || 60;
        var w = canvas.width, h = canvas.height;
        var ctx = canvas.getContext('2d');
        var data = audioBuffer.getChannelData(0);
        var step = Math.ceil(data.length / w);
        ctx.fillStyle = '#1e1e2e';
        ctx.fillRect(0, 0, w, h);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (var x = 0; x < w; x++) {
            var mn = 1, mx = -1;
            for (var j = 0; j < step; j++) {
                var v = data[x * step + j] || 0;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            ctx.moveTo(x + 0.5, (1 + mn) / 2 * h);
            ctx.lineTo(x + 0.5, (1 + mx) / 2 * h);
        }
        ctx.stroke();
        return ctx.getImageData(0, 0, w, h);
    }

    function _updateWfCursors(ratio) {
        [0,1,2,3].forEach(function(i) {
            var img = _wfImages[i];
            if (!img) return;
            var canvas = document.getElementById('wf_' + i);
            if (!canvas) return;
            var ctx = canvas.getContext('2d');
            ctx.putImageData(img, 0, 0);
            var x = Math.round(ratio * canvas.width);
            ctx.strokeStyle = 'rgba(255,255,255,0.9)';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, canvas.height);
            ctx.stroke();
        });
    }

    window._drawWaveforms = function(urls) {
        var actx = new (window.AudioContext || window.webkitAudioContext)();
        var container = document.getElementById('wf-container');
        if (container) container.style.display = 'block';
        _wfImages = [null, null, null, null];
        urls.forEach(function(url, i) {
            fetch(url)
            .then(function(r) { return r.arrayBuffer(); })
            .then(function(buf) { return actx.decodeAudioData(buf); })
            .then(function(audioBuffer) {
                var canvas = document.getElementById('wf_' + i);
                if (!canvas) return;
                _wfImages[i] = _drawWf(canvas, audioBuffer, WF_COLORS[i]);
                // クリックでシーク
                if (!canvas._seekAttached) {
                    canvas._seekAttached = true;
                    canvas.addEventListener('click', function(e) {
                        var r = canvas.getBoundingClientRect();
                        var ratio = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
                        var as = window._audios;
                        if (!as || !as[0] || !as[0].duration) return;
                        var t = ratio * as[0].duration;
                        as.forEach(function(a) { a.currentTime = t; });
                        var seekEl = document.getElementById('master_seek');
                        if (seekEl) seekEl.value = ratio * 1000;
                    });
                }
            })
            .catch(function(e) { console.warn('waveform decode error:', e); });
        });
    };

    // 再生速度制御（自前HTML要素を使用）
    window._speedApply = function(val) {
        var spd = Math.max(0.5, Math.min(2.0, parseFloat(val)));
        (window._audios || []).forEach(function(a) { a.playbackRate = spd; });
        var rng = document.getElementById('speed_range');
        var num = document.getElementById('speed_num');
        if (rng) rng.value = spd;
        if (num) num.value = spd.toFixed(1);
        // BPM入力欄を速度に合わせて更新
        var bpmEl = document.getElementById('bpm_val');
        if (bpmEl) {
            var orig = parseFloat(bpmEl.getAttribute('data-orig'));
            if (orig) bpmEl.value = (orig * spd).toFixed(1);
        }
    };

    // BPM入力 → 速度を逆算してスライダーと_audiosに反映
    window._bpmInput = function(newBpm) {
        var bpmEl = document.getElementById('bpm_val');
        if (!bpmEl) return;
        var orig = parseFloat(bpmEl.getAttribute('data-orig'));
        if (!orig) return;
        var spd = Math.max(0.5, Math.min(2.0, parseFloat(newBpm) / orig));
        window._speedApply(spd);
    };
})();
</script>"""

# ── Gradio UI ─────────────────────────────────────────────────────
with gr.Blocks(title="Stem Separator") as demo:
    gr.Markdown("# Stem Separator\n音源を **Vocals / Drums / Bass / Other** に分離します。")

    with gr.Row():
        history_dd = gr.Dropdown(
            label="変換履歴",
            choices=get_history(),
            interactive=True,
            scale=3
        )
        refresh_btn  = gr.Button("↺ 更新", scale=1)
        open_dir_btn = gr.Button("📂 フォルダを開く", scale=1)

    with gr.Row():
        model_radio = gr.Radio(
            choices=["4ステム (htdemucs)", "6ステム (htdemucs_6s)"],
            value="4ステム (htdemucs)",
            label="モデル選択",
            interactive=True,
            scale=3
        )
        shifts_slider = gr.Slider(
            minimum=0, maximum=10, step=1, value=0,
            label="Shifts（0=標準 / 2=高品質 / 10=最高品質・低速）",
            interactive=True,
            scale=2
        )

    with gr.Row():
        yt_url = gr.Textbox(
            label="YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            scale=4
        )
        yt_btn = gr.Button("⬇ ダウンロード", scale=1)

    audio_in = gr.Audio(label="音源をドロップ（またはYouTubeからダウンロード）", type="filepath")
    btn = gr.Button("分離する", variant="primary")

    with gr.Row():
        out_v = gr.Audio(label="Vocals")
        out_d = gr.Audio(label="Drums")
    with gr.Row():
        out_b = gr.Audio(label="Bass")
        out_o = gr.Audio(label="Other")
    with gr.Row():
        out_g = gr.Audio(label="Guitar", visible=False)
        out_p = gr.Audio(label="Piano",  visible=False)

    # 波形表示（分離後に表示）
    gr.HTML("""
<div id="wf-container" style="display:none;margin:8px 0;">
  <div id="wf-row-0" style="display:flex;align-items:center;gap:6px;margin:3px 0;">
    <span style="font-size:11px;color:#4CAF50;width:36px;flex-shrink:0;">VOC</span>
    <canvas id="wf_0" style="flex:1;height:55px;border-radius:4px;cursor:pointer;display:block;"></canvas>
  </div>
  <div id="wf-row-1" style="display:flex;align-items:center;gap:6px;margin:3px 0;">
    <span style="font-size:11px;color:#2196F3;width:36px;flex-shrink:0;">DRM</span>
    <canvas id="wf_1" style="flex:1;height:55px;border-radius:4px;cursor:pointer;display:block;"></canvas>
  </div>
  <div id="wf-row-2" style="display:flex;align-items:center;gap:6px;margin:3px 0;">
    <span style="font-size:11px;color:#FF9800;width:36px;flex-shrink:0;">BSS</span>
    <canvas id="wf_2" style="flex:1;height:55px;border-radius:4px;cursor:pointer;display:block;"></canvas>
  </div>
  <div id="wf-row-3" style="display:flex;align-items:center;gap:6px;margin:3px 0;">
    <span style="font-size:11px;color:#9C27B0;width:36px;flex-shrink:0;">OTH</span>
    <canvas id="wf_3" style="flex:1;height:55px;border-radius:4px;cursor:pointer;display:block;"></canvas>
  </div>
  <div id="wf-row-4" style="display:none;align-items:center;gap:6px;margin:3px 0;">
    <span style="font-size:11px;color:#F44336;width:36px;flex-shrink:0;">GTR</span>
    <canvas id="wf_4" style="flex:1;height:55px;border-radius:4px;cursor:pointer;display:block;"></canvas>
  </div>
  <div id="wf-row-5" style="display:none;align-items:center;gap:6px;margin:3px 0;">
    <span style="font-size:11px;color:#00BCD4;width:36px;flex-shrink:0;">PNO</span>
    <canvas id="wf_5" style="flex:1;height:55px;border-radius:4px;cursor:pointer;display:block;"></canvas>
  </div>
</div>
""")

    analysis_out = gr.HTML("")

    # ミュート・ソロ・音量
    gr.HTML("""
<style>
.track-ctrl { flex:1; display:flex; flex-direction:column; align-items:center; gap:4px; }
.track-ctrl span { font-size:12px; color:#aaa; }
.track-ctrl .ms { display:flex; gap:4px; }
.track-ctrl button { background:#555; color:#fff; border:none; border-radius:4px;
                     padding:4px 10px; cursor:pointer; font-weight:bold; }
.track-ctrl input[type=range] {
    -webkit-appearance: none; width: 90%; height: 4px;
    border-radius: 2px; background: #555; outline: none; cursor: pointer;
}
.track-ctrl input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none; width: 12px; height: 12px;
    border-radius: 50%; background: #e67e22; cursor: pointer;
}
</style>
<div style="display:flex;gap:8px;margin:6px 0;flex-wrap:wrap;">
  <div class="track-ctrl" id="track-ctrl-0">
    <span>Vocals</span>
    <div class="ms">
      <button id="mute_0" onclick="window._toggleMute&&window._toggleMute(0)">M</button>
      <button id="solo_0" onclick="window._toggleSolo&&window._toggleSolo(0)">S</button>
    </div>
    <input type="range" id="vol_0" min="0" max="100" value="100"
           oninput="window._setVolume&&window._setVolume(0,this.value)">
  </div>
  <div class="track-ctrl" id="track-ctrl-1">
    <span>Drums</span>
    <div class="ms">
      <button id="mute_1" onclick="window._toggleMute&&window._toggleMute(1)">M</button>
      <button id="solo_1" onclick="window._toggleSolo&&window._toggleSolo(1)">S</button>
    </div>
    <input type="range" id="vol_1" min="0" max="100" value="100"
           oninput="window._setVolume&&window._setVolume(1,this.value)">
  </div>
  <div class="track-ctrl" id="track-ctrl-2">
    <span>Bass</span>
    <div class="ms">
      <button id="mute_2" onclick="window._toggleMute&&window._toggleMute(2)">M</button>
      <button id="solo_2" onclick="window._toggleSolo&&window._toggleSolo(2)">S</button>
    </div>
    <input type="range" id="vol_2" min="0" max="100" value="100"
           oninput="window._setVolume&&window._setVolume(2,this.value)">
  </div>
  <div class="track-ctrl" id="track-ctrl-3">
    <span>Other</span>
    <div class="ms">
      <button id="mute_3" onclick="window._toggleMute&&window._toggleMute(3)">M</button>
      <button id="solo_3" onclick="window._toggleSolo&&window._toggleSolo(3)">S</button>
    </div>
    <input type="range" id="vol_3" min="0" max="100" value="100"
           oninput="window._setVolume&&window._setVolume(3,this.value)">
  </div>
  <div class="track-ctrl" id="track-ctrl-4" style="display:none;">
    <span>Guitar</span>
    <div class="ms">
      <button id="mute_4" onclick="window._toggleMute&&window._toggleMute(4)">M</button>
      <button id="solo_4" onclick="window._toggleSolo&&window._toggleSolo(4)">S</button>
    </div>
    <input type="range" id="vol_4" min="0" max="100" value="100"
           oninput="window._setVolume&&window._setVolume(4,this.value)">
  </div>
  <div class="track-ctrl" id="track-ctrl-5" style="display:none;">
    <span>Piano</span>
    <div class="ms">
      <button id="mute_5" onclick="window._toggleMute&&window._toggleMute(5)">M</button>
      <button id="solo_5" onclick="window._toggleSolo&&window._toggleSolo(5)">S</button>
    </div>
    <input type="range" id="vol_5" min="0" max="100" value="100"
           oninput="window._setVolume&&window._setVolume(5,this.value)">
  </div>
</div>
""")

    # マスターシークバー
    gr.HTML("""
<div style="padding:4px 0 2px;">
  <input type="range" id="master_seek" min="0" max="1000" value="0"
         style="width:100%;cursor:pointer;accent-color:#e67e22;"
         onmousedown="this._dragging=true"
         onmouseup="this._dragging=false; window._masterSeek && window._masterSeek(this.value)"
         oninput="window._masterSeek && window._masterSeek(this.value)">
  <div style="display:flex;justify-content:space-between;font-size:11px;color:#888;margin-top:2px;">
    <span id="master_cur">0:00</span><span id="master_dur">--:--</span>
  </div>
</div>
""")

    with gr.Row():
        play_btn = gr.Button("▶ 全トラック再生 / 一時停止", variant="primary")
        stop_btn = gr.Button("■ 停止（先頭へ）")

    gr.HTML("""
<div style="padding:6px 0 2px;">
  <div style="font-size:13px;color:#eee;margin-bottom:4px;">再生速度</div>
  <div style="display:flex;align-items:center;gap:8px;">
    <input type="range" id="speed_range" min="0.5" max="2.0" step="0.1" value="1.0"
           style="flex:1;accent-color:#e67e22;cursor:pointer;height:6px;"
           oninput="window._speedApply(this.value)">
    <input type="number" id="speed_num" min="0.5" max="2.0" step="0.1" value="1.0"
           style="width:60px;padding:3px 5px;border-radius:4px;border:1px solid #888;background:#2a2a3e;color:#eee;font-size:13px;"
           onchange="window._speedApply(this.value)">
    <button onclick="window._speedApply(1.0)"
            style="background:#555;color:#fff;border:none;border-radius:4px;padding:4px 10px;cursor:pointer;font-size:13px;">↺</button>
  </div>
</div>
""")

    # 分離完了後: トラック出力 → SET_URLS_JS → 履歴更新
    btn.click(
        fn=separate, inputs=[audio_in, model_radio, shifts_slider],
        outputs=[out_v, out_d, out_b, out_o, out_g, out_p, analysis_out]
    ).then(
        fn=lambda g, p: (gr.Audio(visible=g is not None), gr.Audio(visible=p is not None)),
        inputs=[out_g, out_p], outputs=[out_g, out_p]
    ).then(fn=None, inputs=None, js=SET_URLS_JS
    ).then(fn=refresh_history, outputs=history_dd)

    # 履歴から選択してロード
    history_dd.change(
        fn=load_history, inputs=history_dd,
        outputs=[out_v, out_d, out_b, out_o, out_g, out_p, analysis_out]
    ).then(
        fn=lambda g, p: (gr.Audio(visible=g is not None), gr.Audio(visible=p is not None)),
        inputs=[out_g, out_p], outputs=[out_g, out_p]
    ).then(fn=None, inputs=None, js=SET_URLS_JS)

    # YouTube ダウンロード → audio_in にセット
    yt_btn.click(fn=download_youtube, inputs=yt_url, outputs=audio_in)

    # 手動更新ボタン
    refresh_btn.click(fn=refresh_history, outputs=history_dd)
    open_dir_btn.click(fn=open_folder, inputs=history_dd)

    play_btn.click(fn=None, inputs=None, js=PLAY_JS)
    stop_btn.click(fn=None, inputs=None, js=STOP_JS)

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(BASE_DIR)], head=CTRL_HEAD, share=True)
