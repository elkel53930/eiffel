"""
撮影したマゼ画像の上で、人間が格子交点(基準点)をクリック指定するツール。

Raspberry Pi にディスプレイをつながずに使う前提で、ブラウザ (同一LAN上のPC/スマホ) から
操作する。指定した点はあとでホモグラフィ(透視変換)を計算するための対応点として使う。

座標系: 東西--colsマス x 南北--rowsマスの迷路 (カメラ直下=南西/スタート隅が原点)
  col: 0..cols  (東方向=画面右上側)
  row: 0..rows  (北方向=画面左上側)
  つまり格子交点は (col, row) の組で表される、迷路の中(境界含む)の点。
  カメラは北東を向いて設置されている。
  デフォルトは標準的な8x8マイクロマウス迷路(--cols 8 --rows 8)。手元の小さいテスト迷路等
  サイズが違う場合は --cols/--rows で指定すること。

使い方:
    python reference_point_picker.py --image /path/to/capture.jpg --cols 8 --rows 8
    ブラウザで http://<Piのアドレス>:5002/ を開き、実際に壁の交点が見える場所をクリックして
    col/row を入力しながら点を追加していく。最低4点、できれば8点以上、
    画像内でなるべく広く分散させる(片側に偏らないようにする)のが望ましい。
    「保存」を押すと reference_points.json に書き出される。
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, request, send_file

app = Flask(__name__)

STATE = {}


def find_default_image() -> Path:
    candidates = sorted(
        Path("/home/k-iida/dev/robosweep_twilight/software/rpi/camera_py").glob("capture_*.jpg"),
        key=lambda p: p.stat().st_mtime,
    )
    if not candidates:
        raise SystemExit("--image が指定されておらず、既定の撮影画像も見つかりません。")
    return candidates[-1]


@app.route("/")
def index():
    cols = STATE["cols"]
    rows = STATE["rows"]
    height_mm = STATE["plane_height_mm"]
    plane_note = (
        f"壁上面(床から{height_mm}mmの平面)の交点をクリックしてください。柱の頂部の角を狙う。"
        if height_mm else
        "床面の交点をクリックしてください。柱が床に接する角を狙う。"
    )
    return f"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Reference Point Picker</title>
<style>
  body {{ font-family: sans-serif; background:#222; color:#eee; }}
  #wrap {{ position: relative; display: inline-block; }}
  #img {{ max-width: 90vw; display: block; }}
  #overlay {{ position: absolute; left: 0; top: 0; }}
  .panel {{ margin: 0.8em 0; }}
  input[type=number] {{ width: 4em; font-size: 1.1em; }}
  button {{ font-size: 1.1em; padding: 0.3em 1em; margin-right: 0.5em; }}
  table {{ border-collapse: collapse; margin-top: 0.5em; }}
  td, th {{ border: 1px solid #555; padding: 0.2em 0.6em; }}
  #status {{ margin-top: 0.5em; color: #9f9; }}
</style>
</head>
<body>
<h2>基準点(格子交点)指定ツール</h2>
<div class="panel" style="color:#ff8; font-weight:bold;">{plane_note}</div>
<div class="panel">
  迷路サイズ: 東西{cols}マス x 南北{rows}マス&nbsp;&nbsp;
  col(東方向=画面右上側, 0〜{cols}): <input id="col" type="number" min="0" max="{cols}" value="0">
  row(北方向=画面左上側, 0〜{rows}): <input id="row" type="number" min="0" max="{rows}" value="0">
  <br><small>クリックした画像上の位置に、上の col/row を持つ点を追加します。原点(0,0)はカメラ直下(南西/スタート隅)。
  カメラは北東を向いているので、画面左上方向に進むほど北(row増加)、画面右上方向に進むほど東(col増加)。</small>
</div>
<div class="panel">
  <button id="undoBtn">直前を取り消す</button>
  <button id="clearBtn">全消去</button>
  <button id="saveBtn">保存</button>
  <span id="status"></span>
</div>
<div id="wrap">
  <img id="img" src="/image">
  <canvas id="overlay"></canvas>
</div>
<table id="pointsTable">
  <tr><th>#</th><th>col</th><th>row</th><th>px</th><th>py</th><th></th></tr>
</table>

<script>
const cols = {cols};
const rows = {rows};
const img = document.getElementById('img');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
let points = [];
let scale = 1;

fetch('/load').then(r => r.json()).then(d => {{
  if (d.points && d.points.length) {{
    points = d.points;
    redraw(); renderTable();
    document.getElementById('status').textContent = `前回保存分を読み込みました (${{points.length}}点)`;
  }}
}});

function sizeCanvas() {{
  canvas.width = img.clientWidth;
  canvas.height = img.clientHeight;
  scale = img.naturalWidth / img.clientWidth;
  redraw();
}}
img.addEventListener('load', sizeCanvas);
window.addEventListener('resize', sizeCanvas);
if (img.complete) sizeCanvas();

function redraw() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = '16px sans-serif';
  points.forEach(p => {{
    const dx = p.px / scale;
    const dy = p.py / scale;
    ctx.beginPath();
    ctx.arc(dx, dy, 6, 0, 2 * Math.PI);
    ctx.fillStyle = 'red';
    ctx.fill();
    ctx.strokeStyle = 'yellow';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.fillStyle = 'yellow';
    ctx.fillText(`(${{p.col}},${{p.row}})`, dx + 8, dy - 8);
  }});
}}

function renderTable() {{
  const table = document.getElementById('pointsTable');
  table.innerHTML = '<tr><th>#</th><th>col</th><th>row</th><th>px</th><th>py</th><th></th></tr>';
  points.forEach((p, i) => {{
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${{i+1}}</td><td>${{p.col}}</td><td>${{p.row}}</td>` +
      `<td>${{p.px}}</td><td>${{p.py}}</td>` +
      `<td><button data-i="${{i}}" class="delBtn">削除</button></td>`;
    table.appendChild(tr);
  }});
  document.querySelectorAll('.delBtn').forEach(b => {{
    b.addEventListener('click', () => {{
      points.splice(parseInt(b.dataset.i), 1);
      redraw(); renderTable();
    }});
  }});
}}

canvas.addEventListener('click', (ev) => {{
  const rect = canvas.getBoundingClientRect();
  const dx = ev.clientX - rect.left;
  const dy = ev.clientY - rect.top;
  const col = parseInt(document.getElementById('col').value);
  const row = parseInt(document.getElementById('row').value);
  if (isNaN(col) || isNaN(row) || col < 0 || col > cols || row < 0 || row > rows) {{
    alert(`col は 0〜${{cols}}, row は 0〜${{rows}} で入力してください`);
    return;
  }}
  points.push({{
    px: Math.round(dx * scale),
    py: Math.round(dy * scale),
    col: col,
    row: row,
  }});
  redraw(); renderTable();
}});

document.getElementById('undoBtn').addEventListener('click', () => {{
  points.pop(); redraw(); renderTable();
}});
document.getElementById('clearBtn').addEventListener('click', () => {{
  points = []; redraw(); renderTable();
}});
document.getElementById('saveBtn').addEventListener('click', () => {{
  fetch('/save', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{points: points}})
  }}).then(r => r.json()).then(d => {{
    document.getElementById('status').textContent =
      d.ok ? `保存しました (${{d.count}}点) -> ${{d.path}}` : ('エラー: ' + d.error);
  }});
}});
</script>
</body>
</html>
"""


@app.route("/image")
def image():
    return send_file(STATE["image_path"])


@app.route("/load")
def load():
    out_path = STATE["output_path"]
    if not out_path.exists():
        return jsonify(points=[])
    try:
        data = json.loads(out_path.read_text())
    except Exception:
        return jsonify(points=[])
    if data.get("image") != str(STATE["image_path"]):
        return jsonify(points=[])
    return jsonify(points=data.get("points", []))


@app.route("/save", methods=["POST"])
def save():
    data = request.get_json()
    points = data.get("points", [])
    cols, rows = STATE["cols"], STATE["rows"]

    if len(points) < 4:
        return jsonify(ok=False, error="点が少なすぎます(最低4点必要)")

    for p in points:
        if not (0 <= p["col"] <= cols) or not (0 <= p["row"] <= rows):
            return jsonify(ok=False, error=f"範囲外の点があります: {p}")

    out = {
        "image": str(STATE["image_path"]),
        "maze_cols": cols,
        "maze_rows": rows,
        "reference_plane_height_mm": STATE["plane_height_mm"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "points": points,
    }
    out_path = STATE["output_path"]
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    return jsonify(ok=True, count=len(points), path=str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="対象のマゼ撮影画像パス")
    ap.add_argument("--cols", type=int, default=8, help="東西方向のマス数")
    ap.add_argument("--rows", type=int, default=8, help="南北方向のマス数")
    ap.add_argument("--output", default=str(Path(__file__).parent / "reference_points.json"))
    ap.add_argument("--port", type=int, default=5002)
    ap.add_argument("--plane-height-mm", type=float, default=0,
                     help="基準点を取る平面の高さ[mm](床=0、壁上面=壁の高さ)")
    args = ap.parse_args()

    STATE["image_path"] = Path(args.image) if args.image else find_default_image()
    STATE["cols"] = args.cols
    STATE["rows"] = args.rows
    STATE["output_path"] = Path(args.output)
    STATE["plane_height_mm"] = args.plane_height_mm

    print(f"対象画像: {STATE['image_path']}")
    print(f"迷路サイズ: {args.cols} x {args.rows}")
    print(f"基準平面の高さ: {args.plane_height_mm}mm")
    print(f"出力先: {STATE['output_path']}")

    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
