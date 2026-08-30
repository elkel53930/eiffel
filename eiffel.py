"""
装置の開始地点スクリプト。実行するとHTMLサーバが立ち上がり、ブラウザ(同一LAN上のPC/スマホ)から
操作できる。

流れ:
  1. 起動直後、キャリブレーション(壁上面の基準点取り直し -> ホモグラフィ再計算)を実行するか
     ブラウザ上で確認される。
  2. 「実行する」を選ぶと、撮影 -> 基準点クリック -> 保存、の流れでキャリブレーションを行う。
     「スキップ」を選ぶと、既存の maze_calib/homography.yaml をそのまま使う。
  3. キャリブレーション完了後(またはスキップ後)、設定したFPSで撮影を繰り返し、迷路の壁配置と
     ボール位置を更新し続ける。最新のプレビュー画像をブラウザでリアルタイムに確認できる。

前提: maze_calib/camera_intrinsics.yaml (カメラ内部パラメータ) が事前に用意されていること。
      (maze_calib/calibrate_camera.py で一度だけ実施する、ハードウェア固有のキャリブレーション)

使い方:
    python eiffel.py [--config eiffel.yaml]

ポート番号・迷路サイズ・キャリブレーションの基準点といった起動時の設定は、すべて
設定ファイル(既定では同じディレクトリの eiffel.yaml)で指定する。
"""

import argparse
import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from flask import Flask, jsonify, request, Response, redirect

import maze_scan

CALIB_DIR = maze_scan.CALIB_DIR
INTRINSICS_PATH = CALIB_DIR / "camera_intrinsics.yaml"
HOMOGRAPHY_PATH = CALIB_DIR / "homography.yaml"
REFERENCE_POINTS_PATH = CALIB_DIR / "reference_points.json"
CALIB_IMAGE_PATH = CALIB_DIR / "undistorted" / "eiffel_calib.jpg"

DEFAULT_CONFIG_PATH = Path(__file__).parent / "eiffel.yaml"

# 設定ファイルに書かれなかった項目に使う既定値。load_config() がこの上に
# 設定ファイルの内容を重ねる(セクション単位ではなくキー単位でマージする)。
DEFAULT_CONFIG = {
    "server": {"host": "0.0.0.0", "port": 5000},
    "maze": {"cols": 8, "rows": 8},
    "scan": {"fps": 5},
    "calibration": {
        "plane_height_mm": 50,  # 壁上面平面(壁の高さ)で基準点を取る
        # カメラ直下の(0,0)角は写らないため除外し、カメラから見えやすい
        # 近傍(南西寄り)の交点だけを使う。
        "points": [[0, 2], [0, 4], [2, 0], [2, 2], [2, 4], [4, 0], [4, 2], [4, 4]],
    },
}

# 実際に使う設定。main() が load_config() の結果で置き換える。
CONFIG = DEFAULT_CONFIG


class ConfigError(Exception):
    """設定ファイルの内容が不正なときに送出する。"""


def _require_int(value, name, minimum=None, maximum=None):
    # bool は int のサブクラスなので、true/false を数値として通してしまわないよう弾く。
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} は整数で指定してください: {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} は {minimum} 以上で指定してください: {value}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} は {maximum} 以下で指定してください: {value}")
    return value


def _require_number(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} は数値で指定してください: {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} は {minimum} 以上で指定してください: {value}")
    return value


def _validate_points(points, cols, rows):
    """
    キャリブレーションの基準点を検証し、[[col, row], ...] に正規化して返す。
    基準点はマスの角(格子の交点)なので、値の範囲はマス数と同じではなく 0〜cols / 0〜rows。
    """
    if not isinstance(points, list) or not points:
        raise ConfigError("calibration.points は1点以上のリストで指定してください")
    # ホモグラフィ(cv2.findHomography)の計算には最低4点必要。
    if len(points) < 4:
        raise ConfigError(f"calibration.points は4点以上必要です(現在 {len(points)} 点)")

    normalized = []
    for i, p in enumerate(points):
        where = f"calibration.points[{i}]"
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ConfigError(f"{where} は [col, row] の2要素で指定してください: {p!r}")
        col = _require_int(p[0], f"{where} の col", minimum=0, maximum=cols)
        row = _require_int(p[1], f"{where} の row", minimum=0, maximum=rows)
        normalized.append([col, row])

    duplicates = {tuple(p) for p in normalized if normalized.count(p) > 1}
    if duplicates:
        dup_text = ", ".join(f"({c}, {r})" for c, r in sorted(duplicates))
        raise ConfigError(f"calibration.points に重複した点があります: {dup_text}")

    # 全点が同一直線上にあるとホモグラフィが求まらない。撮影・クリックまで進んでから
    # 失敗すると手戻りが大きいので、起動時に弾いておく。
    xs = {c for c, _ in normalized}
    ys = {r for _, r in normalized}
    if len(xs) < 2 or len(ys) < 2:
        raise ConfigError("calibration.points が一直線に並んでいます。"
                          "同一直線上にない点を4点以上指定してください")
    return normalized


def load_config(path):
    """設定ファイルを読んで既定値にマージし、検証済みの設定dictを返す。"""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"設定ファイルが見つかりません: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"設定ファイルのYAMLを解析できません: {path}\n{e}") from e
    # 中身が空のファイルは safe_load が None を返す。全項目を既定値で補う。
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"設定ファイルのトップレベルはマッピングである必要があります: {path}")

    config = {}
    for section, defaults in DEFAULT_CONFIG.items():
        given = loaded.get(section, {})
        if given is None:
            given = {}
        if not isinstance(given, dict):
            raise ConfigError(f"{section} はマッピングである必要があります: {given!r}")
        unknown = set(given) - set(defaults)
        if unknown:
            raise ConfigError(f"{section} に未知のキーがあります: {', '.join(sorted(unknown))}")
        config[section] = {**defaults, **given}

    unknown_sections = set(loaded) - set(DEFAULT_CONFIG)
    if unknown_sections:
        raise ConfigError(f"未知のセクションがあります: {', '.join(sorted(unknown_sections))}")

    host = config["server"]["host"]
    if not isinstance(host, str) or not host:
        raise ConfigError(f"server.host は文字列で指定してください: {host!r}")
    _require_int(config["server"]["port"], "server.port", minimum=1, maximum=65535)
    cols = _require_int(config["maze"]["cols"], "maze.cols", minimum=1)
    rows = _require_int(config["maze"]["rows"], "maze.rows", minimum=1)
    _require_number(config["scan"]["fps"], "scan.fps", minimum=0.1)
    _require_number(config["calibration"]["plane_height_mm"],
                    "calibration.plane_height_mm", minimum=0)
    config["calibration"]["points"] = _validate_points(
        config["calibration"]["points"], cols, rows)
    return config


def _scan_interval_sec():
    return 1.0 / CONFIG["scan"]["fps"]


app = Flask(__name__)

STATE_LOCK = threading.Lock()
STATE = {
    "mode": "ask",  # ask -> calibrate -> scanning
    "cols": 8,
    "rows": 8,
    "calib_jpeg": None,       # ブラウザ表示用(基準点クリック対象の歪み補正済み画像)
    "latest_preview_jpeg": None,
    "latest_result": None,    # detect_maze()の結果(preview_imageを除いたもの)
    "latest_balls": [],
    "last_update": None,
    "last_error": None,
}


def _jpeg_bytes(img):
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("JPEGエンコードに失敗しました")
    return buf.tobytes()


def _scan_loop():
    # カメラは1回だけ起動して使い回す(毎フレーム開き直すとAE/AWB待ちの1秒がフレームごとに
    # かかってしまう上、以前は close() 忘れでカメラ状態が壊れる不具合もあった)。
    picam2 = maze_scan.open_camera()
    interval_sec = _scan_interval_sec()
    try:
        while True:
            with STATE_LOCK:
                if STATE["mode"] != "scanning":
                    return
            t0 = time.monotonic()
            try:
                img = picam2.capture_array()
                # 壁検出とボール検出は独立したロジックだが、俯瞰変換(remap)は同じものを
                # 使い回せるので1回だけ計算する。
                warped_data = maze_scan.warp_image(img, INTRINSICS_PATH, HOMOGRAPHY_PATH)
                balls = maze_scan.detect_balls(img, calib_path=INTRINSICS_PATH,
                                                homography_path=HOMOGRAPHY_PATH,
                                                warped_data=warped_data)
                result = maze_scan.detect_maze(
                    img, calib_path=INTRINSICS_PATH, homography_path=HOMOGRAPHY_PATH,
                    output_json=None, output_preview=None, return_preview=True, balls=balls,
                    warped_data=warped_data, verbose=False)
                preview_jpeg = _jpeg_bytes(result.pop("preview_image"))
                with STATE_LOCK:
                    STATE["latest_result"] = result
                    STATE["latest_balls"] = balls
                    STATE["latest_preview_jpeg"] = preview_jpeg
                    STATE["last_update"] = datetime.now().isoformat(timespec="seconds")
                    STATE["last_error"] = None
            except Exception as e:
                with STATE_LOCK:
                    STATE["last_error"] = str(e)
            elapsed = time.monotonic() - t0
            time.sleep(max(0.0, interval_sec - elapsed))
    finally:
        picam2.close()


def _start_scanning():
    STATE["mode"] = "scanning"
    threading.Thread(target=_scan_loop, daemon=True).start()


def _page(body):
    return f"""
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>eiffel - 迷路スキャナ</title>
<style>
  body {{ font-family: sans-serif; background:#222; color:#eee; }}
  button {{ font-size: 1.1em; padding: 0.5em 1.2em; margin-right: 0.5em; }}
  a.button {{ display:inline-block; font-size: 1.1em; padding: 0.5em 1.2em; margin-right: 0.5em;
              background:#444; color:#eee; text-decoration:none; border-radius:4px; }}
  #wrap {{ position: relative; display: inline-block; }}
  #img {{ max-width: 90vw; display: block; }}
  #overlay {{ position: absolute; left: 0; top: 0; }}
  .panel {{ margin: 0.8em 0; }}
  input[type=number] {{ width: 4em; font-size: 1.1em; }}
  table {{ border-collapse: collapse; margin-top: 0.5em; }}
  td, th {{ border: 1px solid #555; padding: 0.2em 0.6em; }}
  pre {{ background:#111; padding: 0.6em; }}
</style>
</head>
<body>
<h2>eiffel - 迷路スキャナ</h2>
{body}
</body>
</html>
"""


@app.route("/")
def index():
    with STATE_LOCK:
        mode = STATE["mode"]

    if not INTRINSICS_PATH.exists():
        return _page(f"<p style='color:#f88'>カメラ内部パラメータが見つかりません: "
                      f"{INTRINSICS_PATH}<br>先に maze_calib/calibrate_camera.py "
                      f"でカメラキャリブレーションを実施してください。</p>")

    if mode == "ask":
        skip_disabled = "" if HOMOGRAPHY_PATH.exists() else "disabled"
        skip_note = "" if HOMOGRAPHY_PATH.exists() else \
            "<br><small style='color:#f88'>既存のホモグラフィがないためスキップできません。</small>"
        return _page(f"""
<div class="panel">
  <p>キャリブレーション(壁上面の基準点取り直し)を実行しますか？</p>
  <form method="post" action="/calibration/start" style="display:inline">
    <button type="submit">実行する</button>
  </form>
  <form method="post" action="/calibration/skip" style="display:inline">
    <button type="submit" {skip_disabled}>スキップして開始</button>
  </form>
  {skip_note}
</div>
""")

    if mode == "calibrate":
        seq_json = json.dumps(CONFIG["calibration"]["points"])
        plane_height_mm = CONFIG["calibration"]["plane_height_mm"]
        return _page(f"""
<div class="panel" style="color:#ff8; font-weight:bold;">
  壁上面(床から{plane_height_mm}mmの平面)の交点を、下に表示される順番通りにクリックしてください。
  柱の頂部の角を狙う。原点(0,0)はカメラ直下(南西/スタート隅)。カメラは北東を向いているので、
  画面左上方向に進むほど北(row増加)、画面右上方向に進むほど東(col増加)。
</div>
<div class="panel">
  <span id="target" style="font-size:1.3em; font-weight:bold;"></span>
</div>
<div class="panel">
  <button id="undoBtn">直前を取り消す</button>
  <button id="clearBtn">全消去</button>
  <button id="saveBtn" disabled>保存して開始</button>
  <span id="status"></span>
</div>
<div id="wrap">
  <img id="img" src="/calibration/image">
  <canvas id="overlay"></canvas>
</div>
<table id="pointsTable">
  <tr><th>#</th><th>col</th><th>row</th><th>px</th><th>py</th></tr>
</table>
<script>
const sequence = {seq_json};
const img = document.getElementById('img');
const canvas = document.getElementById('overlay');
const ctx = canvas.getContext('2d');
let points = [];
let scale = 1;

function sizeCanvas() {{
  canvas.width = img.clientWidth;
  canvas.height = img.clientHeight;
  scale = img.naturalWidth / img.clientWidth;
  redraw();
}}
img.addEventListener('load', sizeCanvas);
window.addEventListener('resize', sizeCanvas);
if (img.complete) sizeCanvas();

function updateTarget() {{
  const targetEl = document.getElementById('target');
  const saveBtn = document.getElementById('saveBtn');
  if (points.length < sequence.length) {{
    const [c, r] = sequence[points.length];
    targetEl.textContent = `次にクリック: (col=${{c}}, row=${{r}})  [${{points.length + 1}}/${{sequence.length}}]`;
    saveBtn.disabled = true;
  }} else {{
    targetEl.textContent = `全ての点をクリックしました (${{sequence.length}}/${{sequence.length}})`;
    saveBtn.disabled = false;
  }}
}}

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
  table.innerHTML = '<tr><th>#</th><th>col</th><th>row</th><th>px</th><th>py</th></tr>';
  points.forEach((p, i) => {{
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${{i+1}}</td><td>${{p.col}}</td><td>${{p.row}}</td>` +
      `<td>${{p.px}}</td><td>${{p.py}}</td>`;
    table.appendChild(tr);
  }});
}}

canvas.addEventListener('click', (ev) => {{
  if (points.length >= sequence.length) return;
  const rect = canvas.getBoundingClientRect();
  const dx = ev.clientX - rect.left;
  const dy = ev.clientY - rect.top;
  const [col, row] = sequence[points.length];
  points.push({{ px: Math.round(dx * scale), py: Math.round(dy * scale), col: col, row: row }});
  redraw(); renderTable(); updateTarget();
}});

document.getElementById('undoBtn').addEventListener('click', () => {{
  points.pop(); redraw(); renderTable(); updateTarget();
}});
document.getElementById('clearBtn').addEventListener('click', () => {{
  points = []; redraw(); renderTable(); updateTarget();
}});
document.getElementById('saveBtn').addEventListener('click', () => {{
  fetch('/calibration/save', {{
    method: 'POST',
    headers: {{'Content-Type': 'application/json'}},
    body: JSON.stringify({{points: points}})
  }}).then(r => r.json()).then(d => {{
    if (d.ok) {{ window.location.href = '/'; }}
    else {{ document.getElementById('status').textContent = 'エラー: ' + d.error; }}
  }});
}});
updateTarget();
</script>
""")

    # mode == "scanning"
    return _page(f"""
<div class="panel">
  <img id="preview" src="/preview.jpg" style="max-width:90vw;">
</div>
<script>
const preview = document.getElementById('preview');
function refresh() {{
  preview.src = '/preview.jpg?t=' + Date.now();
}}
setInterval(refresh, {int(_scan_interval_sec() * 1000)});
refresh();
</script>
""")


@app.route("/calibration/start", methods=["POST"])
def calibration_start():
    img = maze_scan.capture_photo()
    undistorted = maze_scan._undistort(img, INTRINSICS_PATH)
    CALIB_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(CALIB_IMAGE_PATH), undistorted)
    with STATE_LOCK:
        STATE["calib_jpeg"] = _jpeg_bytes(undistorted)
        STATE["mode"] = "calibrate"
    return redirect("/")


@app.route("/calibration/skip", methods=["POST"])
def calibration_skip():
    if not HOMOGRAPHY_PATH.exists():
        return redirect("/")
    with STATE_LOCK:
        _start_scanning()
    return redirect("/")


@app.route("/calibration/image")
def calibration_image():
    with STATE_LOCK:
        data = STATE["calib_jpeg"]
    if data is None:
        return Response(status=404)
    return Response(data, mimetype="image/jpeg")


@app.route("/calibration/save", methods=["POST"])
def calibration_save():
    data = request.get_json()
    points = data.get("points", [])
    cols, rows = STATE["cols"], STATE["rows"]
    expected_points = CONFIG["calibration"]["points"]
    plane_height_mm = CONFIG["calibration"]["plane_height_mm"]

    if len(points) != len(expected_points):
        return jsonify(ok=False, error=f"点の数が正しくありません({len(points)}/{len(expected_points)})")
    for p, (c, r) in zip(points, expected_points):
        if p["col"] != c or p["row"] != r:
            return jsonify(ok=False, error=f"点の順序が想定と異なります: {p}")

    REFERENCE_POINTS_PATH.write_text(json.dumps({
        "image": str(CALIB_IMAGE_PATH),
        "maze_cols": cols,
        "maze_rows": rows,
        "reference_plane_height_mm": plane_height_mm,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "points": points,
    }, ensure_ascii=False, indent=2))

    grid_pts = np.array([[p["col"], p["row"]] for p in points], dtype=np.float64)
    px_pts = np.array([[p["px"], p["py"]] for p in points], dtype=np.float64)
    H_px_to_grid, _ = cv2.findHomography(px_pts, grid_pts, method=0)
    if H_px_to_grid is None:
        return jsonify(ok=False, error="ホモグラフィの計算に失敗しました。基準点を見直してください。")
    H_grid_to_px = np.linalg.inv(H_px_to_grid)
    proj = cv2.perspectiveTransform(px_pts.reshape(-1, 1, 2), H_px_to_grid).reshape(-1, 2)
    errs = np.linalg.norm(proj - grid_pts, axis=1)

    fs = cv2.FileStorage(str(HOMOGRAPHY_PATH), cv2.FILE_STORAGE_WRITE)
    fs.write("H_pixel_to_grid", H_px_to_grid)
    fs.write("H_grid_to_pixel", H_grid_to_px)
    fs.write("maze_cols", cols)
    fs.write("maze_rows", rows)
    fs.write("reference_plane_height_mm", plane_height_mm)
    fs.write("source_image", str(CALIB_IMAGE_PATH))
    fs.write("mean_reproj_error_grid_units", float(errs.mean()))
    fs.write("max_reproj_error_grid_units", float(errs.max()))
    fs.release()

    with STATE_LOCK:
        _start_scanning()
    return jsonify(ok=True)


@app.route("/preview.jpg")
def preview_jpg():
    with STATE_LOCK:
        data = STATE["latest_preview_jpeg"]
    if data is None:
        return Response(status=404)
    return Response(data, mimetype="image/jpeg")


@app.route("/status.json")
def status_json():
    with STATE_LOCK:
        result = STATE["latest_result"]
        balls = STATE["latest_balls"]
        last_update = STATE["last_update"]
        last_error = STATE["last_error"]
    if result is None:
        return jsonify(ready=False, last_error=last_error)
    return jsonify(ready=True, last_update=last_update, last_error=last_error,
                    maze_cols=result["maze_cols"], maze_rows=result["maze_rows"],
                    threshold=result["threshold"], balls=balls, cells=result["cells"])


def main():
    global CONFIG

    ap = argparse.ArgumentParser(
        description="迷路スキャナのWebサーバ。設定はすべて設定ファイルで指定する。")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                    help=f"設定ファイルのパス (既定: {DEFAULT_CONFIG_PATH})")
    args = ap.parse_args()

    try:
        CONFIG = load_config(args.config)
    except ConfigError as e:
        # 設定の誤りはサーバを立ち上げる前に、原因が分かる形で止める。
        ap.exit(2, f"設定エラー: {e}\n")

    cols, rows = CONFIG["maze"]["cols"], CONFIG["maze"]["rows"]
    host, port = CONFIG["server"]["host"], CONFIG["server"]["port"]
    STATE["cols"] = cols
    STATE["rows"] = rows

    print(f"設定ファイル: {args.config}")
    print(f"迷路サイズ: {cols} x {rows}")
    print(f"スキャン: {CONFIG['scan']['fps']} FPS  "
          f"基準点: {len(CONFIG['calibration']['points'])}点 "
          f"(高さ {CONFIG['calibration']['plane_height_mm']}mm)")
    print(f"http://<このRaspberry Piのアドレス>:{port}/ をブラウザで開いてください。")
    # スキャン中はブラウザがプレビュー画像を待機なしで連続取得するため、リクエストごとの
    # アクセスログが大量に出て高速化の妨げになる。アクセスログだけ抑制する。
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    app.run(host=host, port=port, threaded=True)


if __name__ == "__main__":
    main()
