"""
チェッカーボードのキャリブレーション画像を撮影するためのブラウザ操作ツール。

Raspberry Pi にディスプレイをつながずに使う前提で、ライブプレビューと撮影ボタンを
ブラウザ (同一LAN上のPC/スマホ) から操作できるようにする。

使い方:
    venv の python で本スクリプトを起動し、ブラウザで http://<Piのアドレス>:5001/ を開く。
    チェッカーボードを画角の色々な位置・角度・距離に動かしながら「撮影」を押す。
    20枚前後、画面の端や斜めのアングルを含めて集めるのが望ましい。

撮影解像度は 2304x1296 (フル解像度 4608x2592 の縦横ちょうど1/2、同一アスペクト比)。
フル解像度で毎回プレビューすると重いため、この解像度で撮って calibrate_camera.py で
intrinsics を求め、後でフル解像度用に camera_matrix を2倍スケールして使う。
"""

import io
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, send_file
from picamera2 import Picamera2

IMAGES_DIR = Path(__file__).parent / "images"
IMAGES_DIR.mkdir(exist_ok=True)
CAPTURE_SIZE = (2304, 1296)

app = Flask(__name__)
camera_lock = threading.Lock()

picam2 = Picamera2()
picam2.configure(picam2.create_still_configuration(main={"size": CAPTURE_SIZE, "format": "BGR888"}))
picam2.start()
time.sleep(1)


def next_index() -> int:
    existing = sorted(IMAGES_DIR.glob("img_*.jpg"))
    if not existing:
        return 1
    last = int(existing[-1].stem.split("_")[1])
    return last + 1


@app.route("/")
def index():
    return """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Calibration Capture</title>
<style>
  body { font-family: sans-serif; background:#222; color:#eee; text-align:center; }
  img { max-width: 95vw; border: 2px solid #555; }
  button { font-size: 1.4em; padding: 0.4em 1.2em; margin: 0.6em; }
  #count { font-size: 1.2em; }
</style>
</head>
<body>
  <h2>チェッカーボード撮影</h2>
  <div id="count">枚数: 読み込み中...</div>
  <div><img id="preview" src="/snapshot"></div>
  <button id="capBtn">撮影</button>
  <script>
    const img = document.getElementById('preview');
    const countDiv = document.getElementById('count');

    function refreshPreview() {
      img.src = '/snapshot?t=' + Date.now();
    }
    setInterval(refreshPreview, 700);

    function refreshCount() {
      fetch('/count').then(r => r.json()).then(d => {
        countDiv.textContent = '枚数: ' + d.count;
      });
    }
    refreshCount();

    document.getElementById('capBtn').addEventListener('click', () => {
      fetch('/capture', {method: 'POST'}).then(r => r.json()).then(d => {
        countDiv.textContent = '枚数: ' + d.count + '  (直近: ' + d.filename + ')';
      });
    });
  </script>
</body>
</html>
"""


@app.route("/snapshot")
def snapshot():
    with camera_lock:
        frame = picam2.capture_array()
    preview = cv2.resize(frame, (1152, 648))
    ok, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return Response(buf.tobytes(), mimetype="image/jpeg")


@app.route("/capture", methods=["POST"])
def capture():
    with camera_lock:
        frame = picam2.capture_array()
        idx = next_index()
        filename = f"img_{idx:03d}.jpg"
        cv2.imwrite(str(IMAGES_DIR / filename), frame)
    count = len(list(IMAGES_DIR.glob("img_*.jpg")))
    return jsonify(filename=filename, count=count)


@app.route("/count")
def count():
    return jsonify(count=len(list(IMAGES_DIR.glob("img_*.jpg"))))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, threaded=True)
