"""
OpenAI API(vision)によるキャリブレーション基準点の自動推定。

歪み補正済みの画像と基準点リスト(calibration.points)を渡し、各基準点の画素座標を推定させる。
結果はあくまで推定であり、保存前に人間がマーカーを確認する前提(このモジュールは何も保存しない)。

    estimate_points(...) : 推定結果 [{col, row, px, py}, ...] を基準点と同じ順序で返す。

APIキーは環境変数 OPENAI_API_KEY、モデルは OPENAI_MODEL(既定 gpt-4o-mini)で指定する。
標準ライブラリとOpenCVだけで動く(openaiパッケージは不要)。
"""

import base64
import http.client
import json
import math
import os
import urllib.error
import urllib.request

import cv2

DEFAULT_MODEL = "gpt-4o-mini"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
TIMEOUT_SEC = 60

# 大きな画像はAPI側で縮小され、モデルが答える座標がどの縮尺のものか分からなくなる。
# API側で縮小されない大きさにこちらで縮小して送り、返ってきた座標を元の縮尺に戻す。
MAX_LONG_SIDE = 2048
MAX_SHORT_SIDE = 768


class AutoCalibError(Exception):
    """自動推定に失敗したときに送出する。メッセージはそのままブラウザに表示してよい。"""


def api_key():
    return os.environ.get("OPENAI_API_KEY", "").strip()


def model_name():
    return os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL


def _http_post(url, headers, body):
    """POSTして (status, 応答バイト列) を返す。テストではこの関数を差し替える。"""
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _shrink(img):
    h, w = img.shape[:2]
    ratio = min(1.0, MAX_LONG_SIDE / max(w, h), MAX_SHORT_SIDE / min(w, h))
    if ratio == 1.0:
        return img
    size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _build_prompt(points, width, height, plane_height_mm, mirrored):
    # カメラは迷路の隅から対角方向を向いている。1号機(南西隅)では南壁が画面右上へ、
    # 2号機(南東隅、mirrored)では南壁が画面左上へ伸びるため、軸の向きが左右逆になる。
    col_dir, row_dir = ("左上", "右上") if mirrored else ("右上", "左上")
    want = ", ".join(f"[{c},{r}]" for c, r in points)
    return (
        f"この画像(幅{width}px、高さ{height}px)は、格子状の迷路を隅の上方から対角方向に"
        "見下ろして撮影したものです。白い壁の上面には赤いテープが貼られています。\n"
        "格子点(col,row)はマスの角、つまり柱の位置です。原点(0,0)はカメラ直下の手前の隅で、"
        "画面の下端付近か画面外にあります。\n"
        f"- colは、手前の隅から画面{col_dir}方向へ伸びる外周壁(row=0)に沿って増えます。\n"
        f"- rowは、手前の隅から画面{row_dir}方向へ伸びる外周壁(col=0)に沿って増えます。\n"
        "- 隣り合う格子点の間隔は1マスで、遠くほど狭く写ります。壁がない格子点もあるので、"
        "外周壁の継ぎ目を数えて位置を求めてください。\n"
        f"次の格子点の、壁上面(床から{plane_height_mm}mmの高さ)での画素座標を推定してください: "
        f"{want}\n"
        "すべての点について、次の形式のJSONだけを返してください(説明文は不要):\n"
        '{"points":[{"col":0,"row":4,"px":123.4,"py":56.7}]}\n'
        "pxは画像左端から、pyは画像上端からのピクセル数です。"
    )


def _response_text(resp):
    """chat completionsの応答から本文を取り出す。"""
    try:
        content = json.loads(resp)["choices"][0]["message"].get("content")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
        raise AutoCalibError("OpenAI APIの応答を解釈できません") from e
    if isinstance(content, list):
        content = "".join(b.get("text") or "" for b in content if isinstance(b, dict))
    if not isinstance(content, str) or not content:
        raise AutoCalibError("OpenAIが推定結果を返しませんでした")
    return content


def _parse_points(text, points, width, height):
    """本文のJSONを検証し、送信画像の縮尺での {(col, row): (px, py)} を返す。"""
    start, end = text.find("{"), text.rfind("}")
    try:
        found = {}
        for p in json.loads(text[start:end + 1])["points"]:
            key = (int(p["col"]), int(p["row"]))
            if key in found:
                raise AutoCalibError(f"推定結果に重複した点があります: {key}")
            found[key] = (float(p["px"]), float(p["py"]))
    except (ValueError, KeyError, TypeError, OverflowError) as e:
        raise AutoCalibError("OpenAIの応答から基準点を読み取れません") from e

    missing = [f"({c}, {r})" for c, r in points if (c, r) not in found]
    if missing:
        raise AutoCalibError(f"推定できなかった基準点があります: {', '.join(missing)}")
    for c, r in points:
        px, py = found[(c, r)]
        if not (math.isfinite(px) and math.isfinite(py)
                and 0 <= px <= width and 0 <= py <= height):
            raise AutoCalibError(f"基準点({c}, {r})の推定座標が画像の範囲外です")
    return found


def _check_status(status, resp):
    if status == 200:
        return
    if status == 401:
        # 応答本文にはキーの一部が含まれるため、ブラウザには出さない。
        raise AutoCalibError("OpenAI APIの認証に失敗しました。OPENAI_API_KEYを確認してください")
    try:
        detail = str(json.loads(resp)["error"]["message"])[:300]
    except (ValueError, KeyError, TypeError):
        detail = "詳細不明"
    raise AutoCalibError(f"OpenAI APIエラー (HTTP {status}): {detail}")


def estimate_points(img, points, plane_height_mm, mirrored=False):
    """
    img(歪み補正済みのBGR ndarray)に写る基準点の画素座標を推定する。
    mirrored: 2号機のように東西反転で設置されたユニットなら True。
    戻り値: [{col, row, px, py}, ...] (pointsと同じ順序、imgの縮尺)。失敗時は AutoCalibError。
    """
    key = api_key()
    if not key:
        raise AutoCalibError("環境変数 OPENAI_API_KEY が設定されていません")

    small = _shrink(img)
    h, w = small.shape[:2]
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise AutoCalibError("画像のJPEGエンコードに失敗しました")
    image_url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    body = json.dumps({
        "model": model_name(),
        "messages": [{"role": "user", "content": [
            {"type": "text",
             "text": _build_prompt(points, w, h, plane_height_mm, mirrored)},
            {"type": "image_url", "image_url": {"url": image_url, "detail": "high"}},
        ]}],
    }).encode("utf-8")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    try:
        status, resp = _http_post(OPENAI_URL, headers, body)
    except (OSError, http.client.HTTPException) as e:  # URLError・タイムアウトを含む
        raise AutoCalibError(f"OpenAI APIに接続できません: {e}") from e
    _check_status(status, resp)

    found = _parse_points(_response_text(resp), points, w, h)
    sx, sy = img.shape[1] / w, img.shape[0] / h
    return [{"col": c, "row": r,
             "px": round(found[(c, r)][0] * sx), "py": round(found[(c, r)][1] * sy)}
            for c, r in points]
