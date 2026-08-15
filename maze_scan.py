"""
迷路をカメラで撮影し、壁の有無を検出する。

capture_photo()  : カメラで迷路をフル解像度で撮影する
detect_maze()    : 撮影画像から、各セルの4辺(N/E/S/W)の壁有無を検出する
                    (歪み補正 -> 壁上面平面のホモグラフィで俯瞰変換 -> 赤みスコアで判定)

前提: 事前にキャリブレーションが完了していること
  (maze_calib/camera_intrinsics.yaml, maze_calib/homography.yaml)。
  キャリブレーション手順: maze_calib/generate_checkerboard_pdf.py ->
  maze_calib/capture_calib_images.py -> maze_calib/calibrate_camera.py ->
  maze_calib/reference_point_picker.py -> maze_calib/compute_homography.py

使い方:
    python maze_scan.py [--preview] [--save-photo PATH] [--image PATH]
出力:
    maze_calib/walls.json                検出結果
    maze_calib/walls_preview.jpg         検出結果の可視化(--preview指定時のみ)
    ターミナルにASCIIアートの迷路
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

CALIB_DIR = Path(__file__).parent / "maze_calib"


def capture_photo(save_path=None):
    """
    カメラで迷路をフル解像度で撮影し、画像(BGR ndarray)を返す。
    save_pathを指定した場合はファイルにも保存する(省略時はファイルに触れない)。
    """
    from picamera2 import Picamera2

    picam2 = Picamera2()
    # picamera2の "RGB888" は紛らわしいが、実際にはOpenCV(BGR)互換のチャンネル順で返ってくる。
    # "BGR888" を指定すると逆にR/Bが入れ替わった配列になるので注意。
    picam2.configure(picam2.create_still_configuration(main={"format": "RGB888"}))
    picam2.start()
    time.sleep(1)  # AE/AWBが安定するまで待つ
    img = picam2.capture_array()
    picam2.stop()

    if save_path is not None:
        cv2.imwrite(str(save_path), img)
    return img


def detect_maze(image,
                 calib_path=CALIB_DIR / "camera_intrinsics.yaml",
                 homography_path=CALIB_DIR / "homography.yaml",
                 output_json=CALIB_DIR / "walls.json",
                 output_preview=CALIB_DIR / "walls_preview.jpg",
                 scale_px_per_cell=150, margin_cells=0.3,
                 band_frac=0.3, band_thickness_px=24, percentile=80,
                 threshold=None):
    """
    迷路画像から壁配置を検出する。imageはファイルパス(str/Path)、またはcapture_photo()が
    返すようなBGR ndarrayのどちらでもよい。

    戻り値: dict(maze_cols, maze_rows, threshold, cells=[
        {col, row, walls:{N,E,S,W}(bool), walls_valid:{N,E,S,W}(bool)}, ...])
    """
    undistorted = _undistort(image, calib_path)

    H_px_to_grid, cols, rows = _load_homography(homography_path)
    scale = scale_px_per_cell
    margin = margin_cells
    canvas_w = int((cols + 2 * margin) * scale)
    canvas_h = int((rows + 2 * margin) * scale)
    H_grid_to_canvas = np.array([
        [scale, 0, margin * scale],
        [0, -scale, (rows + margin) * scale],
        [0, 0, 1],
    ], dtype=np.float64)
    H_px_to_canvas = H_grid_to_canvas @ H_px_to_grid

    warped = cv2.warpPerspective(undistorted, H_px_to_canvas, (canvas_w, canvas_h))
    redness = _redness_score(warped)
    # 撮影範囲外(warpPerspectiveが0で埋めた領域)の判定用。赤みスコアは開いた床でも0になるため、
    # 「赤みが0かどうか」ではなく元画像そのものが真っ黒かどうかで見る必要がある。
    coverage = warped.max(axis=2)

    def grid_to_canvas_xy(gx, gy):
        v = H_grid_to_canvas @ np.array([gx, gy, 1.0])
        return v[0] / v[2], v[1] / v[2]

    inset = (1 - band_frac) / 2.0
    half_t = band_thickness_px // 2
    edges = []  # dict(kind, col, row, roi=(x0,y0,x1,y1), intensity, valid)

    # 水平エッジ: row=r (0..rows), col区間 c..c+1 (0..cols-1)
    for r in range(rows + 1):
        for c in range(cols):
            gx0, gy = grid_to_canvas_xy(c + inset, r)
            gx1, _ = grid_to_canvas_xy(c + 1 - inset, r)
            x0, x1 = sorted([int(round(gx0)), int(round(gx1))])
            yc = int(round(gy))
            y0, y1 = max(0, yc - half_t), min(canvas_h, yc + half_t)
            roi = redness[y0:y1, max(0, x0):min(canvas_w, x1)]
            cov = coverage[y0:y1, max(0, x0):min(canvas_w, x1)]
            intensity = float(np.percentile(roi, percentile)) if roi.size else 0.0
            valid = bool(cov.size > 0 and cov.max() > 0)
            edges.append({"kind": "h", "col": c, "row": r,
                           "roi": (x0, y0, x1, y1), "intensity": intensity, "valid": valid})

    # 垂直エッジ: col=c (0..cols), row区間 r..r+1 (0..rows-1)
    for c in range(cols + 1):
        for r in range(rows):
            gx, gy0 = grid_to_canvas_xy(c, r + inset)
            _, gy1 = grid_to_canvas_xy(c, r + 1 - inset)
            y0, y1 = sorted([int(round(gy0)), int(round(gy1))])
            xc = int(round(gx))
            x0, x1 = max(0, xc - half_t), min(canvas_w, xc + half_t)
            roi = redness[max(0, y0):min(canvas_h, y1), x0:x1]
            cov = coverage[max(0, y0):min(canvas_h, y1), x0:x1]
            intensity = float(np.percentile(roi, percentile)) if roi.size else 0.0
            valid = bool(cov.size > 0 and cov.max() > 0)
            edges.append({"kind": "v", "col": c, "row": r,
                           "roi": (x0, y0, x1, y1), "intensity": intensity, "valid": valid})

    valid_edges = [e for e in edges if e["valid"]]
    invalid_edges = [e for e in edges if not e["valid"]]
    intensities = np.array([e["intensity"] for e in valid_edges])
    threshold = float(threshold if threshold is not None else _auto_threshold(intensities))
    for e in edges:
        e["wall"] = bool(e["valid"] and e["intensity"] > threshold)

    print(f"エッジ数: {len(edges)}  しきい値: {threshold:.1f} "
          f"(赤みスコア範囲 {intensities.min():.1f}〜{intensities.max():.1f})")
    if invalid_edges:
        print(f"警告: {len(invalid_edges)}件のエッジが撮影範囲外(判定不能、壁なし扱い)です:")
        for e in invalid_edges:
            print(f"  {e['kind']} col={e['col']} row={e['row']}")

    h_wall = {(e["col"], e["row"]): e["wall"] for e in edges if e["kind"] == "h"}
    v_wall = {(e["col"], e["row"]): e["wall"] for e in edges if e["kind"] == "v"}
    h_valid = {(e["col"], e["row"]): e["valid"] for e in edges if e["kind"] == "h"}
    v_valid = {(e["col"], e["row"]): e["valid"] for e in edges if e["kind"] == "v"}

    cells = []
    for r in range(rows):
        for c in range(cols):
            cells.append({
                "col": c, "row": r,
                "walls": {
                    "S": h_wall[(c, r)], "N": h_wall[(c, r + 1)],
                    "W": v_wall[(c, r)], "E": v_wall[(c + 1, r)],
                },
                "walls_valid": {
                    "S": h_valid[(c, r)], "N": h_valid[(c, r + 1)],
                    "W": v_valid[(c, r)], "E": v_valid[(c + 1, r)],
                },
            })

    result = {"maze_cols": cols, "maze_rows": rows, "threshold": threshold, "cells": cells}

    if output_json:
        Path(output_json).write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"書き出し: {output_json}")

    if output_preview:
        _save_preview(warped, edges, cols, rows, scale, margin, output_preview)
        print(f"プレビュー: {output_preview}")

    _print_ascii(cols, rows, h_wall, v_wall)
    return result


# --- 内部ヘルパー ---

def _load_calib(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    calib_w = int(fs.getNode("image_width").real())
    calib_h = int(fs.getNode("image_height").real())
    K = fs.getNode("camera_matrix").mat()
    dist = fs.getNode("dist_coeffs").mat()
    fs.release()
    return calib_w, calib_h, K, dist


def _load_homography(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    H_px_to_grid = fs.getNode("H_pixel_to_grid").mat()
    cols = int(fs.getNode("maze_cols").real())
    rows = int(fs.getNode("maze_rows").real())
    fs.release()
    return H_px_to_grid, cols, rows


def _undistort(image, calib_path):
    calib_w, calib_h, K, dist = _load_calib(calib_path)
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            raise SystemExit(f"画像を読み込めません: {image}")
    else:
        img = image
    h, w = img.shape[:2]

    if abs(calib_w / calib_h - w / h) > 0.01:
        raise SystemExit(
            f"キャリブレーション画像({calib_w}x{calib_h})と対象画像({w}x{h})でアスペクト比が異なります。"
        )

    scale = w / calib_w
    K_scaled = K.copy()
    K_scaled[0, 0] *= scale
    K_scaled[1, 1] *= scale
    K_scaled[0, 2] *= scale
    K_scaled[1, 2] *= scale

    # alpha=0(黒縁を切り詰める)。alpha=1はキャリブレーション画像が画面端をカバーしきれていないと
    # 歪みモデルの外挿が破綻し焦点距離が異常値になることがあるため使わない。
    new_K, _ = cv2.getOptimalNewCameraMatrix(K_scaled, dist, (w, h), 0, (w, h))
    return cv2.undistort(img, K_scaled, dist, None, new_K)


def _redness_score(warped):
    """色相が赤に近い画素だけ彩度を残し、それ以外は0にしたスコア画像。
    壁の白い側面はパララックスでROIに映り込むことがあるが、白は無彩色(彩度が低い)なので
    このスコアではほぼ0になり誤検出されない。壁の天面の赤テープだけを拾う。"""
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    hue_dist = np.minimum(hue, 180 - hue)  # 0(赤)からの距離。OpenCVのHueは0-179
    return np.where(hue_dist < 25, sat, 0.0)


def _auto_threshold(values, min_gap_fraction=0.1):
    """
    非壁クラスタ(赤みスコア0付近)のすぐ上にある最初の大きなギャップをしきい値にする。
    単純な最大ギャップ法だと、壁同士(赤みが強い/弱い)の間のギャップの方が大きくなり、
    非壁との境界を誤って選んでしまうことがあるため、値の小さい方から順に見て
    「値の範囲に対して十分大きい」最初のギャップを採用する。
    """
    sv = np.sort(values)
    gaps = np.diff(sv)
    min_gap = (sv[-1] - sv[0]) * min_gap_fraction
    candidates = np.where(gaps >= min_gap)[0]
    idx = candidates[0] if len(candidates) else np.argmax(gaps)
    return (sv[idx] + sv[idx + 1]) / 2.0


def _save_preview(warped, edges, cols, rows, scale, margin, output_path):
    preview = warped.copy()
    for e in edges:
        x0, y0, x1, y1 = e["roi"]
        if not e["valid"]:
            color = (0, 255, 255)  # 黄: 判定不能(撮影範囲外)
        elif e["wall"]:
            color = (0, 0, 255)  # 赤: 壁あり
        else:
            color = (255, 128, 0)  # 青: 壁なし
        cv2.rectangle(preview, (x0, y0), (x1, y1), color, -1)
    cv2.addWeighted(preview, 0.5, warped, 0.5, 0, dst=preview)
    for c in range(cols + 1):
        x = int(round((c + margin) * scale))
        cv2.line(preview, (x, 0), (x, preview.shape[0]), (0, 255, 0), 1)
    for r in range(rows + 1):
        y = int(round((rows - r + margin) * scale))
        cv2.line(preview, (0, y), (preview.shape[1], y), (0, 255, 0), 1)
    cv2.imwrite(str(output_path), preview)


def _print_ascii(cols, rows, h_wall, v_wall):
    print()
    for r in range(rows - 1, -1, -1):
        top = ""
        for c in range(cols):
            top += "+" + ("---" if h_wall[(c, r + 1)] else "   ")
        top += "+"
        print(top)
        mid = ""
        for c in range(cols):
            mid += ("|" if v_wall[(c, r)] else " ") + "   "
        mid += "|" if v_wall[(cols, r)] else " "
        print(mid)
    bottom = ""
    for c in range(cols):
        bottom += "+" + ("---" if h_wall[(c, 0)] else "   ")
    bottom += "+"
    print(bottom)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="指定時は撮影をスキップしてこの画像を使う")
    ap.add_argument("--save-photo", default=None, help="撮影画像もファイルに保存したい場合の保存先パス")
    ap.add_argument("--preview", action="store_true",
                     help="walls_preview.jpg(判定結果の可視化画像)を更新する。"
                          "普段のデバッグ用途以外では不要なので、指定した時だけ生成する。")
    args = ap.parse_args()

    if args.image:
        image = Path(args.image)
    else:
        image = capture_photo(save_path=args.save_photo)
        print("撮影完了" + (f" ({args.save_photo})" if args.save_photo else ""))

    output_preview = CALIB_DIR / "walls_preview.jpg" if args.preview else None
    detect_maze(image, output_preview=output_preview)


if __name__ == "__main__":
    main()
