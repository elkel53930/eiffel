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


def open_camera():
    """
    カメラを起動し、AE/AWBが安定するまで待った状態のPicamera2インスタンスを返す。
    連続撮影する場合はこれを1回だけ呼び、以降は picam2.capture_array() を直接呼ぶことで
    毎回のカメラ起動オーバーヘッド(約1秒の待機を含む)を避けられる。
    呼び出し側で使い終わったら picam2.close() すること。
    """
    from picamera2 import Picamera2

    picam2 = Picamera2()
    # picamera2の "RGB888" は紛らわしいが、実際にはOpenCV(BGR)互換のチャンネル順で返ってくる。
    # "BGR888" を指定すると逆にR/Bが入れ替わった配列になるので注意。
    picam2.configure(picam2.create_still_configuration(main={"format": "RGB888"}))
    picam2.start()
    time.sleep(1)  # AE/AWBが安定するまで待つ
    return picam2


def capture_photo(save_path=None):
    """
    カメラで迷路をフル解像度で撮影し、画像(BGR ndarray)を返す。
    save_pathを指定した場合はファイルにも保存する(省略時はファイルに触れない)。
    単発撮影用。連続撮影する場合は open_camera() を使うこと。
    """
    picam2 = open_camera()
    try:
        img = picam2.capture_array()
    finally:
        # close()し忘れるとカメラデバイスが解放されず、次にPicamera2()を作った際
        # "Camera in Configured state trying acquire() requiring state Available" で失敗する。
        picam2.close()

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
                 threshold=None, balls=None, return_preview=False, warped_data=None,
                 verbose=True):
    """
    迷路画像から壁配置を検出する。imageはファイルパス(str/Path)、またはcapture_photo()が
    返すようなBGR ndarrayのどちらでもよい。

    balls: detect_balls()が返すリストを渡すと、ASCIIアートとプレビュー画像にボール位置を
    重ねて表示する(壁検出のロジック自体には一切影響しない。表示だけの合成)。

    return_preview: Trueの場合、プレビュー画像(BGR ndarray)をファイルに書かず
    戻り値の "preview_image" に含める(ディスクI/Oなしで連続実行したい用途向け)。
    output_previewと併用可能(その場合はファイルにも書く)。

    warped_data: warp_image()の戻り値(warped, cols, rows, scale, margin)を渡すと、
    内部での再計算をスキップする。同じ画像に対してdetect_balls()とdetect_maze()の
    両方を呼ぶ場合、warp_image()を1回だけ呼んで使い回すと画像1枚あたりのremap回数を
    半分にできる(壁検出とボール検出のロジック自体は独立のまま)。

    verbose: Falseにすると、エッジ数/しきい値/ASCIIアートなどのprint出力を抑制する
    (高フレームレートで連続実行する用途では、毎フレームの標準出力自体がボトルネックになるため)。

    戻り値: dict(maze_cols, maze_rows, threshold, cells=[
        {col, row, walls:{N,E,S,W}(bool), walls_valid:{N,E,S,W}(bool)}, ...],
        preview_image=ndarray(return_preview指定時のみ))
    """
    ball_cells = {(b["col"], b["row"]) for b in balls} if balls else set()
    if warped_data is not None:
        warped, cols, rows, scale, margin = warped_data
    else:
        warped, cols, rows, scale, margin = warp_image(
            image, calib_path, homography_path, scale_px_per_cell, margin_cells)

    def grid_to_canvas_xy(gx, gy):
        return _grid_to_canvas_xy(gx, gy, rows, scale, margin)

    canvas_h, canvas_w = warped.shape[:2]
    redness = _redness_score(warped)
    # 撮影範囲外(warpPerspectiveが0で埋めた領域)の判定用。赤みスコアは開いた床でも0になるため、
    # 「赤みが0かどうか」ではなく元画像そのものが真っ黒かどうかで見る必要がある。
    coverage = warped.max(axis=2)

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

    if verbose:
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
        if verbose:
            print(f"書き出し: {output_json}")

    if output_preview or return_preview:
        preview_img = _build_preview(warped, edges, cols, rows, scale, margin, ball_cells)
        if output_preview:
            cv2.imwrite(str(output_preview), preview_img)
            if verbose:
                print(f"プレビュー: {output_preview}")
        if return_preview:
            result["preview_image"] = preview_img

    if verbose:
        _print_ascii(cols, rows, h_wall, v_wall, ball_cells)
    return result


def detect_balls(image,
                  calib_path=CALIB_DIR / "camera_intrinsics.yaml",
                  homography_path=CALIB_DIR / "homography.yaml",
                  scale_px_per_cell=150, margin_cells=0.3,
                  yellow_frac_threshold=0.07,
                  hue_range=(15, 35), sat_min=80, val_min=80,
                  warped_data=None):
    """
    迷路画像から黄色いボールがあるマスを検出する(壁検出とは独立した処理)。
    各マスの領域内で黄色画素の割合が yellow_frac_threshold(デフォルト7%)以上なら
    「ボールあり」と判定する。

    warped_data: warp_image()の戻り値を渡すと内部での再計算をスキップする
    (detect_maze()と同じ画像を処理する際に使い回すため)。

    戻り値: [{col, row, yellow_frac}, ...] (ボールありと判定されたマスのリスト)
    """
    if warped_data is not None:
        warped, cols, rows, scale, margin = warped_data
    else:
        warped, cols, rows, scale, margin = warp_image(
            image, calib_path, homography_path, scale_px_per_cell, margin_cells)

    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    yellow_mask = (
        (hue >= hue_range[0]) & (hue <= hue_range[1])
        & (sat >= sat_min) & (val >= val_min)
    )

    balls = []
    for row in range(rows):
        for col in range(cols):
            x0, y1 = _grid_to_canvas_xy(col, row, rows, scale, margin)
            x1, y0 = _grid_to_canvas_xy(col + 1, row + 1, rows, scale, margin)
            x0, x1 = int(round(x0)), int(round(x1))
            y0, y1 = int(round(y0)), int(round(y1))
            cell_mask = yellow_mask[y0:y1, x0:x1]
            frac = float(cell_mask.mean()) if cell_mask.size else 0.0
            if frac >= yellow_frac_threshold:
                balls.append({"col": col, "row": row, "yellow_frac": frac})
    return balls


def detect_corner_candidates(image, redness_threshold=80, max_corners=500,
                              min_distance=30, quality_level=0.01, block_size=15,
                              min_component_area_frac=0.05):
    """
    歪み補正済みのカメラ画像から、壁上面の赤テープの交点/継ぎ目らしき点の候補を検出する。

    キャリブレーションの基準点クリックを支援するためのもの。マズのレイアウトによって
    壁継ぎ目の間隔が必ずしも1マス単位とは限らないため、どの候補がどの(col,row)かは
    自動判定できない(=人間がクリックで指定する)が、クリック位置をこの候補点に
    スナップさせることで、クリックの精度(ピクセル単位で正確に交点を狙う手間)を
    大きく減らせる。

    imageはファイルパス、またはBGR ndarrayのどちらでもよい(warp_image()前の、
    カメラ視点のままの画像を渡すこと)。

    戻り値: [(x, y), ...] 候補点のピクセル座標のリスト
    """
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            raise SystemExit(f"画像を読み込めません: {image}")
    else:
        img = image

    redness = _redness_score(img)
    mask = (redness > redness_threshold).astype(np.uint8) * 255
    # 赤テープの細長い構造だけを残し、畳の質感やチェッカーボードなどの小さな赤み誤検出を除去する。
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return []
    areas = stats[1:, cv2.CC_STAT_AREA]
    biggest = areas.max()
    # 迷路の壁テープ網は連結成分がいくつかに分かれることがあるので、最大成分だけでなく
    # それに近い大きさの成分もまとめて残す(畳やチェッカーボードなどの小さな塊は捨てる)。
    keep_labels = [i + 1 for i, a in enumerate(areas) if a > biggest * min_component_area_frac]
    clean_mask = np.isin(labels, keep_labels).astype(np.uint8) * 255

    corners = cv2.goodFeaturesToTrack(
        clean_mask, maxCorners=max_corners, qualityLevel=quality_level,
        minDistance=min_distance, blockSize=block_size)
    if corners is None:
        return []
    return [(float(x), float(y)) for x, y in corners.reshape(-1, 2)]


# --- 内部ヘルパー ---

# YAML読み込みとremapマップの構築はどちらもそこそこ重く、かつ毎フレーム同じ内容になるので、
# (パス, mtime, ...)をキーにキャッシュする。キャリブレーションをやり直してファイルの
# mtimeが変われば自動的に再構築される。
_CALIB_CACHE = {}
_HOMOGRAPHY_CACHE = {}
_MAP_CACHE = {}


def _load_calib(path):
    path = Path(path)
    mtime = path.stat().st_mtime
    key = str(path)
    cached = _CALIB_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    calib_w = int(fs.getNode("image_width").real())
    calib_h = int(fs.getNode("image_height").real())
    K = fs.getNode("camera_matrix").mat()
    dist = fs.getNode("dist_coeffs").mat()
    fs.release()
    result = (calib_w, calib_h, K, dist)
    _CALIB_CACHE[key] = (mtime, result)
    return result


def _load_homography(path):
    path = Path(path)
    mtime = path.stat().st_mtime
    key = str(path)
    cached = _HOMOGRAPHY_CACHE.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    H_px_to_grid = fs.getNode("H_pixel_to_grid").mat()
    cols = int(fs.getNode("maze_cols").real())
    rows = int(fs.getNode("maze_rows").real())
    fs.release()
    result = (H_px_to_grid, cols, rows)
    _HOMOGRAPHY_CACHE[key] = (mtime, result)
    return result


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


def _build_combined_maps(calib_path, homography_path, w, h, scale_px_per_cell, margin_cells):
    """歪み補正 + 壁上面平面ホモグラフィを1回のremapで適用できる合成マップを作る。
    (元画像の各出力先ピクセルが、歪んだ入力画像のどこをサンプルすればよいかのmapx/mapy)"""
    calib_w, calib_h, K, dist = _load_calib(calib_path)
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
    new_K, _ = cv2.getOptimalNewCameraMatrix(K_scaled, dist, (w, h), 0, (w, h))
    undist_mapx, undist_mapy = cv2.initUndistortRectifyMap(
        K_scaled, dist, None, new_K, (w, h), cv2.CV_32FC1)

    H_px_to_grid, cols, rows = _load_homography(homography_path)
    canvas_w = int((cols + 2 * margin_cells) * scale_px_per_cell)
    canvas_h = int((rows + 2 * margin_cells) * scale_px_per_cell)
    H_grid_to_canvas = np.array([
        [scale_px_per_cell, 0, margin_cells * scale_px_per_cell],
        [0, -scale_px_per_cell, (rows + margin_cells) * scale_px_per_cell],
        [0, 0, 1],
    ], dtype=np.float64)
    H_px_to_canvas = H_grid_to_canvas @ H_px_to_grid
    H_canvas_to_px = np.linalg.inv(H_px_to_canvas)

    # 出力キャンバスの各ピクセル座標 -> (歪み補正後画像上の)座標 に変換
    xs, ys = np.meshgrid(np.arange(canvas_w, dtype=np.float32), np.arange(canvas_h, dtype=np.float32))
    canvas_pts = np.stack([xs, ys], axis=-1).reshape(-1, 1, 2)
    undist_pts = cv2.perspectiveTransform(canvas_pts, H_canvas_to_px).reshape(canvas_h, canvas_w, 2)
    ux = undist_pts[..., 0].astype(np.float32)
    uy = undist_pts[..., 1].astype(np.float32)

    # 歪み補正マップ自体をさらにそのux,uyでサンプルし、「キャンバス座標 -> 元の歪んだ画像座標」の
    # 合成マップにする。これで実際のフレームに対するremapは1回で済む。
    final_mapx = cv2.remap(undist_mapx, ux, uy, interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    final_mapy = cv2.remap(undist_mapy, ux, uy, interpolation=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    return final_mapx, final_mapy, cols, rows, scale_px_per_cell, margin_cells


def warp_image(image, calib_path, homography_path, scale_px_per_cell=150, margin_cells=0.3):
    """歪み補正 + 壁上面平面のホモグラフィで俯瞰(グリッド座標系)画像に変換する。
    imageはファイルパス、またはBGR ndarrayのどちらでもよい。
    合成remapマップは(パス, mtime, 画像サイズ, scale/margin)ごとにキャッシュされ、
    同一条件での2回目以降の呼び出しはremap1回で完了する。
    戻り値: (warped, cols, rows, scale, margin)"""
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
        if img is None:
            raise SystemExit(f"画像を読み込めません: {image}")
    else:
        img = image
    h, w = img.shape[:2]

    calib_path = Path(calib_path)
    homography_path = Path(homography_path)
    key = (str(calib_path), calib_path.stat().st_mtime,
           str(homography_path), homography_path.stat().st_mtime,
           w, h, scale_px_per_cell, margin_cells)
    cached = _MAP_CACHE.get(key)
    if cached is None:
        cached = _build_combined_maps(
            calib_path, homography_path, w, h, scale_px_per_cell, margin_cells)
        _MAP_CACHE.clear()  # 別条件のキャッシュを溜め込まない(通常は同一条件で回り続ける)
        _MAP_CACHE[key] = cached

    final_mapx, final_mapy, cols, rows, scale, margin = cached
    warped = cv2.remap(img, final_mapx, final_mapy, interpolation=cv2.INTER_LINEAR)
    return warped, cols, rows, scale, margin


def _grid_to_canvas_xy(gx, gy, rows, scale, margin):
    """グリッド座標(col,row) -> 俯瞰キャンバスのピクセル座標"""
    cx = (gx + margin) * scale
    cy = (rows - gy + margin) * scale
    return cx, cy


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


def _build_preview(warped, edges, cols, rows, scale, margin, ball_cells=()):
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
    for (bc, br) in ball_cells:
        cx, cy = _grid_to_canvas_xy(bc + 0.5, br + 0.5, rows, scale, margin)
        radius = int(scale * 0.3)
        cv2.circle(preview, (int(round(cx)), int(round(cy))), radius, (0, 255, 255), 3)
    return preview


def _print_ascii(cols, rows, h_wall, v_wall, ball_cells=()):
    print()
    for r in range(rows - 1, -1, -1):
        top = ""
        for c in range(cols):
            top += "+" + ("---" if h_wall[(c, r + 1)] else "   ")
        top += "+"
        print(top)
        mid = ""
        for c in range(cols):
            cell = " ○ " if (c, r) in ball_cells else "   "
            mid += ("|" if v_wall[(c, r)] else " ") + cell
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

    balls = detect_balls(image)
    if balls:
        print(f"ボール検出: {balls}")

    output_preview = CALIB_DIR / "walls_preview.jpg" if args.preview else None
    detect_maze(image, output_preview=output_preview, balls=balls)


if __name__ == "__main__":
    main()
