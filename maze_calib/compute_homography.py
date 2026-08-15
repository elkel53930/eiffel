"""
reference_point_picker.py で保存した reference_points.json から、
「画像ピクセル座標 -> 迷路グリッド座標(1マス=1.0単位)」のホモグラフィを計算する。

基準点は壁上面(z=一定の高さ)の交点なので、このホモグラフィはその平面上でのみ正確。
壁検出はこの平面(壁の天面)で行う前提。

使い方:
    python compute_homography.py
出力:
    homography.yaml            画像px -> グリッド座標 のホモグラフィ行列(3x3)、その逆行列、メタ情報
    homography_preview.jpg     ホモグラフィで俯瞰変換した画像 + グリッド線オーバーレイ(目視確認用)
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=str(Path(__file__).parent / "reference_points.json"))
    ap.add_argument("--output", default=str(Path(__file__).parent / "homography.yaml"))
    ap.add_argument("--preview", default=str(Path(__file__).parent / "homography_preview.jpg"))
    ap.add_argument("--scale-px-per-cell", type=int, default=150)
    ap.add_argument("--margin-cells", type=float, default=0.5)
    args = ap.parse_args()

    data = json.loads(Path(args.points).read_text())
    pts = data["points"]
    cols, rows = data["maze_cols"], data["maze_rows"]
    plane_height_mm = data.get("reference_plane_height_mm", 0)
    image_path = data["image"]

    if len(pts) < 4:
        raise SystemExit("基準点が4点未満です。reference_point_picker.py でやり直してください。")

    grid_pts = np.array([[p["col"], p["row"]] for p in pts], dtype=np.float64)
    px_pts = np.array([[p["px"], p["py"]] for p in pts], dtype=np.float64)

    H_px_to_grid, _ = cv2.findHomography(px_pts, grid_pts, method=0)
    if H_px_to_grid is None:
        raise SystemExit("ホモグラフィの計算に失敗しました。基準点を見直してください。")
    H_grid_to_px = np.linalg.inv(H_px_to_grid)

    # 再投影誤差の確認
    proj = cv2.perspectiveTransform(px_pts.reshape(-1, 1, 2), H_px_to_grid).reshape(-1, 2)
    errs = np.linalg.norm(proj - grid_pts, axis=1)
    print(f"基準点数: {len(pts)}")
    print(f"再投影誤差(グリッド単位, 1.0=1マス): 平均={errs.mean():.4f}  最大={errs.max():.4f}")

    fs = cv2.FileStorage(args.output, cv2.FILE_STORAGE_WRITE)
    fs.write("H_pixel_to_grid", H_px_to_grid)
    fs.write("H_grid_to_pixel", H_grid_to_px)
    fs.write("maze_cols", cols)
    fs.write("maze_rows", rows)
    fs.write("reference_plane_height_mm", plane_height_mm)
    fs.write("source_image", image_path)
    fs.write("mean_reproj_error_grid_units", float(errs.mean()))
    fs.write("max_reproj_error_grid_units", float(errs.max()))
    fs.release()
    print(f"書き出し: {args.output}")

    # --- 俯瞰プレビュー生成 ---
    img_path = Path(image_path)
    if not img_path.is_absolute():
        img_path = Path(args.points).parent / img_path
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"警告: プレビュー用画像が読み込めませんでした ({img_path})。プレビューはスキップします。")
        return

    scale = args.scale_px_per_cell
    margin = args.margin_cells
    canvas_w = int((cols + 2 * margin) * scale)
    canvas_h = int((rows + 2 * margin) * scale)

    # grid(col,row) -> canvas px。row=0(南)を下、row=rows(北)を上にして北が上になるようにする
    H_grid_to_canvas = np.array([
        [scale, 0, margin * scale],
        [0, -scale, (rows + margin) * scale],
        [0, 0, 1],
    ], dtype=np.float64)
    H_px_to_canvas = H_grid_to_canvas @ H_px_to_grid

    warped = cv2.warpPerspective(img, H_px_to_canvas, (canvas_w, canvas_h))

    # グリッド線オーバーレイ
    for c in range(cols + 1):
        x = int(round((c + margin) * scale))
        cv2.line(warped, (x, 0), (x, canvas_h), (0, 255, 0), 1)
    for r in range(rows + 1):
        y = int(round((rows - r + margin) * scale))
        cv2.line(warped, (0, y), (canvas_w, y), (0, 255, 0), 1)

    # 基準点も重ねて描画(検算用)
    grid_canvas_pts = cv2.perspectiveTransform(grid_pts.reshape(-1, 1, 2), H_grid_to_canvas).reshape(-1, 2)
    for (gx, gy), p in zip(grid_canvas_pts, pts):
        cv2.circle(warped, (int(gx), int(gy)), 4, (0, 0, 255), -1)

    cv2.imwrite(args.preview, warped)
    print(f"プレビュー: {args.preview}")


if __name__ == "__main__":
    main()
