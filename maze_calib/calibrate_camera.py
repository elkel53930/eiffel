"""
capture_calib_images.py で撮影したチェッカーボード画像から、カメラの内部パラメータ
(camera_matrix, dist_coeffs) を求める。

使い方:
    python calibrate_camera.py --cols 9 --rows 6 --square-size 24.0

  --cols/--rows は「内部コーナー数」(マス目の数ではない)。
    例: 10x7マスのチェッカーボードなら内部コーナーは 9x6。
  --square-size は1マスの実測辺長 [mm]。印刷したボードを定規で必ず測ること。

出力:
  camera_intrinsics.yaml            camera_matrix / dist_coeffs / 撮影解像度など
  images/annotated/img_XXX.jpg      検出したコーナーを描画した確認用画像
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

IMAGES_DIR = Path(__file__).parent / "images"
ANNOTATED_DIR = IMAGES_DIR / "annotated"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=9, help="チェッカーボード内部コーナー数(横)")
    ap.add_argument("--rows", type=int, default=6, help="チェッカーボード内部コーナー数(縦)")
    ap.add_argument("--square-size", type=float, required=True, help="1マスの辺長 [mm]")
    ap.add_argument("--output", default=str(Path(__file__).parent / "camera_intrinsics.yaml"))
    args = ap.parse_args()

    ANNOTATED_DIR.mkdir(exist_ok=True)
    board_size = (args.cols, args.rows)

    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2)
    objp *= args.square_size

    objpoints = []
    imgpoints = []
    image_size = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK

    files = sorted(IMAGES_DIR.glob("img_*.jpg"))
    if not files:
        raise SystemExit(f"{IMAGES_DIR} に img_*.jpg が見つかりません。先に撮影してください。")

    ok_count = 0
    for f in files:
        img = cv2.imread(str(f))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]

        found, corners = cv2.findChessboardCorners(gray, board_size, flags)
        status = "NG"
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(corners)
            ok_count += 1
            status = "OK"

            vis = img.copy()
            cv2.drawChessboardCorners(vis, board_size, corners, found)
            cv2.imwrite(str(ANNOTATED_DIR / f.name), vis)

        print(f"{f.name}: {status}")

    print(f"\n検出成功: {ok_count} / {len(files)} 枚")
    if ok_count < 6:
        raise SystemExit("検出成功枚数が少なすぎます(目安6枚以上)。撮り直してください。")

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    print(f"\nRMS再投影誤差: {rms:.4f} px  (目安: 0.5px以下が望ましい)")
    print("camera_matrix:\n", camera_matrix)
    print("dist_coeffs:\n", dist_coeffs.ravel())

    fs = cv2.FileStorage(args.output, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", image_size[0])
    fs.write("image_height", image_size[1])
    fs.write("camera_matrix", camera_matrix)
    fs.write("dist_coeffs", dist_coeffs)
    fs.write("rms_reprojection_error", rms)
    fs.write("board_cols", args.cols)
    fs.write("board_rows", args.rows)
    fs.write("square_size_mm", args.square_size)
    fs.write("num_images_used", ok_count)
    fs.release()
    print(f"\n書き出し: {args.output}")
    print(f"コーナー検出の確認画像: {ANNOTATED_DIR}")


if __name__ == "__main__":
    main()
