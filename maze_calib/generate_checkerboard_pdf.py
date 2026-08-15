"""
calibrate_camera.py で使うチェッカーボードのPDFを生成する。

内部コーナー数 --cols x --rows (calibrate_camera.py の --cols/--rows と揃えること) に対して
マス目は (cols+1) x (rows+1) 枚描画される。A4用紙に収まるように自動でポートレート/ランドスケープ
を選ぶ。

重要: 印刷時は必ず「実際のサイズ(100%)」で印刷し、「用紙に合わせて拡大縮小」はオフにすること。
      印刷後は必ずマス目の一辺を定規で実測し、その値を calibrate_camera.py --square-size に渡す
      (プリンタ/PDFビューアの誤差で設計値どおりにならないことがあるため)。
      余白に印刷した100mm基準線でも、大まかな縮尺ズレがないか確認できる。

使い方:
    python generate_checkerboard_pdf.py --cols 9 --rows 6 --square-size 25 --output checkerboard.pdf
"""

import argparse
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

PAGE_W_MM, PAGE_H_MM = A4[0] / mm, A4[1] / mm
MARGIN_MM = 15


def build(cols, rows, square_mm, output):
    squares_x = cols + 1
    squares_y = rows + 1
    board_w = squares_x * square_mm
    board_h = squares_y * square_mm

    orientations = [
        ("portrait", PAGE_W_MM, PAGE_H_MM),
        ("landscape", PAGE_H_MM, PAGE_W_MM),
    ]
    chosen = None
    for name, pw, ph in orientations:
        if board_w + 2 * MARGIN_MM <= pw and board_h + 2 * MARGIN_MM <= ph:
            chosen = (name, pw, ph)
            break
    if chosen is None:
        raise SystemExit(
            f"square-size={square_mm}mm では A4に収まりません "
            f"(必要サイズ {board_w:.0f}x{board_h:.0f}mm)。--square-size を小さくしてください。"
        )
    orientation, page_w, page_h = chosen

    pagesize = (page_w * mm, page_h * mm)
    c = canvas.Canvas(output, pagesize=pagesize)

    origin_x = (page_w - board_w) / 2 * mm
    origin_y = (page_h - board_h) / 2 * mm

    # チェッカーボード本体(左上が黒マスになるよう、上端から数えて偶奇判定)
    c.setFillColorRGB(0, 0, 0)
    for j in range(squares_y):
        for i in range(squares_x):
            is_black = (i + j) % 2 == 0
            if not is_black:
                continue
            x = origin_x + i * square_mm * mm
            y = origin_y + (squares_y - 1 - j) * square_mm * mm
            c.rect(x, y, square_mm * mm, square_mm * mm, fill=1, stroke=0)

    # ボード外周の枠線(位置確認用)
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(0.5)
    c.rect(origin_x, origin_y, board_w * mm, board_h * mm, fill=0, stroke=1)

    # 100mm 基準線(印刷倍率チェック用): 下余白の一番下側に配置
    ruler_x = origin_x
    ruler_y = 7 * mm
    c.setLineWidth(1)
    c.line(ruler_x, ruler_y, ruler_x + 100 * mm, ruler_y)
    for tick_mm in (0, 100):
        tx = ruler_x + tick_mm * mm
        c.line(tx, ruler_y - 1.5 * mm, tx, ruler_y + 1.5 * mm)
    c.setFont("Helvetica", 8)
    c.drawString(ruler_x, ruler_y + 2.5 * mm, "100mm reference line (verify with a ruler after printing)")

    # 説明テキスト: 上余白に配置(下余白はルーラー用に空けておく)
    c.setFont("Helvetica", 8)
    lines = [
        f"Checkerboard: internal corners {cols}x{rows}, square size (design) {square_mm}mm, "
        f"orientation {orientation}, generated {datetime.now().strftime('%Y-%m-%d')}",
        "Print at 100% scale (disable 'fit to page'). After printing, measure one square's edge "
        "with a ruler and pass it to calibrate_camera.py --square-size.",
    ]
    top_text_y = origin_y + board_h * mm + 10 * mm
    for k, line in enumerate(lines):
        c.drawString(5 * mm, top_text_y - k * 4 * mm, line)

    c.showPage()
    c.save()
    print(f"出力: {output}")
    print(f"用紙: A4 {orientation}")
    print(f"ボードサイズ(設計値): {board_w:.1f} x {board_h:.1f} mm (マス目 {square_mm}mm x {squares_x}x{squares_y})")
    print(f"内部コーナー数: {cols} x {rows}  (calibrate_camera.py --cols {cols} --rows {rows} と対応)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=9, help="内部コーナー数(横)")
    ap.add_argument("--rows", type=int, default=6, help="内部コーナー数(縦)")
    ap.add_argument("--square-size", type=float, default=25.0, help="1マスの辺長 設計値[mm]")
    ap.add_argument("--output", default="checkerboard.pdf")
    args = ap.parse_args()
    build(args.cols, args.rows, args.square_size, args.output)


if __name__ == "__main__":
    main()
