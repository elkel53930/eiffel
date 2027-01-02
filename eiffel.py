"""
装置の開始地点スクリプト。実行するとHTMLサーバが立ち上がり、ブラウザ(同一LAN上のPC/スマホ)から
操作できる。

流れ:
  1. 起動直後、キャリブレーション(壁上面の基準点取り直し -> ホモグラフィ再計算)を実行するか
     ブラウザ上で確認される。
  2. 「実行する」を選ぶと、撮影 -> 基準点クリック -> 保存、の流れでキャリブレーションを行う。
     「スキップ」を選ぶと、既存の maze_calib/homography.yaml をそのまま使う。
     基準点は、OpenAI API(vision)による自動推定ボタンで入力することもできる(環境変数
     OPENAI_API_KEY が必要。モデルは OPENAI_MODEL、既定 gpt-4o-mini)。推定結果は画像上に
     マーカーで表示されるだけで、人間が確認して保存ボタンを押すまで保存されない。
  3. キャリブレーション完了後(またはスキップ後)、設定したFPSで撮影を繰り返し、迷路の壁配置と
     ボール位置を更新し続ける。最新のプレビュー画像をブラウザでリアルタイムに確認できる。

2台構成(1号機/2号機):
  Eiffelは2台1組で運用できる。1号機は迷路の南西に南西→北東向きで配置され(0,0)〜(7,7)を、
  2号機は迷路の南東に南東→北西向きで配置され(8,0)〜(15,7)を担当する、といった構成を
  network/grid セクションで設定する(network.role: primary/secondary、grid: 自機のローカル
  座標がグローバル座標のどこに対応するか)。2台はzeroconf(mDNS)で互いを見つけ、2号機は
  検出結果をHTTPで1号機に送信し、1号機がグローバル座標に統合してブラウザに表示する。
  壁固定モード: 走行中の機体の陰や振動による壁の誤検出を防ぐため、壁を固定してボール位置だけを
  更新できる。スキャン中の画面のボタン、または POST /walls/lock・/walls/unlock で切り替える。
  固定する壁は複数フレームの多数決で決め、maze_calib/walls_lock.json に保存して再起動後も復元する。
  2台構成では1号機で操作し、2号機は検出結果の送信時の応答を通じて1号機の固定状態に追従する。
  1台だけで運用する場合は network.role: standalone (既定) のままでよい。
  role: primary/secondary を使う場合は pip install zeroconf が必要。

前提: maze_calib/camera_intrinsics.yaml (カメラ内部パラメータ) が事前に用意されていること。
      (maze_calib/calibrate_camera.py で一度だけ実施する、ハードウェア固有のキャリブレーション)

使い方:
    python eiffel.py [--config eiffel.yaml]

ポート番号・迷路サイズ・キャリブレーションの基準点・2台構成の役割といった起動時の設定は、
すべて設定ファイル(既定では同じディレクトリの eiffel.yaml)で指定する。
"""

import argparse
import json
import logging
import socket
import threading
import time
import uuid
from datetime import datetime
from html import escape
from pathlib import Path

import cv2
import numpy as np
import yaml
from flask import Flask, jsonify, request, Response, redirect

import eiffel_autocalib
import eiffel_net
import maze_scan

CALIB_DIR = maze_scan.CALIB_DIR
INTRINSICS_PATH = CALIB_DIR / "camera_intrinsics.yaml"
HOMOGRAPHY_PATH = CALIB_DIR / "homography.yaml"
REFERENCE_POINTS_PATH = CALIB_DIR / "reference_points.json"
CALIB_IMAGE_PATH = CALIB_DIR / "undistorted" / "eiffel_calib.jpg"
WALLS_LOCK_PATH = CALIB_DIR / "walls_lock.json"

LOCK_VOTE_FRAMES = 15      # 壁を固定するときに多数決を取るフレーム数(ユニットごと)
LOCK_TIMEOUT_SEC = 30      # 上記のフレームが揃うのを待つ上限
PEER_STALE_SEC = 3.0       # 2号機からこの時間受信がなければ、そのボール位置を使わない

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
    "network": {
        # standalone: 1台だけで運用する(既定)。primary: 1号機として2号機の結果を集約して表示する。
        # secondary: 2号機として自分の検出結果を1号機に送信する。
        "role": "standalone",
        # 1号機と2号機は同じ値にすること。2号機が1号機をzeroconfで探す際の目印になる。
        "service_type": "_eiffel._tcp.local.",
    },
    "grid": {
        # 複数台構成のとき、自機のローカル座標(col, row)がグローバル(全体)座標の
        # どこに対応するかを表す。standalone時は無視される(自機のmaze設定がそのまま使われる)。
        "global_cols": 8,
        "global_rows": 8,
        "col_origin": 0,     # ローカルcol=0が対応するグローバルcol
        "col_direction": 1,  # 1: ローカルcol増加=グローバルcol増加。-1: 東西反転(E/Wの壁も入れ替える)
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


def _validate_network(value):
    role = value["role"]
    if role not in ("standalone", "primary", "secondary"):
        raise ConfigError(
            f"network.role は standalone/primary/secondary のいずれかで指定してください: {role!r}")
    service_type = value["service_type"]
    if not isinstance(service_type, str) or not service_type:
        raise ConfigError(f"network.service_type は文字列で指定してください: {service_type!r}")
    return role


def _validate_grid(value, maze_cols, maze_rows, role):
    """
    grid設定を検証する。standalone以外では、自機のローカルmaze(cols x rows)全体が
    グローバルグリッド(global_cols x global_rows)の範囲に収まっている必要がある。
    行方向の分割は未対応(1号機/2号機とも同じ南側の行から始まる前提)なので、
    global_rows は maze.rows と一致していなければならない。
    """
    global_cols = _require_int(value["global_cols"], "grid.global_cols", minimum=1)
    global_rows = _require_int(value["global_rows"], "grid.global_rows", minimum=1)
    direction = value["col_direction"]
    if direction not in (1, -1):
        raise ConfigError(f"grid.col_direction は 1 か -1 で指定してください: {direction!r}")
    col_origin = _require_int(value["col_origin"], "grid.col_origin",
                              minimum=0, maximum=global_cols - 1)

    if role != "standalone":
        if global_rows != maze_rows:
            raise ConfigError(
                "grid.global_rows は maze.rows と同じ値にしてください(行方向の分割には"
                f"未対応です): grid.global_rows={global_rows}, maze.rows={maze_rows}")
        far_col = col_origin + direction * (maze_cols - 1)
        if not (0 <= far_col < global_cols):
            raise ConfigError(
                f"grid.col_origin({col_origin})/col_direction({direction}) だと、"
                f"maze.cols={maze_cols}分のローカル列がgrid.global_cols={global_cols}の"
                "範囲をはみ出します")

    return {"global_cols": global_cols, "global_rows": global_rows,
            "col_origin": col_origin, "col_direction": direction}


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
    role = _validate_network(config["network"])
    config["grid"] = _validate_grid(config["grid"], cols, rows, role)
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
    "latest_result": None,    # detect_maze()の結果(preview_imageを除いたもの、ローカル座標)
    "latest_balls": [],       # ローカル座標
    "latest_result_global": None,  # 自機分をグローバル座標に変換したもの(cellsのみ)
    "latest_balls_global": [],
    "last_update": None,
    "last_error": None,
    "frame_seq": 0,           # 検出が成功するたびに増える(last_updateは秒単位なので更新検知に使えない)
    # 壁固定モード。固定中は {"id", "locked_at", "edges"}(edgesは迷路全体の座標)、解除中はNone
    "walls_lock": None,
    # 固定のための多数決を集計中のとき {"own": [cells, ...], "peer": [...]}
    "walls_vote": None,
    # --- network.role: primary のときだけ使う(2号機から届いた最新データ) ---
    # receivedは受信時刻(time.monotonic())。途切れたことの判定に使う
    "peer": {"cells": None, "balls": [], "last_update": None, "received": None},
    # --- network.role: secondary のときだけ使う(zeroconfで見つけた1号機のアドレス) ---
    "peer_addr": None,
    "peer_send_error": None,
}

# カメラは同時に1か所からしか開けない。撮影・スキャン開始/停止はこのロックを取って行う。
# STATE_LOCK と両方取る場合は必ず CAMERA_LOCK を先に取ること(スキャンスレッドは
# STATE_LOCK を使うので、STATE_LOCK を持ったままスレッドの終了を待つとデッドロックする)。
CAMERA_LOCK = threading.Lock()
SCAN = {"thread": None, "stop": None}  # CAMERA_LOCK で保護する
SCAN_STOP_TIMEOUT_SEC = 15


def _jpeg_bytes(img):
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("JPEGエンコードに失敗しました")
    return buf.tobytes()


def _to_global(cells, balls, grid_cfg):
    """
    ローカル座標(col, row)の検出結果を、grid設定に従ってグローバル座標に変換する。
    col_direction=-1(東西反転設置、2号機を想定)のときは、列の反転に合わせてE/Wの
    壁ラベルも入れ替える(自機からみて東の壁が、グローバルで見ると西の壁になるため)。
    行(N/S)は反転させない(1号機/2号機とも迷路の南側から北向きに置かれる前提)。
    """
    origin = grid_cfg["col_origin"]
    direction = grid_cfg["col_direction"]
    flip = direction == -1

    def to_gcol(local_col):
        return origin + direction * local_col

    global_cells = []
    for cell in cells:
        walls = cell["walls"]
        walls_valid = cell["walls_valid"]
        if flip:
            walls = {"N": walls["N"], "S": walls["S"], "E": walls["W"], "W": walls["E"]}
            walls_valid = {"N": walls_valid["N"], "S": walls_valid["S"],
                           "E": walls_valid["W"], "W": walls_valid["E"]}
        global_cells.append({"col": to_gcol(cell["col"]), "row": cell["row"],
                              "walls": walls, "walls_valid": walls_valid})

    global_balls = [{"col": to_gcol(b["col"]), "row": b["row"], "yellow_frac": b["yellow_frac"]}
                     for b in balls]
    return global_cells, global_balls


def _whole_size():
    """迷路全体のマス数(cols, rows)。standaloneではgridを無視し、自機のmazeを迷路全体とみなす。"""
    if CONFIG["network"]["role"] == "standalone":
        return CONFIG["maze"]["cols"], CONFIG["maze"]["rows"]
    return CONFIG["grid"]["global_cols"], CONFIG["grid"]["global_rows"]


def _to_local_edges(edges):
    """迷路全体の座標の {(kind, col, row): bool} を、自機のローカル座標に変換する(範囲外は除く)。"""
    if CONFIG["network"]["role"] == "standalone":
        return dict(edges)
    cols = CONFIG["maze"]["cols"]

    grid_cfg = CONFIG["grid"]
    origin, direction = grid_cfg["col_origin"], grid_cfg["col_direction"]
    local = {}
    for (kind, gcol, row), wall in edges.items():
        col = direction * (gcol - origin)
        if kind == "v" and direction == -1:
            col += 1  # 東西反転では、グローバルの西辺がローカルの東辺(=次の列の西辺)になる
        if 0 <= col < cols + (kind == "v"):
            local[(kind, col, row)] = wall
    return local


def _local_rule_walls():
    """競技ルールで決まっている壁(maze_scan.rule_walls())を、自機のローカル座標で返す。"""
    return _to_local_edges(maze_scan.rule_walls(*_whole_size()))


class WallsLockError(Exception):
    """壁を固定できないときに送出する。"""


# 固定/解除の操作を1つずつ行うためのロック。STATE_LOCKと両方取る場合は必ずこちらを先に取ること。
WALLS_LOCK_MUTEX = threading.Lock()


def _lock_to_json(lock):
    cols, rows = _whole_size()
    return {"id": lock["id"], "locked_at": lock["locked_at"], "maze_cols": cols, "maze_rows": rows,
            "edges": [[*key, wall] for key, wall in sorted(lock["edges"].items())]}


def _lock_from_json(data):
    """_lock_to_json()の逆変換。今の迷路サイズの全エッジが揃っていなければValueErrorを送出する。"""
    try:
        edges = {(kind, col, row): wall for kind, col, row, wall in data["edges"]}
        lock = {"id": data["id"], "locked_at": data["locked_at"], "edges": edges}
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"壁の固定データの形式が不正です: {e!r}") from e
    if set(edges) != maze_scan.all_edges(*_whole_size()) \
            or not all(isinstance(wall, bool) for wall in edges.values()):
        raise ValueError("壁の固定データが今の迷路サイズと一致しません")
    return lock


def _set_walls_lock(lock):
    """固定状態を保存してから切り替える(lock=Noneで解除)。WALLS_LOCK_MUTEXを取って呼ぶこと。"""
    if lock is None:
        WALLS_LOCK_PATH.unlink(missing_ok=True)
    else:
        # 書き込み中に電源が切れても壊れたファイルが残らないよう、書き終えてから置き換える。
        tmp = WALLS_LOCK_PATH.with_name(WALLS_LOCK_PATH.name + ".tmp")
        tmp.write_text(json.dumps(_lock_to_json(lock)))
        tmp.replace(WALLS_LOCK_PATH)
    with STATE_LOCK:
        STATE["walls_lock"] = lock


def _restore_walls_lock():
    """起動時に、保存されている固定状態を復元する。"""
    if not WALLS_LOCK_PATH.exists():
        return
    try:
        lock = _lock_from_json(json.loads(WALLS_LOCK_PATH.read_text()))
    except (OSError, ValueError) as e:
        print(f"警告: 壁の固定状態を復元できません(固定なしで起動します): {e}")
        return
    with STATE_LOCK:
        STATE["walls_lock"] = lock
    print(f"壁の固定状態を復元しました(固定時刻 {lock['locked_at']})")


def _describe_edge(key):
    kind, col, row = key
    return f"({col},{row})の{'南' if kind == 'h' else '西'}"


def _lock_walls():
    """複数フレームの多数決で壁を決めて固定する。WALLS_LOCK_MUTEXを取って呼ぶこと。"""
    units = {"own": "自機"}
    if CONFIG["network"]["role"] == "primary":
        units["peer"] = "2号機"
    with STATE_LOCK:
        if STATE["walls_lock"] is not None:
            raise WallsLockError("既に固定中です。取り直す場合は先に解除してください")
        if STATE["mode"] != "scanning":
            raise WallsLockError("スキャン中ではありません")
        vote = STATE["walls_vote"] = {unit: [] for unit in units}
    deadline = time.monotonic() + LOCK_TIMEOUT_SEC
    try:
        while True:
            with STATE_LOCK:
                frames = {unit: vote[unit][:LOCK_VOTE_FRAMES] for unit in units}
            short = [unit for unit in units if len(frames[unit]) < LOCK_VOTE_FRAMES]
            if not short:
                break
            if time.monotonic() > deadline:
                raise WallsLockError("検出結果が揃いませんでした: " + ", ".join(
                    f"{units[u]} {len(frames[u])}/{LOCK_VOTE_FRAMES}フレーム" for u in short))
            time.sleep(0.05)
    finally:
        with STATE_LOCK:
            STATE["walls_vote"] = None

    cols, rows = _whole_size()
    rule = maze_scan.rule_walls(cols, rows)
    edges, unresolved = maze_scan.vote_walls(list(frames.values()), cols, rows)
    unresolved = [key for key in unresolved if key not in rule]
    if unresolved:
        raise WallsLockError("壁の有無を決められない辺があります: "
                             + ", ".join(_describe_edge(key) for key in unresolved))
    edges.update(rule)
    lock = {"id": uuid.uuid4().hex, "locked_at": datetime.now().isoformat(timespec="seconds"),
            "edges": edges}
    _set_walls_lock(lock)
    return lock


def _follow_primary_lock(reply):
    """network.role: secondary 用。1号機の応答に含まれる固定状態に、自機の固定状態を合わせる。"""
    if "walls_lock_id" not in reply:
        return  # 壁固定モードに対応していない1号機
    with WALLS_LOCK_MUTEX:
        with STATE_LOCK:
            current = STATE["walls_lock"]
        if reply["walls_lock_id"] == (current["id"] if current else None):
            return
        if reply["walls_lock_id"] is None:
            _set_walls_lock(None)
        elif reply.get("walls_lock"):
            _set_walls_lock(_lock_from_json(reply["walls_lock"]))


def _combined_result():
    """
    network.role: primary 用。自機(グローバル変換済み)と2号機から届いたデータを
    (col, row)で合成し、grid.global_cols x global_rows全体のcells/ballsを返す。
    どちらからも届いていないマスは「未検出」として壁なし/walls_valid全falseで埋める。
    ただし競技ルールで決まっている壁は、検出結果や受信の有無によらず常にルール通りにする。
    壁の固定中は、すべての壁を固定した値にする。
    2号機からの受信が途切れたとき(peer_stale)は、古いボール位置を含めない。
    """
    grid_cfg = CONFIG["grid"]
    gcols, grows = grid_cfg["global_cols"], grid_cfg["global_rows"]
    with STATE_LOCK:
        own = STATE["latest_result_global"]
        own_cells = own["cells"] if own else []
        own_balls = list(STATE["latest_balls_global"])
        peer = STATE["peer"]
        peer_cells = peer["cells"] or []
        peer_balls = list(peer["balls"] or [])
        peer_last_update = peer["last_update"]
        received = peer.get("received")
        lock = STATE["walls_lock"]
    peer_stale = received is None or time.monotonic() - received > PEER_STALE_SEC
    if peer_stale:
        peer_balls = []

    cell_map = {(c["col"], c["row"]): c for c in own_cells}
    for c in peer_cells:
        cell_map[(c["col"], c["row"])] = c

    empty_walls = {"N": False, "E": False, "S": False, "W": False}
    cells = []
    for r in range(grows):
        for c in range(gcols):
            cell = cell_map.get((c, r))
            if cell is None:
                cell = {"col": c, "row": r, "walls": dict(empty_walls),
                         "walls_valid": dict(empty_walls)}
            cells.append(cell)
    fixed = lock["edges"] if lock else maze_scan.rule_walls(gcols, grows)
    cells = maze_scan.apply_fixed_walls(cells, fixed)

    return {"maze_cols": gcols, "maze_rows": grows, "cells": cells,
            "balls": own_balls + peer_balls, "peer_last_update": peer_last_update,
            "peer_stale": peer_stale}


def _build_schematic(combined, scale_px=60, margin_px=24):
    """
    combined(グローバル座標のcells/balls)から、実写画像に依らない模式図を描く。
    1号機/2号機それぞれのカメラ映像を幾何学的に正確につなぎ合わせるのは難しい
    (校正誤差・設置誤差が積み重なる)ため、統合結果はグリッド線と壁の有無だけを
    描いた模式図として表示する。
    """
    cols, rows = combined["maze_cols"], combined["maze_rows"]
    w = cols * scale_px + margin_px * 2
    h = rows * scale_px + margin_px * 2
    img = np.full((h, w, 3), 34, dtype=np.uint8)
    cell_map = {(c["col"], c["row"]): c for c in combined["cells"]}
    ball_cells = {(b["col"], b["row"]) for b in combined["balls"]}

    def xy(gx, gy):
        return int(round(margin_px + gx * scale_px)), int(round(margin_px + (rows - gy) * scale_px))

    wall_th = max(2, scale_px // 12)
    for c in range(cols + 1):
        x, _ = xy(c, 0)
        cv2.line(img, (x, margin_px), (x, h - margin_px), (80, 80, 80), 1)
    for r in range(rows + 1):
        _, y = xy(0, r)
        cv2.line(img, (margin_px, y), (w - margin_px, y), (80, 80, 80), 1)

    for r in range(rows):
        for c in range(cols):
            cell = cell_map.get((c, r))
            if cell is None:
                continue
            walls = cell["walls"]
            x0, y0 = xy(c, r + 1)
            x1, y1 = xy(c + 1, r)
            if walls["N"]:
                cv2.line(img, (x0, y0), (x1, y0), (0, 0, 255), wall_th)
            if walls["S"]:
                cv2.line(img, (x0, y1), (x1, y1), (0, 0, 255), wall_th)
            if walls["W"]:
                cv2.line(img, (x0, y0), (x0, y1), (0, 0, 255), wall_th)
            if walls["E"]:
                cv2.line(img, (x1, y0), (x1, y1), (0, 0, 255), wall_th)
            if (c, r) in ball_cells:
                cx, cy = xy(c + 0.5, r + 0.5)
                cv2.circle(img, (cx, cy), max(3, scale_px // 3), (0, 255, 255), -1)

    return img


def _scan_loop(stop):
    # カメラは1回だけ起動して使い回す(毎フレーム開き直すとAE/AWB待ちの1秒がフレームごとに
    # かかってしまう上、以前は close() 忘れでカメラ状態が壊れる不具合もあった)。
    picam2 = maze_scan.open_camera()
    interval_sec = _scan_interval_sec()
    rule_walls = _local_rule_walls()
    try:
        while not stop.is_set():
            t0 = time.monotonic()
            try:
                with STATE_LOCK:
                    lock = STATE["walls_lock"]
                fixed_walls = _to_local_edges(lock["edges"]) if lock else rule_walls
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
                    warped_data=warped_data, verbose=False, fixed_walls=fixed_walls)
                preview_jpeg = _jpeg_bytes(result.pop("preview_image"))
                global_cells, global_balls = _to_global(result["cells"], balls, CONFIG["grid"])
                with STATE_LOCK:
                    STATE["latest_result"] = result
                    STATE["latest_balls"] = balls
                    STATE["latest_result_global"] = {
                        "maze_cols": CONFIG["grid"]["global_cols"],
                        "maze_rows": CONFIG["grid"]["global_rows"],
                        "cells": global_cells,
                        "walls_lock_id": lock["id"] if lock else None,
                    }
                    STATE["frame_seq"] += 1
                    if STATE["walls_vote"] is not None and lock is None:
                        # standaloneではローカル座標がそのまま迷路全体の座標になる
                        STATE["walls_vote"]["own"].append(
                            result["cells"] if CONFIG["network"]["role"] == "standalone"
                            else global_cells)
                    STATE["latest_balls_global"] = global_balls
                    STATE["latest_preview_jpeg"] = preview_jpeg
                    STATE["last_update"] = datetime.now().isoformat(timespec="seconds")
                    STATE["last_error"] = None
            except Exception as e:
                with STATE_LOCK:
                    STATE["last_error"] = str(e)
            elapsed = time.monotonic() - t0
            stop.wait(max(0.0, interval_sec - elapsed))
    finally:
        picam2.close()


def _peer_sender_loop():
    """
    network.role: secondary 用。検出結果が更新されるたびに1号機へPOSTする。
    1号機が見つかっていない/一時的に応答しない場合でも撮影ループ自体を止めたくないので、
    専用スレッドで「その時点の最新の1件だけ」を送る(キューに溜めない)。
    """
    last_sent = None
    while True:
        with STATE_LOCK:
            peer_addr = STATE["peer_addr"]
            result_global = STATE["latest_result_global"]
            balls_global = list(STATE["latest_balls_global"])
            last_update = STATE["last_update"]
            seq = STATE["frame_seq"]
            lock = STATE["walls_lock"]
        if peer_addr is not None and result_global is not None and seq != last_sent:
            try:
                reply = eiffel_net.post_json(peer_addr[0], peer_addr[1], "/peer/update", {
                    "cells": result_global["cells"], "balls": balls_global,
                    "last_update": last_update,
                    # cellsを検出したときの固定状態と、今の固定状態(1号機と違えば応答で届く)
                    "cells_lock_id": result_global["walls_lock_id"],
                    "walls_lock_id": lock["id"] if lock else None,
                }, timeout=1.0)
                last_sent = seq
                _follow_primary_lock(reply)
                with STATE_LOCK:
                    STATE["peer_send_error"] = None
            except Exception as e:
                with STATE_LOCK:
                    STATE["peer_send_error"] = str(e)
        time.sleep(0.05)


def _start_scanning():
    """スキャンを開始する(既に動いていれば何もしない)。CAMERA_LOCK を取って呼ぶこと。"""
    with STATE_LOCK:
        STATE["mode"] = "scanning"
    if SCAN["thread"] is not None and SCAN["thread"].is_alive():
        return
    stop = threading.Event()
    thread = threading.Thread(target=_scan_loop, args=(stop,), daemon=True)
    SCAN["thread"], SCAN["stop"] = thread, stop
    thread.start()


def _stop_scanning():
    """
    スキャンを止め、カメラが解放されるまで待つ。CAMERA_LOCK を取って呼ぶこと。
    時間内に止まらなければ、スキャンを続行させたまま RuntimeError を送出する。
    """
    thread = SCAN["thread"]
    if thread is None:
        return
    SCAN["stop"].set()
    thread.join(SCAN_STOP_TIMEOUT_SEC)
    if thread.is_alive():
        SCAN["stop"].clear()
        raise RuntimeError("スキャンを停止できませんでした")
    SCAN["thread"] = SCAN["stop"] = None


def _walls_lock_panel():
    """壁固定モードの状態と切り替えボタン。secondaryでは状態だけを表示する。"""
    with STATE_LOCK:
        lock = STATE["walls_lock"]
    status = f"固定中({lock['locked_at']} に固定)。ボール位置だけを更新しています" if lock \
        else "固定していません(毎フレーム検出)"
    if CONFIG["network"]["role"] == "secondary":
        return f'<div class="panel">壁: {status}<br><small>切り替えは1号機の画面で行います。</small></div>'
    if lock:
        action, label, note = "unlock", "壁の固定を解除", "迷路を組み替えたら、解除して固定し直してください。"
    else:
        action, label, note = "lock", "壁を固定", "機体や手が映像に写っていないことを確認してから押してください。"
    return f"""
<div class="panel">
  壁: {status}<br>
  <button id="wallsBtn">{label}</button> <small>{note}</small>
  <span id="wallsStatus"></span>
</div>
<script>
document.getElementById('wallsBtn').addEventListener('click', async (ev) => {{
  const statusEl = document.getElementById('wallsStatus');
  ev.target.disabled = true;
  statusEl.style.color = '';
  statusEl.textContent = '処理中... (最大{LOCK_TIMEOUT_SEC}秒ほどかかります)';
  try {{
    const d = await (await fetch('/walls/{action}', {{method: 'POST'}})).json();
    if (!d.ok) throw new Error(d.error);
    window.location.reload();
  }} catch (e) {{
    statusEl.style.color = '#f88';
    statusEl.textContent = 'エラー: ' + e.message;
    ev.target.disabled = false;
  }}
}});
</script>
"""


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
        has_key = bool(eiffel_autocalib.api_key())
        auto_disabled = "" if has_key else "disabled"
        auto_note = "" if has_key else \
            "<small style='color:#f88'>OPENAI_API_KEY が未設定のため自動推定は使えません。</small>"
        # 画面上の左右で説明すると、設置向きが変わるユニットごとに逆になり取り違えやすい
        # (実機で誤クリックが発生した)。壁の名前で直接指示する(南壁は1号機/2号機とも
        # 迷路全体の南端で共通、これをrow=0・col可変の基準とする)。
        return _page(f"""
<div class="panel" style="color:#ff8; font-weight:bold;">
  壁上面(床から{plane_height_mm}mmの平面)の交点を、下に表示される順番通りにクリックしてください。
  柱の頂部の角を狙う。原点(0,0)は自機のカメラ直下(自機から見た迷路の手前隅)。
  <u>南壁(迷路全体の南端。1号機・2号機で共通の壁)</u>沿いにcolが増加し(row=0固定)、
  もう一方の壁(自機だけの外周壁)沿いにrowが増加します(col=0固定)。画面上の左右ではなく、
  実際にどちらが南壁かで判断してください。
  ※2台構成の場合、このcol/rowは自機だけのローカル座標であり、eiffel.yamlのgrid設定で
  グローバル座標に変換される。
</div>
<div class="panel">
  <span id="target" style="font-size:1.3em; font-weight:bold;"></span>
</div>
<div class="panel">
  <button id="autoBtn" {auto_disabled}>OpenAIで自動推定</button>
  {auto_note}
  <span id="autoStatus"></span>
  <span id="autoChoice" hidden>
    <button id="retryBtn">再試行</button>
    <button id="manualBtn">手動でクリックする</button>
  </span>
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
let estimating = false;  // 自動推定の応答待ち。この間は手動操作と保存を受け付けない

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
    targetEl.textContent = `全ての点が揃いました (${{sequence.length}}/${{sequence.length}})。` +
      'マーカーの位置を確認してから保存してください';
    saveBtn.disabled = estimating;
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
  if (estimating || points.length >= sequence.length) return;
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

function setEstimating(on) {{
  estimating = on;
  ['autoBtn', 'undoBtn', 'clearBtn'].forEach(id => {{
    document.getElementById(id).disabled = on;
  }});
  updateTarget();
}}
async function autoEstimate() {{
  const statusEl = document.getElementById('autoStatus');
  const choiceEl = document.getElementById('autoChoice');
  choiceEl.hidden = true;
  statusEl.style.color = '';
  statusEl.textContent = '推定中... (最大1分ほどかかります)';
  setEstimating(true);
  try {{
    const d = await (await fetch('/calibration/auto', {{method: 'POST'}})).json();
    if (!d.ok) throw new Error(d.error);
    points = d.points;
    redraw(); renderTable();
    statusEl.textContent = '推定しました(未保存)。ずれている場合は再試行か手動クリックを選んでください。';
  }} catch (e) {{
    statusEl.style.color = '#f88';
    statusEl.textContent = '自動推定に失敗しました: ' + e.message;
  }} finally {{
    setEstimating(false);
    choiceEl.hidden = false;
  }}
}}
document.getElementById('autoBtn').addEventListener('click', autoEstimate);
document.getElementById('retryBtn').addEventListener('click', autoEstimate);
document.getElementById('manualBtn').addEventListener('click', () => {{
  points = []; redraw(); renderTable(); updateTarget();
  document.getElementById('autoChoice').hidden = true;
  document.getElementById('autoStatus').textContent = '';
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
    role = CONFIG["network"]["role"]
    interval_ms = int(_scan_interval_sec() * 1000)

    if role == "primary":
        with STATE_LOCK:
            peer = STATE["peer"]
        peer_status = (f"2号機から受信中(最終受信 {peer['last_update']})" if peer["last_update"]
                       else "2号機からの受信待ち...")
        return _page(f"""
<div class="panel"><p>{peer_status}</p></div>
{_walls_lock_panel()}
<div class="panel">
  <p>統合結果(1号機+2号機、模式図):</p>
  <img id="combined" src="/combined.jpg" style="max-width:90vw;">
</div>
<div class="panel">
  <p>1号機カメラ映像:</p>
  <img id="preview" src="/preview.jpg" style="max-width:60vw;">
</div>
<script>
const combined = document.getElementById('combined');
const preview = document.getElementById('preview');
function refresh() {{
  const t = Date.now();
  combined.src = '/combined.jpg?t=' + t;
  preview.src = '/preview.jpg?t=' + t;
}}
setInterval(refresh, {interval_ms});
refresh();
</script>
""")

    if role == "secondary":
        with STATE_LOCK:
            peer_addr = STATE["peer_addr"]
            send_error = STATE["peer_send_error"]
        if peer_addr:
            conn_status = f"1号機に送信中 ({peer_addr[0]}:{peer_addr[1]})"
        else:
            conn_status = "1号機をzeroconfで探索中..."
        if send_error:
            conn_status += f"<br><small style='color:#f88'>直近の送信エラー: {send_error}</small>"
        return _page(f"""
<div class="panel"><p>{conn_status}</p></div>
{_walls_lock_panel()}
<div class="panel">
  <img id="preview" src="/preview.jpg" style="max-width:90vw;">
</div>
<script>
const preview = document.getElementById('preview');
function refresh() {{
  preview.src = '/preview.jpg?t=' + Date.now();
}}
setInterval(refresh, {interval_ms});
refresh();
</script>
""")

    # role == "standalone"
    return _page(f"""
{_walls_lock_panel()}
<div class="panel">
  <img id="preview" src="/preview.jpg" style="max-width:90vw;">
</div>
<script>
const preview = document.getElementById('preview');
function refresh() {{
  preview.src = '/preview.jpg?t=' + Date.now();
}}
setInterval(refresh, {interval_ms});
refresh();
</script>
""")


@app.route("/calibration/start", methods=["POST"])
def calibration_start():
    with CAMERA_LOCK:
        with STATE_LOCK:
            was_scanning = STATE["mode"] == "scanning"
        try:
            # スキャンスレッドがカメラを開いたままだと撮影できないので、先に解放させる。
            _stop_scanning()
            img = maze_scan.capture_photo()
            undistorted = maze_scan._undistort(img, INTRINSICS_PATH)
            calib_jpeg = _jpeg_bytes(undistorted)
        except (Exception, SystemExit) as e:  # _undistort は SystemExit を送出することがある
            app.logger.exception("キャリブレーション用の撮影に失敗しました")
            if was_scanning:
                _start_scanning()
            return _page(f"<p style='color:#f88'>撮影に失敗しました: {escape(str(e))}</p>"
                         "<a class='button' href='/'>戻る</a>"), 500
        CALIB_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(CALIB_IMAGE_PATH), undistorted)
        with STATE_LOCK:
            STATE["calib_jpeg"] = calib_jpeg
            STATE["mode"] = "calibrate"
    return redirect("/")


@app.route("/calibration/skip", methods=["POST"])
def calibration_skip():
    if not HOMOGRAPHY_PATH.exists():
        return redirect("/")
    with CAMERA_LOCK:
        _start_scanning()
    return redirect("/")


@app.route("/calibration/auto", methods=["POST"])
def calibration_auto():
    """基準点をOpenAI APIで推定して返す。保存はしない(保存は /calibration/save だけが行う)。"""
    with STATE_LOCK:
        mode = STATE["mode"]
        data = STATE["calib_jpeg"]
    if mode != "calibrate" or data is None:
        return jsonify(ok=False, error="キャリブレーション中ではありません"), 409
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    try:
        points = eiffel_autocalib.estimate_points(
            img, CONFIG["calibration"]["points"], CONFIG["calibration"]["plane_height_mm"],
            mirrored=CONFIG["grid"]["col_direction"] == -1)
    except eiffel_autocalib.AutoCalibError as e:
        return jsonify(ok=False, error=str(e)), 502
    return jsonify(ok=True, points=points)


@app.route("/calibration/image")
def calibration_image():
    with STATE_LOCK:
        data = STATE["calib_jpeg"]
    if data is None:
        return Response(status=404)
    # 撮り直しても同じURLなので、古い画像がブラウザに残らないようにする。
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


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

    with CAMERA_LOCK:
        _start_scanning()
    return jsonify(ok=True)


@app.route("/preview.jpg")
def preview_jpg():
    with STATE_LOCK:
        data = STATE["latest_preview_jpeg"]
    if data is None:
        return Response(status=404)
    return Response(data, mimetype="image/jpeg")


@app.route("/combined.jpg")
def combined_jpg():
    if CONFIG["network"]["role"] != "primary":
        return Response(status=404)
    return Response(_jpeg_bytes(_build_schematic(_combined_result())), mimetype="image/jpeg")


@app.route("/peer/update", methods=["POST"])
def peer_update():
    """network.role: primary が2号機から検出結果(グローバル座標変換済み)を受け取る。"""
    if CONFIG["network"]["role"] != "primary":
        return jsonify(ok=False, error="このユニットは1号機(primary)ではありません"), 403
    data = request.get_json(force=True, silent=True) or {}
    cells = data.get("cells")
    if cells is None:
        return jsonify(ok=False, error="cellsがありません"), 400
    with STATE_LOCK:
        STATE["peer"] = {
            "cells": cells,
            "balls": data.get("balls", []),
            "last_update": data.get("last_update"),
            "received": time.monotonic(),
        }
        # 固定した値で上書き済みのcellsは、多数決に使わない。
        if STATE["walls_vote"] is not None and data.get("cells_lock_id") is None:
            STATE["walls_vote"]["peer"].append(cells)
        lock = STATE["walls_lock"]
    reply = {"ok": True, "walls_lock_id": lock["id"] if lock else None}
    if lock and data.get("walls_lock_id") != lock["id"]:
        reply["walls_lock"] = _lock_to_json(lock)
    return jsonify(reply)


def _change_walls_lock(change):
    if CONFIG["network"]["role"] == "secondary":
        return jsonify(ok=False, error="壁の固定/解除は1号機で行ってください"), 409
    if not WALLS_LOCK_MUTEX.acquire(blocking=False):
        return jsonify(ok=False, error="壁の固定/解除を処理中です"), 409
    try:
        lock = change()
    except WallsLockError as e:
        return jsonify(ok=False, error=str(e)), 409
    except OSError as e:
        return jsonify(ok=False, error=f"固定状態を保存できませんでした: {e}"), 500
    finally:
        WALLS_LOCK_MUTEX.release()
    return jsonify(ok=True, walls_locked=lock is not None,
                   walls_locked_at=lock["locked_at"] if lock else None)


@app.route("/walls/lock", methods=["POST"])
def walls_lock():
    """壁を固定する。多数決に必要なフレームが揃うまで応答を返さない。"""
    return _change_walls_lock(_lock_walls)


@app.route("/walls/unlock", methods=["POST"])
def walls_unlock():
    """壁の固定を解除する(固定していなければ何も変わらない)。"""
    return _change_walls_lock(lambda: _set_walls_lock(None))


@app.route("/status.json")
def status_json():
    role = CONFIG["network"]["role"]
    with STATE_LOCK:
        result = STATE["latest_result"]
        balls = STATE["latest_balls"]
        last_update = STATE["last_update"]
        last_error = STATE["last_error"]
        lock = STATE["walls_lock"]
    lock_info = {"walls_locked": lock is not None,
                 "walls_locked_at": lock["locked_at"] if lock else None}
    if result is None:
        return jsonify(ready=False, last_error=last_error, role=role, **lock_info)
    cells = result["cells"]
    if lock:  # 固定した直後の、まだ固定前の検出結果が残っている間も固定した壁を返す
        cells = maze_scan.apply_fixed_walls(cells, _to_local_edges(lock["edges"]))
    payload = dict(ready=True, frame_seq=STATE["frame_seq"], last_update=last_update, last_error=last_error, role=role,
                    maze_cols=result["maze_cols"], maze_rows=result["maze_rows"],
                    threshold=result["threshold"], balls=balls, cells=cells, **lock_info)
    if role == "primary":
        payload["combined"] = _combined_result()
    elif role == "secondary":
        with STATE_LOCK:
            peer_addr = STATE["peer_addr"]
            peer_send_error = STATE["peer_send_error"]
        payload["peer_connected"] = peer_addr is not None
        payload["peer_addr"] = f"{peer_addr[0]}:{peer_addr[1]}" if peer_addr else None
        payload["peer_send_error"] = peer_send_error
    return jsonify(payload)


def _setup_network(role, service_type, port):
    """
    role に応じてzeroconfを起動する。戻り値のZeroconfインスタンスは、参照が切れると
    公開/探索が止まってしまうため、呼び出し側(main())で変数に保持し続けること。
    """
    if role == "primary":
        instance_name = f"eiffel-primary-{socket.gethostname()}"
        zc = eiffel_net.advertise_primary(service_type, instance_name, port)
        print(f"1号機として zeroconf に公開しました (service_type={service_type})")
        return zc

    if role == "secondary":
        def on_found(ip, p):
            with STATE_LOCK:
                STATE["peer_addr"] = (ip, p)
            print(f"1号機を発見しました: {ip}:{p}")

        zc = eiffel_net.discover_primary(service_type, on_found)
        print(f"2号機として1号機をzeroconfで探索中... (service_type={service_type})")
        threading.Thread(target=_peer_sender_loop, daemon=True).start()
        return zc

    return None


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
    role = CONFIG["network"]["role"]
    STATE["cols"] = cols
    STATE["rows"] = rows
    _restore_walls_lock()

    print(f"設定ファイル: {args.config}")
    print(f"迷路サイズ: {cols} x {rows}  役割: {role}")
    print(f"スキャン: {CONFIG['scan']['fps']} FPS  "
          f"基準点: {len(CONFIG['calibration']['points'])}点 "
          f"(高さ {CONFIG['calibration']['plane_height_mm']}mm)")
    print(f"http://<このRaspberry Piのアドレス>:{port}/ をブラウザで開いてください。")

    # zc_handle への参照は保持し続ける必要がある(GCされるとzeroconfの公開/探索が止まる)。
    zc_handle = _setup_network(role, CONFIG["network"]["service_type"], port)  # noqa: F841

    # スキャン中はブラウザがプレビュー画像を待機なしで連続取得するため、リクエストごとの
    # アクセスログが大量に出て高速化の妨げになる。アクセスログだけ抑制する。
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    app.run(host=host, port=port, threaded=True)


if __name__ == "__main__":
    main()
