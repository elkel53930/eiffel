"""
壁固定モード(壁は固定し、ボール位置だけを更新する)のテスト。

固定状態のファイルは必ず一時ディレクトリに書く(実データのmaze_calib/には触れない)。

実行: venv/bin/python -m unittest discover tests
"""

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import eiffel  # noqa: E402
import maze_scan  # noqa: E402

ROOT = Path(eiffel.__file__).parent


def cells_from(edges, cols, rows=8, invalid=()):
    out = []
    for r in range(rows):
        for c in cols:
            keys = maze_scan.cell_edges(c, r)
            out.append({"col": c, "row": r,
                        "walls": {s: edges.get(k, False) and k not in invalid
                                  for s, k in keys.items()},
                        "walls_valid": {s: k not in invalid for s, k in keys.items()}})
    return out


def edges_of(cells):
    return {k: c["walls"][s] for c in cells
            for s, k in maze_scan.cell_edges(c["col"], c["row"]).items()}


def pattern():
    """ルールと矛盾しない、適当な壁配置(16x8)。"""
    edges = {k: (k[1] * 3 + k[2] * 5 + (k[0] == "v")) % 4 == 0 for k in maze_scan.all_edges(16, 8)}
    edges.update(maze_scan.rule_walls(16, 8))
    return edges


class WallsLockTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "walls_lock.json"
        self.primary = eiffel.load_config(ROOT / "eiffel.yaml")
        self.secondary = eiffel.load_config(ROOT / "eiffel_2.yaml")
        self.truth = pattern()
        for name, value in (("WALLS_LOCK_PATH", self.path), ("CONFIG", self.primary),
                            ("LOCK_VOTE_FRAMES", 5), ("LOCK_TIMEOUT_SEC", 5),
                            ("STATE", dict(eiffel.STATE, mode="scanning"))):
            p = mock.patch.object(eiffel, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.client = eiffel.app.test_client()

    def post_peer(self, cells, balls=(), **extra):
        resp = eiffel.app.test_client().post(
            "/peer/update", json={"cells": cells, "balls": list(balls), "last_update": "t", **extra})
        self.assertEqual(resp.status_code, 200)
        return resp.get_json()

    def lock(self, own_frames, peer_frames, locked_peer_frames=()):
        """固定をHTTPで要求し、集計が始まったら両ユニットのフレームを流し込む。"""
        def feed():
            while True:
                with eiffel.STATE_LOCK:
                    vote = eiffel.STATE["walls_vote"]
                    if vote is not None:
                        vote["own"].extend(own_frames)
                        break
                time.sleep(0.01)
            for cells in locked_peer_frames:
                self.post_peer(cells, cells_lock_id="old")
            for cells in peer_frames:
                self.post_peer(cells)
        t = threading.Thread(target=feed)
        t.start()
        resp = self.client.post("/walls/lock")
        t.join()
        return resp

    def lock_truth(self):
        resp = self.lock([cells_from(self.truth, range(8))] * 5,
                         [cells_from(self.truth, range(8, 16))] * 5)
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.get_json()

    def test_majority_then_only_balls_change(self):
        wrong = {k: not w for k, w in self.truth.items()}
        own = [cells_from(e, range(8)) for e in (wrong, self.truth, self.truth, wrong, self.truth)]
        peer = [cells_from(self.truth, range(8, 16))] * 5
        # 固定値で上書き済みのフレームは多数決に入らない
        resp = self.lock(own, peer, [cells_from(wrong, range(8, 16))] * 5)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertTrue(resp.get_json()["walls_locked"])

        ball = {"col": 9, "row": 3, "yellow_frac": 0.5}
        self.post_peer(cells_from(wrong, range(8, 16)), [ball])
        with eiffel.STATE_LOCK:
            eiffel.STATE["latest_result"] = {
                "maze_cols": 8, "maze_rows": 8, "threshold": 0, "cells": cells_from(wrong, range(8))}
            eiffel.STATE["latest_result_global"] = {"cells": cells_from(wrong, range(8))}
        status = self.client.get("/status.json").get_json()
        self.assertTrue(status["walls_locked"])
        self.assertTrue(status["walls_locked_at"])
        self.assertEqual(edges_of(status["combined"]["cells"]), self.truth)
        self.assertEqual(edges_of(status["cells"]), eiffel._to_local_edges(self.truth))
        self.assertEqual(status["combined"]["balls"], [ball])
        self.assertFalse(status["combined"]["peer_stale"])

    def test_undetected_edge_is_error(self):
        hidden = ("h", 3, 6)
        resp = self.lock([cells_from(self.truth, range(8), invalid={hidden})] * 5,
                         [cells_from(self.truth, range(8, 16))] * 5)
        self.assertEqual(resp.status_code, 409)
        self.assertIn("(3,6)の南", resp.get_json()["error"])
        self.assertIsNone(eiffel.STATE["walls_lock"])
        self.assertIsNone(eiffel.STATE["walls_vote"])
        self.assertFalse(self.path.exists())

    def test_seam_disagreement_is_error(self):
        flipped = dict(self.truth)
        flipped[("v", 8, 3)] = not flipped[("v", 8, 3)]
        resp = self.lock([cells_from(self.truth, range(8))] * 5,
                         [cells_from(flipped, range(8, 16))] * 5)
        self.assertEqual(resp.status_code, 409)
        self.assertIn("(8,3)の西", resp.get_json()["error"])

    def test_missing_peer_is_error(self):
        with mock.patch.object(eiffel, "LOCK_TIMEOUT_SEC", 0.2):
            resp = self.lock([cells_from(self.truth, range(8))] * 5, [])
        self.assertEqual(resp.status_code, 409)
        self.assertIn("2号機 0/5", resp.get_json()["error"])

    def test_rejected_when_not_scanning_or_already_locked(self):
        eiffel.STATE["mode"] = "ask"
        self.assertEqual(self.client.post("/walls/lock").status_code, 409)
        eiffel.STATE["mode"] = "scanning"
        self.lock_truth()
        self.assertEqual(self.client.post("/walls/lock").status_code, 409)

    def test_restore_and_unlock(self):
        self.lock_truth()
        saved = eiffel.STATE["walls_lock"]
        eiffel.STATE["walls_lock"] = None
        eiffel._restore_walls_lock()
        self.assertEqual(eiffel.STATE["walls_lock"], saved)

        self.assertFalse(self.client.post("/walls/unlock").get_json()["walls_locked"])
        self.assertFalse(self.path.exists())
        self.assertFalse(self.client.get("/status.json").get_json()["walls_locked"])
        self.lock_truth()  # 取り直せる

    def test_broken_file_starts_unlocked(self):
        self.lock_truth()
        good = json.loads(self.path.read_text())
        eiffel.STATE["walls_lock"] = None
        for text in ("{", "[]", json.dumps(dict(good, edges=good["edges"][1:]))):
            self.path.write_text(text)
            eiffel._restore_walls_lock()
            self.assertIsNone(eiffel.STATE["walls_lock"])

    def test_secondary_follows_primary(self):
        self.lock_truth()
        cells = cells_from(self.truth, range(8, 16))
        reply = self.post_peer(cells)
        lock_id = reply["walls_lock_id"]
        self.assertNotIn("walls_lock", self.post_peer(cells, walls_lock_id=lock_id))

        secondary_state = dict(eiffel.STATE, walls_lock=None)
        with mock.patch.object(eiffel, "CONFIG", self.secondary), \
                mock.patch.object(eiffel, "STATE", secondary_state):
            self.path.unlink()
            eiffel._follow_primary_lock({"ok": True})  # 旧バージョンの1号機
            self.assertIsNone(secondary_state["walls_lock"])
            eiffel._follow_primary_lock(reply)
            self.assertEqual(secondary_state["walls_lock"]["edges"], self.truth)
            self.assertTrue(self.path.exists())
            # ローカルに変換してグローバルに戻すと元に一致する
            local = eiffel._to_local_edges(self.truth)
            self.assertEqual(set(local), maze_scan.all_edges(8, 8))
            back = eiffel._to_global(cells_from(local, range(8)), [], self.secondary["grid"])[0]
            self.assertEqual(edges_of(back), edges_of(cells))
            self.assertEqual(self.client.post("/walls/unlock").status_code, 409)
            eiffel._follow_primary_lock({"ok": True, "walls_lock_id": None})
            self.assertIsNone(secondary_state["walls_lock"])
            self.assertFalse(self.path.exists())

    def test_stale_peer_balls_are_dropped(self):
        self.post_peer(cells_from(self.truth, range(8, 16)), [{"col": 9, "row": 3, "yellow_frac": 1}])
        self.assertEqual(len(eiffel._combined_result()["balls"]), 1)
        eiffel.STATE["peer"]["received"] -= eiffel.PEER_STALE_SEC + 1
        combined = eiffel._combined_result()
        self.assertEqual(combined["balls"], [])
        self.assertTrue(combined["peer_stale"])

    def test_pages(self):
        self.assertIn("/walls/lock", self.client.get("/").text)
        self.lock_truth()
        self.assertIn("/walls/unlock", self.client.get("/").text)
        with mock.patch.object(eiffel, "CONFIG", self.secondary):
            html = self.client.get("/").text
        self.assertIn("固定中", html)
        self.assertNotIn("wallsBtn", html)


if __name__ == "__main__":
    unittest.main()
