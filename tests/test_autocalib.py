"""
自動キャリブレーションと、スキャン中の再キャリブレーションのテスト。実機・外部APIは使わない。

    venv/bin/python -m unittest discover -s tests -v

キャリブレーション成果物はgit管理外で復元できないため、書き込み先は必ず一時ディレクトリにする。
"""

import base64
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import eiffel  # noqa: E402
import eiffel_autocalib as ac  # noqa: E402

POINTS = [[0, 2], [0, 4], [2, 0], [4, 4]]
IMG = np.zeros((2592, 4608, 3), dtype=np.uint8)
SENT_W, SENT_H = 1365, 768


def reply(points, prefix="", suffix=""):
    text = prefix + json.dumps({"points": points}) + suffix
    return 200, json.dumps({"choices": [{"message": {"content": text}}]}).encode()


def good_points():
    return [{"col": c, "row": r, "px": 100 + c * 50, "py": 200 + r * 50} for c, r in POINTS]


class EstimateTest(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("OPENAI_MODEL", None)
        p = mock.patch.object(ac, "_http_post", return_value=reply(good_points()))
        self.post = p.start()
        self.addCleanup(p.stop)

    def estimate(self, **kw):
        return ac.estimate_points(IMG, POINTS, 50, **kw)

    def sent(self):
        url, headers, body = self.post.call_args.args
        return url, headers, json.loads(body)

    def assert_fails(self, pattern):
        with self.assertRaisesRegex(ac.AutoCalibError, pattern):
            self.estimate()

    def test_request_and_scaling(self):
        result = self.estimate()
        url, headers, body = self.sent()
        self.assertEqual(url, ac.OPENAI_URL)
        self.assertEqual(headers["Authorization"], "Bearer sk-test")
        self.assertEqual(body["model"], "gpt-4o-mini")
        text, image = body["messages"][0]["content"]
        self.assertIn(f"幅{SENT_W}px、高さ{SENT_H}px", text["text"])
        self.assertIn("[0,2], [0,4], [2,0], [4,4]", text["text"])
        raw = base64.b64decode(image["image_url"]["url"].split(",", 1)[1])
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[:2], (SENT_H, SENT_W))
        self.assertEqual(result[0], {"col": 0, "row": 2,
                                     "px": round(100 * 4608 / SENT_W),
                                     "py": round(300 * 2592 / SENT_H)})

    def test_model_override(self):
        with mock.patch.dict(os.environ, {"OPENAI_MODEL": "other-model"}):
            self.estimate()
        self.assertEqual(self.sent()[2]["model"], "other-model")

    def test_axis_direction_flips_for_mirrored_unit(self):
        self.estimate()
        normal = self.sent()[2]["messages"][0]["content"][0]["text"]
        self.estimate(mirrored=True)
        mirrored = self.sent()[2]["messages"][0]["content"][0]["text"]
        self.assertIn("colは、手前の隅から画面右上", normal)
        self.assertIn("colは、手前の隅から画面左上", mirrored)

    def test_reorders_and_ignores_extra_points_and_text(self):
        extra = [{"col": 7, "row": 7, "px": 1, "py": 1}]
        self.post.return_value = reply(good_points()[::-1] + extra, "```json\n", "\n```")
        self.assertEqual([[p["col"], p["row"]] for p in self.estimate()], POINTS)

    def test_missing_point(self):
        self.post.return_value = reply(good_points()[:-1])
        self.assert_fails(r"\(4, 4\)")

    def test_bad_coordinates(self):
        for bad in (-1, 5000, float("nan")):
            with self.subTest(bad=bad):
                pts = good_points()
                pts[0]["px"] = bad
                self.post.return_value = reply(pts)
                self.assert_fails("範囲外")

    def test_duplicate_point(self):
        self.post.return_value = reply(good_points() + good_points()[:1])
        self.assert_fails("重複")

    def test_unreadable_responses(self):
        def content(c):
            return 200, json.dumps({"choices": [{"message": {"content": c}}]}).encode()
        for resp in ((200, b"not json"), (200, b"{}"), content(None), content("分かりません"),
                     content('{"points": [1]}'), content('{"points": null}')):
            with self.subTest(resp=resp):
                self.post.return_value = resp
                self.assert_fails(".")

    def test_api_errors(self):
        self.post.return_value = (429, b'{"error":{"message":"quota"}}')
        self.assert_fails("429.*quota")
        self.post.return_value = (500, b"<html>")
        self.assert_fails("500")
        self.post.side_effect = urllib.error.URLError("unreachable")
        self.assert_fails("接続できません")
        self.post.side_effect = TimeoutError("timed out")
        self.assert_fails("接続できません")

    def test_auth_error_hides_response_body(self):
        self.post.return_value = (401, b'{"error":{"message":"Incorrect key sk-te**st"}}')
        with self.assertRaises(ac.AutoCalibError) as cm:
            self.estimate()
        self.assertNotIn("sk-", str(cm.exception))

    def test_missing_key_does_not_call_api(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            self.assert_fails("OPENAI_API_KEY")
        self.post.assert_not_called()


class FakeCamera:
    """同時に2つ開くと失敗する、Picamera2の排他動作だけを真似たカメラ。"""
    opened = 0
    open_count = 0

    def __init__(self):
        if FakeCamera.opened:
            raise RuntimeError("Camera __init__ sequence did not complete.")
        FakeCamera.opened += 1
        FakeCamera.open_count += 1

    def capture_array(self):
        return np.full((90, 160, 3), 50, dtype=np.uint8)

    def close(self):
        time.sleep(0.05)
        FakeCamera.opened -= 1


class WebTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.homography = self.tmp / "homography.yaml"
        self.refpoints = self.tmp / "reference_points.json"
        intrinsics = self.tmp / "camera_intrinsics.yaml"
        intrinsics.touch()
        config = {k: dict(v) for k, v in eiffel.DEFAULT_CONFIG.items()}
        config["calibration"]["points"] = POINTS
        config["scan"]["fps"] = 100
        FakeCamera.opened = FakeCamera.open_count = 0
        self.scanned = threading.Event()

        def fake_detect(*a, **kw):
            self.scanned.set()
            return {"cells": [], "maze_cols": 8, "maze_rows": 8, "threshold": 0,
                    "preview_image": np.zeros((4, 4, 3), dtype=np.uint8)}

        for target, name, value in (
                (eiffel, "INTRINSICS_PATH", intrinsics),
                (eiffel, "HOMOGRAPHY_PATH", self.homography),
                (eiffel, "REFERENCE_POINTS_PATH", self.refpoints),
                (eiffel, "CALIB_IMAGE_PATH", self.tmp / "undistorted" / "calib.jpg"),
                (eiffel, "CONFIG", config),
                (eiffel, "STATE", dict(eiffel.STATE, mode="ask", calib_jpeg=None)),
                (eiffel, "SCAN", {"thread": None, "stop": None}),
                (eiffel.maze_scan, "open_camera", FakeCamera),
                (eiffel.maze_scan, "_undistort", lambda img, path: img),
                (eiffel.maze_scan, "warp_image", lambda *a, **kw: None),
                (eiffel.maze_scan, "detect_balls", lambda *a, **kw: []),
                (eiffel.maze_scan, "detect_maze", fake_detect)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        env = mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-secret"})
        env.start()
        self.addCleanup(env.stop)
        # LIFOで実行されるため、差し替えが戻る前にスキャンスレッドが止まる。
        self.addCleanup(eiffel._stop_scanning)
        eiffel.app.logger.disabled = True
        self.addCleanup(setattr, eiffel.app.logger, "disabled", False)
        self.client = eiffel.app.test_client()

    def start_scan(self):
        self.homography.touch()
        self.client.post("/calibration/skip")
        self.assertTrue(self.scanned.wait(5))

    def test_start_while_scanning_releases_camera(self):
        self.start_scan()
        self.assertEqual(FakeCamera.opened, 1)
        self.assertEqual(self.client.post("/calibration/start").status_code, 302)
        self.assertEqual(eiffel.STATE["mode"], "calibrate")
        self.assertEqual(FakeCamera.opened, 0)
        self.assertIsNone(eiffel.SCAN["thread"])

    def test_capture_failure_resumes_scan(self):
        self.start_scan()
        for error in (RuntimeError("<broken>"), SystemExit("aspect")):
            with self.subTest(error=error):
                with mock.patch.object(eiffel.maze_scan, "capture_photo", side_effect=error):
                    resp = self.client.post("/calibration/start")
                self.assertEqual(resp.status_code, 500)
                self.assertNotIn("<broken>", resp.text)
                self.assertEqual(eiffel.STATE["mode"], "scanning")
                self.scanned.clear()
                self.assertTrue(self.scanned.wait(5))

    def test_stop_timeout_keeps_scanning(self):
        self.start_scan()
        release = threading.Event()
        self.addCleanup(release.set)
        entered = threading.Event()

        def slow(*a, **kw):
            entered.set()
            release.wait(5)
        with mock.patch.object(eiffel.maze_scan, "warp_image", slow), \
                mock.patch.object(eiffel, "SCAN_STOP_TIMEOUT_SEC", 0.05):
            self.assertTrue(entered.wait(5))
            self.assertEqual(self.client.post("/calibration/start").status_code, 500)
        release.set()
        self.scanned.clear()
        self.assertTrue(self.scanned.wait(5))
        self.assertEqual(FakeCamera.open_count, 1)

    def test_repeated_skip_starts_one_scan(self):
        self.start_scan()
        self.client.post("/calibration/skip")
        self.assertEqual(FakeCamera.open_count, 1)

    def test_auto_does_not_save_until_human_saves(self):
        self.client.post("/calibration/start")
        pts = [{"col": 0, "row": 2, "px": 20, "py": 60}, {"col": 0, "row": 4, "px": 10, "py": 30},
               {"col": 2, "row": 0, "px": 100, "py": 70}, {"col": 4, "row": 4, "px": 90, "py": 20}]
        with mock.patch.object(ac, "_http_post", return_value=reply(pts)):
            data = self.client.post("/calibration/auto").get_json()
        self.assertEqual(data, {"ok": True, "points": pts})
        self.assertFalse(self.refpoints.exists())
        self.assertFalse(self.homography.exists())
        self.assertEqual(eiffel.STATE["mode"], "calibrate")

        saved = self.client.post("/calibration/save", json={"points": data["points"]})
        self.assertTrue(saved.get_json()["ok"])
        self.assertEqual(json.loads(self.refpoints.read_text())["points"], pts)
        self.assertTrue(self.homography.exists())
        self.assertTrue(self.scanned.wait(5))

    def test_auto_failure_then_retry(self):
        self.client.post("/calibration/start")
        good = [dict(p, px=1, py=1) for p in good_points()]
        with mock.patch.object(ac, "_http_post", side_effect=[(500, b""), reply(good)]):
            failed = self.client.post("/calibration/auto")
            self.assertEqual(failed.status_code, 502)
            self.assertFalse(failed.get_json()["ok"])
            self.assertTrue(self.client.post("/calibration/auto").get_json()["ok"])
        self.assertFalse(self.homography.exists())

    def test_auto_passes_mirrored_setting(self):
        self.client.post("/calibration/start")
        eiffel.CONFIG["grid"]["col_direction"] = -1
        with mock.patch.object(ac, "estimate_points", return_value=[]) as est:
            self.client.post("/calibration/auto")
        self.assertEqual(est.call_args.args[1], POINTS)
        self.assertTrue(est.call_args.kwargs["mirrored"])

    def test_auto_rejected_outside_calibration(self):
        with mock.patch.object(ac, "_http_post") as post:
            self.assertEqual(self.client.post("/calibration/auto").status_code, 409)
        post.assert_not_called()

    def test_page(self):
        self.client.post("/calibration/start")
        html = self.client.get("/").text
        self.assertIn('<button id="autoBtn" >', html)
        self.assertIn("retryBtn", html)
        self.assertIn("manualBtn", html)
        self.assertNotIn("sk-secret", html)
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            self.assertIn('<button id="autoBtn" disabled>', self.client.get("/").text)


if __name__ == "__main__":
    unittest.main()
