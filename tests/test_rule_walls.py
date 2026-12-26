"""
競技ルールで決まっている壁が、検出結果によらず常に成立することのテスト。

実行: venv/bin/python -m unittest discover tests
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import eiffel  # noqa: E402
import maze_scan  # noqa: E402

ROOT = Path(eiffel.__file__).parent
CORNERS = {
    (0, 0): {"N": False, "E": True, "S": True, "W": True},
    (15, 0): {"N": False, "E": True, "S": True, "W": True},
    (0, 7): {"N": True, "E": True, "S": False, "W": True},
    (15, 7): {"N": True, "E": True, "S": False, "W": True},
}


def detect(config, red):
    """全面が赤(全辺が壁と判定) or 全面が灰色(全辺が壁なしと判定)の画像を検出にかける。"""
    img = np.full((860, 860, 3), (0, 0, 255) if red else (90, 90, 90), dtype=np.uint8)
    with mock.patch.object(eiffel, "CONFIG", config):
        fixed = eiffel._local_rule_walls()
    result = maze_scan.detect_maze(
        None, output_json=None, output_preview=None, verbose=False, threshold=100,
        warped_data=(img, 8, 8, 100, 0.3), fixed_walls=fixed)
    return eiffel._to_global(result["cells"], [], config["grid"])[0]


class RuleWallsTest(unittest.TestCase):
    def setUp(self):
        self.primary = eiffel.load_config(ROOT / "eiffel.yaml")
        self.secondary = eiffel.load_config(ROOT / "eiffel_2.yaml")

    def check(self, cells, detected):
        """ルールの辺はルール通り、それ以外の辺は検出値detectedのままであること。"""
        cell_map = {(c["col"], c["row"]): c for c in cells}
        for (c, r), cell in cell_map.items():
            expected = {"N": r == 7 or detected, "S": r == 0 or detected,
                        "W": c == 0 or detected, "E": c == 15 or detected}
            # 四隅のマスと、その辺を共有する隣のマス
            for (cc, cr), walls in CORNERS.items():
                if (c, r) == (cc, cr):
                    expected = walls
                for side, opp, dc, dr in (("N", "S", 0, 1), ("S", "N", 0, -1),
                                          ("E", "W", 1, 0), ("W", "E", -1, 0)):
                    if (c, r) == (cc + dc, cr + dr):
                        expected[opp] = walls[side]
            self.assertEqual(cell["walls"], expected, (c, r))
        for pos in CORNERS:
            if pos in cell_map:
                self.assertTrue(all(cell_map[pos]["walls_valid"].values()))

    def test_each_unit(self):
        for config in (self.primary, self.secondary):
            for red in (True, False):
                with self.subTest(role=config["network"]["role"], red=red):
                    cells = detect(config, red)
                    self.assertEqual(len(cells), 64)
                    self.check(cells, red)

    def combined(self, own, peer):
        state = {"latest_result_global": own and {"cells": own}, "latest_balls_global": [],
                 "peer": {"cells": peer, "balls": [], "last_update": None}}
        with mock.patch.object(eiffel, "CONFIG", self.primary), \
                mock.patch.dict(eiffel.STATE, state):
            return eiffel._combined_result()["cells"]

    def test_combined_without_any_data(self):
        cells = self.combined(None, None)
        self.assertEqual(len(cells), 128)
        self.check(cells, False)

    def test_combined_overrides_received_cells_without_mutating(self):
        def full(cols):
            return [{"col": c, "row": r, "walls": dict.fromkeys("NESW", True),
                     "walls_valid": dict.fromkeys("NESW", True)} for r in range(8) for c in cols]
        own, peer = full(range(8)), full(range(8, 16))
        self.check(self.combined(own, peer), True)
        self.assertEqual((own, peer), (full(range(8)), full(range(8, 16))))

    def test_other_sizes_only_fix_perimeter(self):
        fixed = maze_scan.rule_walls(8, 8)
        self.assertEqual(len(fixed), 32)
        self.assertTrue(all(fixed.values()))


if __name__ == "__main__":
    unittest.main()
