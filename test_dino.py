"""Regression tests for the DINO.mp4 backend. DINO_SOURCE enables a real build."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import codec
import dino_bench
import dino_schedule
import multislice


class SliceTests(unittest.TestCase):
    def test_motion(self):
        for delta in (-2048, -16, -1, 0, 1, 16, 2048):
            self.assertEqual(multislice.motion(delta), codec.se(4 * delta))

    def test_runs(self):
        self.assertEqual(multislice.strips(0, 0, 0, 0, "00100"), ("", 31))
        bits, skip = multislice.strips(0, 0, -128, 16, "00100")
        step = codec.ue(7) + "00100" + "11" + codec.se(-512) + codec.se(64) + "1"
        self.assertEqual((bits, skip), (step * 3, 7))

    def test_all_lanes_required(self):
        rows = [bytes([v]) for v in range(6)]
        digest = hashlib.sha256(b"".join(rows)).hexdigest()
        published = {"z": {"sha256": digest}}
        with patch.dict(sys.modules, {"run": SimpleNamespace(tasks={"features": "z"})}):
            for shift in range(6):
                out = {"features": rows[shift:] + rows[:shift]}
                dino_bench.check(out, shift, published, "features")
            for wrong in ({}, {"features": rows[:-1]}, {"features": rows[:1] * 6}):
                with self.assertRaises(ValueError):
                    dino_bench.check(wrong, 0, published, "features")

    def test_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                dino_schedule.compile_model(Path(tmp), Path(tmp), ())


@unittest.skipUnless(os.getenv("DINO_SOURCE"), "requires the pinned DINO.mp4 checkout")
class PhotoTests(unittest.TestCase):
    def test_full_build(self):
        source = Path(os.environ["DINO_SOURCE"]).resolve()
        published = json.loads((source / "Results/verify-photo.json").read_text())
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sys, "path", [str(source), *sys.path]),
        ):
            folder = Path(tmp) / "model"
            dino_schedule.compile_model(source, folder, dino_schedule.HEADS)
            import atlas
            import extract
            import run

            self.assertEqual(len(atlas.positions(True)), 120)
            program = run.Program(folder)
            movie = folder / "Photos.mp4"
            self.assertEqual(
                hashlib.sha256(movie.read_bytes()).hexdigest(),
                "a972edf8f6af3866ada2f208da2172e1904e586d5cbeadfcb0e2f10596cf345e",
            )
            self.assertEqual(program.available["z"]["frame"], 1991)
            self.assertEqual(program.available["macro"]["frame"], 5496)
            with np.load(source / "Compiler/inputs.npz", allow_pickle=False) as z:
                photos = [x.tobytes() for x in z["x"]]
            out = program.predict(photos[2:] + photos[:2], "all")
            dino_bench.check(out, 2, published, "all")

            # The photo runner skips the 32-channel intermediate scene scores.
            scores = program.available["logits"]
            frame = scores["frame"]
            data = extract.collect(movie, [frame], False, 8)[frame]
            raw = b"".join(
                extract.unpack(data, i, scores["locations"], True) for i in range(6)
            )
            # Reassemble the four subpixel locations per class into the
            # published [batch, 56, 112, 8] score tensor.
            tiles = np.frombuffer(raw, np.uint8).reshape(6, 28, 56, 8, 2, 2)
            logits = tiles.transpose(0, 1, 4, 2, 5, 3).reshape(6, 56, 112, 8)
            self.assertEqual(
                hashlib.sha256(logits.tobytes()).hexdigest(),
                published["logits"]["sha256"],
            )


if __name__ == "__main__":
    unittest.main()
