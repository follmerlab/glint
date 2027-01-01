"""PeakFinderV4 contracts that hold on the CPU (numpy + scipy) path, so they run in CI without a GPU:

    python -m pytest experiments/xtc_bridge/test_pfv4_cpu.py        # any python with numpy + scipy (+ pytest)

hipar/jungfrau-gpu-calib review (CODE_REVIEW M10 / m11): the CCL label capacity is derived from the frame geometry in
one place; find() always carries `panel` when row_period is set, also with no peaks; the optional (panel, y, x)
lexsort makes two finders' outputs identical arrays; the per-frame overflow read is False off the GPU; and the
frozen-gain diagnostic counts pattern-10 pixels the finder's mask keeps."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from glint import peakfinder_v4 as pf  # noqa: E402
import gpu_calib_jungfrau as gj  # noqa: E402

KW = dict(min_pix=3, son_min=5.0, thr_high=8.0, thr_low=4.0)


def blob(amp, size=2):
    dy, dx = np.mgrid[-size:size + 1, -size:size + 1]
    return (amp * np.exp(-(dy ** 2 + dx ** 2) / 1.5)).astype(np.float32)


def stacked_frame(nseg=3, H=40, W=48, pitch=49, peaks=((0, 10, 12), (1, 20, 30), (2, 5, 40), (1, 33, 8))):
    rng = np.random.RandomState(1)
    img = np.zeros((nseg * pitch, W), np.float32)
    good = np.zeros((nseg * pitch, W), bool)
    for p in range(nseg):
        img[p * pitch:p * pitch + H] = rng.normal(100.0, 1.0, (H, W)).astype(np.float32)
        good[p * pitch:p * pitch + H] = True
    for p, y, x in peaks:
        img[p * pitch + y - 2:p * pitch + y + 3, x - 2:x + 3] += blob(300.0)
    return img, good, pitch


def test_ccl_capacity_is_derived_from_the_frame_geometry_in_one_place():
    assert pf.ccl_capacity_for(512) == pf.CCL_LABELS_PER_PANEL == 65536
    assert pf.ccl_capacity_for(32 * 521, row_period=521) == 32 * 65536
    assert pf.ccl_capacity_for(100, row_period=0) == 65536
    f = pf.PeakFinderV4(shape=(3 * 49, 48), row_period=49, **KW)
    assert f._ccl_C == 3 * 65536
    assert pf.PeakFinderV4(shape=(10, 10), ccl_capacity=7, **KW)._ccl_C == 7      # explicit override (tests)


def test_find_carries_panel_when_row_period_is_set_also_without_peaks():
    img, good, pitch = stacked_frame(peaks=())
    f = pf.PeakFinderV4(good, row_period=pitch, **KW)
    out = f.find(img)
    assert out["x"].size == 0 and "panel" in out and out["panel"].size == 0
    assert "panel" not in pf.PeakFinderV4(np.ones((8, 8), bool), **KW).find(np.full((8, 8), 100.0, np.float32))


def test_find_reports_panel_local_rows_and_the_panel_on_a_stack():
    img, good, pitch = stacked_frame()
    out = pf.PeakFinderV4(good, row_period=pitch, **KW).find(img)
    got = sorted(zip(out["panel"].tolist(), np.rint(out["y"]).astype(int).tolist(), np.rint(out["x"]).astype(int).tolist()))
    assert got == [(0, 10, 12), (1, 20, 30), (1, 33, 8), (2, 5, 40)]


def test_sort_output_orders_peaks_by_panel_row_column_and_is_off_by_default(monkeypatch):
    img, good, pitch = stacked_frame()
    monkeypatch.delenv("GLINT_PF_SORT", raising=False)
    plain = pf.PeakFinderV4(good, row_period=pitch, **KW)
    assert plain._sort is False
    out = pf.PeakFinderV4(good, row_period=pitch, sort_output=True, **KW).find(img)
    keys = list(zip(out["panel"].tolist(), out["y"].tolist(), out["x"].tolist()))
    assert keys == sorted(keys) and len(keys) == 4
    # the env switch, and the sort keeps every column aligned (the same peak keeps its intensity)
    monkeypatch.setenv("GLINT_PF_SORT", "1")
    env = pf.PeakFinderV4(good, row_period=pitch, **KW)
    assert env._sort is True
    a, b = env.find(img), plain.find(img)
    for k in ("x", "y", "intensity", "snr", "npix", "panel"):
        assert sorted(a[k].tolist()) == sorted(b[k].tolist()), k
    pa = {(p, round(y), round(x)): i for p, y, x, i in zip(a["panel"], a["y"], a["x"], a["intensity"])}
    pb = {(p, round(y), round(x)): i for p, y, x, i in zip(b["panel"], b["y"], b["x"], b["intensity"])}
    assert pa == pb


def test_overflow_take_is_false_on_the_cpu_path_and_counts_nothing():
    img, good, pitch = stacked_frame()
    f = pf.PeakFinderV4(good, row_period=pitch, **KW)
    f.find(img)
    assert f.ccl_overflow_take() is False and f.last_overflow is False and f.ccl_overflow_frames == 0


def test_frozen_unmasked_counts_pattern_10_pixels_the_finders_mask_keeps():
    raw = np.zeros((2, 4, 4), np.uint16)
    raw[0, 0, 0] = (2 << 14) | 123          # frozen, kept by the mask
    raw[0, 1, 1] = (2 << 14) | 5            # frozen, masked out
    raw[1, 2, 2] = (3 << 14) | 5            # gain 2 (pattern 11), not frozen
    raw[1, 3, 3] = (1 << 14) | 5            # gain 1
    good = np.ones((2, 4, 4), bool)
    good[0, 1, 1] = False
    assert gj.frozen_unmasked(raw, good) == 1
    assert gj.frozen_unmasked(raw, np.ones_like(good)) == 2
