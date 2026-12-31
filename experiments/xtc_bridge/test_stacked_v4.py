"""_StackedFinderV4 against _PanelFinders: the same peaks, on synthetic multi-panel frames (cupy + GPU).

    python test_stacked_v4.py            # needs cupy + a GPU

Frames: Gaussian noise on a 2000 ADU pedestal, blobs planted in panel interiors AND on panel borders
(row 0, row H-1, column 0, column W-1, the corners), a masked hot pixel beside a peak, two blobs in
mirror positions on the last rows of panel p and the first rows of panel p+1 (which must stay two peaks),
and a panel whose background is 10x brighter than its stack neighbour (a mixed ring would show here).
Both CCL paths (GLINT_PF_CCL 1 and 0), the minimum gap (window_radius) and the default (2r+1), the
calibrator-writes-into-the-buffer path (is_own), and a too-small gap being refused. Then a timing on a
Jungfrau-16M-sized frame, panel vs stacked.
"""
from __future__ import annotations

import os, sys, time
import numpy as np

os.environ.setdefault("GLINT_PF_CCL", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cupy as cp
import xtc_core

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}{'' if cond else '  <- ' + str(detail)}")
    if not cond:
        FAILS.append(name)


PeakFinderV4 = xtc_core.load_peakfinder_v4().PeakFinderV4
KW = dict(min_pix=xtc_core.PF_MIN_PIX, son_min=xtc_core.PF_SON_MIN, thr_high=xtc_core.PF_THR_HIGH,
          thr_low=xtc_core.PF_THR_LOW)


def blob(amp, size=3):
    dy, dx = np.mgrid[-size:size + 1, -size:size + 1]
    return (amp * np.exp(-(dy ** 2 + dx ** 2) / 2.0)).astype(np.float32)


def add_blob(frame, p, s, f, amp):
    """Plant a blob centred at (s, f), clipped at the panel edge (so border peaks are half blobs)."""
    b = blob(amp); k = b.shape[0] // 2
    H, W = frame.shape[1:]
    s0, s1 = max(0, s - k), min(H, s + k + 1); f0, f1 = max(0, f - k), min(W, f + k + 1)
    frame[p, s0:s1, f0:f1] += b[s0 - (s - k):s1 - (s - k), f0 - (f - k):f1 - (f - k)]


def make_frame(nseg, H, W, rng, ped=2000.0, sig=20.0):
    frame = (ped + sig * rng.standard_normal((nseg, H, W))).astype(np.float32)
    good = np.ones((nseg, H, W), bool)
    frame[1] += 9 * ped                                           # a bright panel next to a dim one
    for p in range(nseg):
        for _ in range(6):                                         # interior peaks
            add_blob(frame, p, rng.randint(8, H - 8), rng.randint(8, W - 8), 40 * sig)
        add_blob(frame, p, 0, rng.randint(8, W - 8), 60 * sig)          # top border
        add_blob(frame, p, H - 1, rng.randint(8, W - 8), 60 * sig)      # bottom border
        add_blob(frame, p, rng.randint(8, H - 8), 0, 60 * sig)          # left border
        add_blob(frame, p, rng.randint(8, H - 8), W - 1, 60 * sig)      # right border
        add_blob(frame, p, 0, 0, 80 * sig); add_blob(frame, p, H - 1, W - 1, 80 * sig)   # corners
        s, f = rng.randint(8, H - 8), rng.randint(8, W - 8)             # masked hot pixel beside a peak
        add_blob(frame, p, s, f, 40 * sig); frame[p, s + 1, f] = 1e6; good[p, s + 1, f] = False
        good[p, rng.randint(0, H), :] = False                          # a dead row
    for p in range(nseg):                                          # two equal bright pixels one row apart (centroid near a half-integer)
        s, f = rng.randint(8, H - 8), rng.randint(8, W - 8)
        frame[p, s:s + 2, f] = 5000.0; frame[p, s - 1, f] = frame[p, s + 2, f] = ped
    for p in range(nseg - 1):                                      # mirror pair across the stack seam
        f = rng.randint(8, W - 8)
        add_blob(frame, p, H - 2, f, 50 * sig); add_blob(frame, p + 1, 1, f, 50 * sig)
    return frame, good


def found(finders, frame):
    r = finders.find_all(frame)
    if r is None:
        return np.zeros((0, 3))
    seg, ss, fs = r
    a = np.stack([seg.astype(float), ss, fs], axis=1)
    return a[np.lexsort((np.rint(a[:, 2]), np.rint(a[:, 1]), a[:, 0]))]


def compare(name, A, B):
    same_n = len(A) == len(B)
    if not same_n:
        check(name + ": peak count", False, f"panel {len(A)} vs stacked {len(B)}"); return
    seg_ok = np.array_equal(A[:, 0], B[:, 0])
    pos_ok = np.array_equal(np.rint(A[:, 1:]), np.rint(B[:, 1:]))
    fs_bit = np.array_equal(A[:, 2], B[:, 2]); ss_bit = np.array_equal(A[:, 1], B[:, 1])
    dss = np.abs(A[:, 1] - B[:, 1]).max() if len(A) else 0.0
    check(f"{name}: {len(A)} peaks, same panels, (ss, fs) bit-identical (max|dss| {dss:.1e})",
          seg_ok and pos_ok and fs_bit and ss_bit, f"seg {seg_ok} pos {pos_ok} fs {fs_bit} ss {ss_bit} dss {dss}")


rng = np.random.RandomState(0)
NSEG, H, W = 6, 96, 160
frame, good = make_frame(NSEG, H, W, rng)
print(f"synthetic {NSEG}x{H}x{W}, {(~good).sum()} masked pixels")

panel = xtc_core._PanelFinders([PeakFinderV4(cp.asarray(good[p]), dtype=cp.float32, **KW) for p in range(NSEG)])
A = found(panel, frame)
check("per-panel finder finds the planted peaks (>= 12 per panel)", len(A) >= 12 * NSEG, len(A))
print("  per-panel peaks per panel:", np.bincount(A[:, 0].astype(int), minlength=NSEG).tolist())

for gap in (None, 4):
    st = xtc_core._StackedFinderV4(PeakFinderV4, good, gap=gap, **KW)
    label = f"gap={st.gap}"
    check(f"{label}: pitch = H + gap, buffer (nseg*pitch, W), gap rows masked",
          st.pitch == H + st.gap and st.buf.shape == (NSEG * st.pitch, W)
          and not st.finder.good.reshape(NSEG, st.pitch, W)[:, H:].any().item())
    B = found(st, frame)
    compare(f"{label}, CCL on, host frame", A, B)
    B2 = found(st, cp.asarray(frame))
    compare(f"{label}, CCL on, device frame", A, B2)
    st.frame[...] = cp.asarray(frame)                      # what the calibrator does: write into the buffer
    check(f"{label}: is_own recognises its dense view, not a copy",
          st.is_own(st.frame) and not st.is_own(cp.asarray(frame)) and not st.is_own(frame))
    compare(f"{label}, CCL on, own buffer (no copy)", A, found(st, st.frame))
    # the eager ndimage.label path on both
    for f in panel.finders:
        f._use_ccl = False
    st.finder._use_ccl = False
    A0 = found(panel, frame)
    compare(f"{label}, CCL off", A0, found(st, frame))
    compare("CCL off == CCL on (per-panel)", A, A0)
    for f in panel.finders:
        f._use_ccl = True
    st.finder._use_ccl = True
    check(f"{label}: no CCL overflow", st.ccl_overflow() == 0)

try:
    xtc_core._StackedFinderV4(PeakFinderV4, good, gap=3, **KW); refused = False
except ValueError:
    refused = True
check("gap=3 < window_radius=4 is refused", refused)

# several random frames, default gap
st = xtc_core._StackedFinderV4(PeakFinderV4, good, **KW)
for k in range(1, 6):
    fr, _ = make_frame(NSEG, H, W, np.random.RandomState(k))
    fr[~good] = 1e6 * (k % 2)                                   # masked pixels hot or zero: must not matter
    compare(f"random frame {k}", found(panel, fr), found(st, fr))

# CCL label capacity: a frame with > 65,536 components in total but < 65,536 per panel. Each component is a
# 3-pixel vertical blob (min_pix=3 accepts it; the middle pixel is the local max) on an 8-row x 5-column grid, so no
# blob sits on another's ring (Chebyshev radius 4). The per-panel finders have 65,536 labels EACH; the stacked finder
# must not lose or scramble peaks here.
NSEG_J, HJ, WJ = 32, 96, 1024                                  # 32 panels x 12 x 204 blobs = 78,336 components
junk = (2000.0 + 20.0 * rng.standard_normal((NSEG_J, HJ, WJ))).astype(np.float32)
jg = np.ones((NSEG_J, HJ, WJ), bool)
rows = np.arange(3, HJ - 6, 8); cols = np.arange(3, WJ - 3, 5)
for p in range(NSEG_J):
    for dr, amp in ((0, 400.0), (1, 600.0), (2, 400.0)):
        junk[p, rows[:, None] + dr, cols[None, :]] += amp
pj = xtc_core._PanelFinders([PeakFinderV4(cp.asarray(jg[p]), dtype=cp.float32, **KW) for p in range(NSEG_J)])
sj = xtc_core._StackedFinderV4(PeakFinderV4, jg, **KW)
Aj = found(pj, junk); Bj = found(sj, junk); Bj2 = found(sj, junk)
check(f"junk frame: > 65,536 peaks over the panels ({len(Aj)} by the per-panel finders)", len(Aj) > 65536)
compare("junk frame (label capacity nseg*65536)", Aj, Bj)
check("junk frame: stacked result repeats bit-identically, no overflow", np.array_equal(Bj, Bj2) and sj.ccl_overflow() == 0)
small = xtc_core._StackedFinderV4(PeakFinderV4, jg, **KW); small.finder._ccl_C = 65536
Bs = found(small, junk)
check(f"the same frame at a 65,536-label capacity flags an overflow and loses peaks ({len(Bs)} of {len(Aj)})",
      small.ccl_overflow() == 1 and len(Bs) < len(Aj))

# prep_geometry wiring
Xf = np.tile(np.arange(W, dtype=float) * 75.0, (NSEG, H, 1)); Yf = np.tile((np.arange(H, dtype=float) * 75.0)[:, None], (NSEG, 1, W))
Zf = np.full((NSEG, H, W), 1e5)
*_, f_st = xtc_core.prep_geometry(Xf, Yf, Zf, (NSEG, H, W), good, 0.1, peakfinder="v4-stacked")
*_, f_pp = xtc_core.prep_geometry(Xf, Yf, Zf, (NSEG, H, W), good, 0.1, peakfinder="v4")
check("prep_geometry(peakfinder='v4-stacked') -> _StackedFinderV4 with gap 9; 'v4' -> _PanelFinders",
      isinstance(f_st, xtc_core._StackedFinderV4) and f_st.gap == 9 and isinstance(f_pp, xtc_core._PanelFinders))
compare("via prep_geometry", found(f_pp, frame), found(f_st, frame))

print("\ntiming, Jungfrau 16M size (32 x 512 x 1024), host float32 frame in, peaks out")
NS, HH, WW = 32, 512, 1024
big, bgood = make_frame(NS, HH, WW, np.random.RandomState(7))
pp = xtc_core._PanelFinders([PeakFinderV4(cp.asarray(bgood[p]), dtype=cp.float32, **KW) for p in range(NS)])
ss = xtc_core._StackedFinderV4(PeakFinderV4, bgood, **KW)
compare("16M frame", found(pp, big), found(ss, big))
for name, fd, arg in (("per-panel, host frame", pp, big), ("stacked, host frame", ss, big),
                      ("stacked, own buffer (calibrator path)", ss, ss.frame)):
    fd.find_all(arg); cp.cuda.Device().synchronize()
    t = []
    for _ in range(10):
        t0 = time.perf_counter(); fd.find_all(arg); cp.cuda.Device().synchronize(); t.append(time.perf_counter() - t0)
    print(f"  {name:40s} {1e3 * np.median(t):7.2f} ms/frame")
print(f"  GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")

print("\n" + ("ALL OK" if not FAILS else f"FAILED: {FAILS}"))
sys.exit(1 if FAILS else 0)
