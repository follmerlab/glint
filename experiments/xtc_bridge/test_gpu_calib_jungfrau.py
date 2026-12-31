"""JungfrauGpuCalibrator against psana's arithmetic -- synthetic (CPU + GPU) and real frames (psana2).

    python test_gpu_calib_jungfrau.py                 # part A (numpy, no GPU) + part B (cupy + GPU)
    python test_gpu_calib_jungfrau.py --psana 40      # + part C: det.raw.calib on 40 real r0451 frames

Part A checks the plane derivation off psana: gain None -> gfac 1, offset None -> poff = peds, a panel
permutation (`inds`) reorders the planes, a short mask falls back to mask[0] as calib_jungfrau does, a
float64 plane is refused, and the numpy twin reproduces the four gain-bit cases by hand (incl. the
frozen pattern 10 -> pedestal 0, factor 1). Part B runs the kernel on random raw words covering every
bit pattern with gain zeros (gfac 0), mask zeros and a padded output layout: every output word must be
bit-identical to the numpy twin, and the gap rows must stay 0. Part C is the one that matters: real
constants, real frames, det.raw.calib(evt) vs the GPU, max |diff| must be 0.0 and every word equal,
on frames that contain gain-switched and frozen pixels (r0451 has all four states on every frame).
"""
from __future__ import annotations

import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_calib_jungfrau as gj

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}{'' if cond else '  <- ' + str(detail)}")
    if not cond:
        FAILS.append(name)


def bits_equal(a, b):
    """Bitwise equality of two float32 arrays (NaN == NaN when the bit patterns agree)."""
    a = np.ascontiguousarray(a, np.float32); b = np.ascontiguousarray(b, np.float32)
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def synthetic(nseg=3, H=16, W=24, seed=0):
    rng = np.random.RandomState(seed)
    peds = rng.uniform(2000, 4000, (3, nseg, H, W)).astype(np.float32)
    gain = rng.uniform(30, 45, (3, nseg, H, W)).astype(np.float32)
    gain[1] /= 30; gain[2] /= 300
    gain[:, 0, 3, 4] = 0.0                                  # a zero gain -> gfac 0 (divide_protected)
    offs = rng.uniform(-5, 5, (3, nseg, H, W)).astype(np.float32)
    mask = np.ones((nseg, H, W), np.uint8); mask[1, 5:7, :] = 0
    data = rng.randint(0, 1 << 14, (nseg, H, W)).astype(np.uint16)
    g = rng.choice(4, (nseg, H, W), p=[0.7, 0.15, 0.05, 0.10]).astype(np.uint16)   # all four bit patterns
    raw = (data | (g << 14)).astype(np.uint16)
    return peds, gain, offs, mask, raw


print("A. plane derivation (numpy)")
peds, gain, offs, mask, raw = synthetic()
nseg = peds.shape[1]
inds = list(range(nseg))
poff, gfac, maskf = gj.jungfrau_planes(peds, gain, offs, mask, inds)
check("poff = peds + offs (float32)", poff.dtype == np.float32 and np.array_equal(poff, peds + offs))
check("gfac = 1/gain, 0 where gain == 0", gfac.dtype == np.float32 and gfac[:, 0, 3, 4].max() == 0.0
      and np.allclose(gfac[gain != 0], 1.0 / gain[gain != 0], rtol=1e-6))
check("mask -> float32 copy of psana's uint8", maskf.dtype == np.float32 and np.array_equal(maskf, mask))
p1, g1, m1 = gj.jungfrau_planes(peds, None, None, None, inds)
check("gain None -> gfac 1, offset None -> poff = peds, mask None -> ones",
      np.all(g1 == 1) and np.array_equal(p1, peds) and np.all(m1 == 1))
perm = [2, 0, 1]
p2, g2, m2 = gj.jungfrau_planes(peds, gain, offs, mask, perm)
check("inds permutes the planes into raw panel order",
      np.array_equal(p2[:, 1], poff[:, 0]) and np.array_equal(g2[:, 0], gfac[:, 2]) and np.array_equal(m2[2], maskf[1]))
_, _, m3 = gj.jungfrau_planes(peds, gain, offs, mask[:1], inds)
check("short mask: panel i >= mask.shape[0] takes mask[0] (calib_jungfrau's fallback)",
      all(np.array_equal(m3[i], mask[0]) for i in range(nseg)))
try:
    gj.jungfrau_planes(peds, gain, offs.astype(np.float64), mask, inds); refused = False
except NotImplementedError:
    refused = True
check("a float64 plane is refused (psana would round differently)", refused)

ref = gj.calib_reference(raw, poff, gfac, maskf)
g = raw >> 14
hand = np.empty_like(ref)
for k, plane in ((0, 0), (1, 1), (3, 2)):
    sel = g == k
    a = (raw[sel] & 0x3FFF).astype(np.float32)
    a -= poff[plane][sel]; a *= gfac[plane][sel]
    hand[sel] = a * maskf[sel]
sel = g == 2
hand[sel] = (raw[sel] & 0x3FFF).astype(np.float32) * maskf[sel]      # frozen: pedestal 0, factor 1
check("numpy twin == per-pattern hand computation, incl. frozen '10' -> (raw & 0x3fff) * mask",
      bits_equal(ref, hand) and sel.sum() > 0)
check("masked pixels are exactly 0", np.all(ref[1, 5:7] == 0.0))

print("\nB. kernel vs numpy twin (cupy)")
try:
    import cupy as cp
    cp.cuda.runtime.getDeviceCount()
    HAVE_GPU = True
except Exception as e:
    HAVE_GPU = False
    print(f"  skip  no GPU / cupy ({type(e).__name__}: {e})")
if HAVE_GPU:
    cal = gj.JungfrauGpuCalibrator(planes=(poff, gfac, maskf))
    out = cp.asnumpy(cal(raw))
    check("dense layout: every word bit-identical to the twin", bits_equal(out, ref), f"max|d| {np.abs(out - ref).max()}")
    check("pinned host buffer path gives the same", cal.load_segments({i: type("S", (), {"raw": raw[i][None]})() for i in range(nseg)},
                                                                      list(range(nseg))) and bits_equal(cp.asnumpy(cal()), ref))
    check("device uint16 input accepted", bits_equal(cp.asnumpy(cal(cp.asarray(raw))), ref))
    H, W = peds.shape[2:]
    gap = 9
    buf = cp.zeros((nseg * (H + gap), W), cp.float32)
    cal2 = gj.JungfrauGpuCalibrator(planes=(poff, gfac, maskf), out=buf)
    d = cal2(raw)
    check("padded layout: dense view bit-identical", bits_equal(cp.asnumpy(d), ref))
    stacked = cp.asnumpy(buf).reshape(nseg, H + gap, W)
    check("padded layout: gap rows untouched (0)", np.all(stacked[:, H:] == 0) and bits_equal(stacked[:, :H], ref))
    try:
        gj.JungfrauGpuCalibrator(planes=(poff, gfac, maskf), cmpars=(7, 3, 200, 10)); refused = False
    except NotImplementedError:
        refused = True
    check("cmpars is refused", refused)
    # a big frame, Jungfrau 16M size, timed
    rng = np.random.RandomState(1)
    shape = (3, 32, 512, 1024)
    P = rng.uniform(2000, 4000, shape).astype(np.float32); G = rng.uniform(0.02, 0.05, shape).astype(np.float32)
    M = np.ones(shape[1:], np.float32)
    big = gj.JungfrauGpuCalibrator(planes=(P, G, M))
    R = (rng.randint(0, 1 << 14, shape[1:]) | (rng.choice(4, shape[1:], p=[.8, .1, .02, .08]) << 14)).astype(np.uint16)
    big(R); cp.cuda.Device().synchronize()
    e0, e1 = cp.cuda.Event(), cp.cuda.Event()
    t = []
    for _ in range(10):
        big.host[...] = R
        t0 = time.perf_counter(); big._draw.set(big.host); e0.record()
        big._kernel((big._grid,), (big._blk,), (big._draw, big._poff, big._gfac, big._mask, big.out,
                                                 np.int64(big._n), np.int32(512 * 1024), np.int32(512 * 1024)))
        e1.record(); e1.synchronize(); t.append((time.perf_counter() - t0, cp.cuda.get_elapsed_time(e0, e1)))
    t = np.array(t)
    print(f"  16M frame: H2D(pinned)+kernel {1e3 * np.median(t[:, 0]):.2f} ms wall, kernel {np.median(t[:, 1]):.2f} ms (events)")
    check("16M frame bit-identical", bits_equal(cp.asnumpy(big.dense()), gj.calib_reference(R, P, G, M)))

if "--psana" in sys.argv:
    N = int(sys.argv[sys.argv.index("--psana") + 1])
    print(f"\nC. det.raw.calib vs GPU on {N} real frames (mfx101941027 r0451)")
    os.environ.setdefault("SIT_PSDM_DATA", "/sdf/data/lcls/ds")
    from psana import DataSource
    ds = DataSource(exp="mfx101941027", run=451, max_events=N, detectors=["jungfrau"])
    run = next(ds.runs()); det = run.Detector("jungfrau"); r = det.raw
    cal = gj.JungfrauGpuCalibrator(r)
    odc_checked = False
    n_ev = n_eq = 0; maxd = 0.0; bitcounts = np.zeros(4, np.int64); t_cpu = []; t_gpu = []
    for evt in run.events():
        segs = r._segments(evt)
        if segs is None:
            continue
        t0 = time.perf_counter(); ref = r.calib(evt); t_cpu.append(time.perf_counter() - t0)
        if not odc_checked:
            odc = r._odc
            check("psana cache: cmps None, kwargs {}", odc.cmps is None and odc.kwa == {})
            check("planes == psana's cached poff/gfac/mask", np.array_equal(cal._poff.get(), odc.poff) and
                  np.array_equal(cal._gfac.get(), odc.gfac) and np.array_equal(cal._mask.get(), odc.mask))
            odc_checked = True
        t0 = time.perf_counter()
        cal.load_segments(segs, r._segment_numbers); out = cal(); cp.cuda.Device().synchronize()
        t_gpu.append(time.perf_counter() - t0)
        o = cp.asnumpy(out)
        bitcounts += np.bincount((cal.host >> 14).ravel(), minlength=4)
        d = float(np.abs(o - ref).max()); maxd = max(maxd, d)
        n_eq += bits_equal(o, ref); n_ev += 1
        if n_ev == 1:
            raw2 = r.raw(evt)
            check("det.raw.raw(evt) path == segment path", bits_equal(cp.asnumpy(cal(raw2)), ref))
    print(f"  {n_ev} frames; gain-bit pixel totals g0 {bitcounts[0]}, g1 {bitcounts[1]}, frozen(10) {bitcounts[2]}, g2(11) {bitcounts[3]}")
    print(f"  det.raw.calib {1e3 * np.median(t_cpu):.1f} ms/frame;  segments->pinned + H2D + kernel + sync {1e3 * np.median(t_gpu):.2f} ms/frame")
    check(f"max |GPU - det.raw.calib| == 0.0 over {n_ev} frames", maxd == 0.0, f"max|d| {maxd}")
    check(f"every frame bit-identical ({n_eq}/{n_ev})", n_eq == n_ev)
    check("frames exercised gain-switched AND frozen pixels", bitcounts[1] > 0 and bitcounts[2] > 0 and bitcounts[3] > 0)

print("\n" + ("ALL OK" if not FAILS else f"FAILED: {FAILS}"))
sys.exit(1 if FAILS else 0)
