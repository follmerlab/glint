"""Jungfrau det.raw.calib on the GPU, from raw uint16 -- psana2's arithmetic, bit for bit, common mode off.

Sibling of gpu_calib.py (Epix10ka, psana1). psana2's `det.raw.calib(evt)` for a Jungfrau is
`UtilsJungfrau.calib_jungfrau`: per panel, three gain-range masks from the raw high bits, two `np.select`
over (3,512,1024) constant planes, pedestal subtraction, gain factor, mask. Measured on mfx101941027 r0451
(Jungfrau 16M, 32 x 512 x 1024, 16.8 Mpix): 386 ms of a 582 ms hits/peaks event, almost all of it
numpy temporaries over 67 MB (np.select 168 ms, a fresh zeros_like of the output 52 ms of page faults,
debug strings formatted with logging off 65 ms). The arithmetic itself is one gather per pixel:

    g    = raw >> 14                       00 -> range 0, 01 -> range 1, 11 -> range 2
    out  = (float32(raw & 0x3fff) - poff[g]) * gfac[g] * mask

with psana's two defaults for the bit pattern 10, which falls in NO range (it is a pixel whose gain
switch is frozen / an invalid readout): pedestal 0 and factor 1 -- `np.select(..., default=0)` and
`np.select(..., default=1)` in `calib_jungfrau_single_panel`. That case MUST be reproduced: it is a real
state on real frames, not a guard for malformed data.

The constants are psana's own, read exactly where `DetCache.add_calibcons` reads them, so a calibration
change in psana is picked up, never hidden:

    peds   det.raw._calibconst['pedestals'][0]      (3, nseg, 512, 1024) float32
    gain   det.raw._calibconst['pixel_gain'][0]     same shape (None -> gfac = 1)
    offs   det.raw._calibconst['pixel_offset'][0]   same shape (None -> poff = peds)
    poff   = peds + offs
    gfac   = divide_protected(ones_like(peds), gain)      1/gain, 0 where gain == 0
    mask   det.raw._mask()                          (nseg, 512, 1024) uint8, or None -> no multiply
    inds   det.raw._sorted_segment_inds             constants plane i serves raw panel position iraw

Only the no-kwargs form of det.raw.calib is reproduced (hipar's call). `cmpars` turns on psana's bank /
row / column common mode (UtilsCommonMode on 256 x 64 Jungfrau banks); that is NOT implemented here and
is refused loudly rather than silently skipped.

WHY THE RESULT IS BIT-IDENTICAL, not merely close. numpy 2.3's np.select keeps float32 when its
choices are float32 and its default a Python int (checked: both selects and divide_protected come out
float32), so psana's chain is three float32 operations in order: `arrf = float32(arr & MSK);
arrf -= pedoff; arrf *= factor; arrf * mask` (mask uint8 -> float32, exact). The kernel does the same
three operations in the same order with `__fsub_rn` / `__fmul_rn`, which are IEEE round-to-nearest and
can never be contracted into an FMA by NVRTC (a plain `(a - p) * f` could not be either -- there is no
multiply-add in it -- but the intrinsics make the guarantee explicit). The constructor refuses
constants that are not float32, because a float64 plane would make psana compute in double and round
once, which a float32 kernel does not reproduce.

Output layout. The calibrated frame is written into a PERSISTENT device buffer -- never allocated per
event -- of shape (nseg * pitch, W) float32. pitch == H gives the dense (nseg, H, W) frame; pitch > H
leaves `pitch - H` zero rows between panels, which is the layout xtc_core._StackedFinderV4 runs one
PeakFinderV4 over (the gap rows are masked bad there, so the ring, the local-max window and the labelling
never cross a panel seam). `__call__` returns the dense (nseg, H, W) VIEW of that buffer either way, so
callers index it like det.raw.calib's array; the stacked finder recognises the view as its own buffer
and skips the per-panel copies.

Input. `host` is a pinned (nseg, H, W) uint16 host buffer; fill it from the per-segment views
(`load_segments`) to skip psana's np.stack copy, or pass any (nseg, H, W) uint16 array to `__call__`.
"""
from __future__ import annotations

import numpy as np

MSK = 0x3FFF       # psana UtilsJungfrau.MSK: the 14 data bits
BSH = 14           # the two gain bits sit above them
FROZEN = 2         # bit pattern 10: in no gain range -> pedestal 0, factor 1 (psana's np.select defaults)

_SRC = r"""
extern "C" __global__ void jf_calib(const unsigned short* __restrict__ raw, const float* __restrict__ poff,
    const float* __restrict__ gfac, const unsigned char* __restrict__ mask, float* __restrict__ out,
    const long long n, const int HW, const int pitchW)
{
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  unsigned short v = raw[i];
  int g = v >> 14;                                  // 00 -> 0, 01 -> 1, 11 -> 2, 10 -> frozen
  float a = (float)(v & 0x3fff);                    // arrf = np.array(arr & MSK, dtype=float32)
  float p = 0.0f, f = 1.0f;                         // np.select defaults for the frozen pattern
  if (g != 2) { int k = (g == 3) ? 2 : g; p = poff[(long long)k * n + i]; f = gfac[(long long)k * n + i]; }
  a = __fsub_rn(a, p);                              // arrf -= pedoff
  a = __fmul_rn(a, f);                              // arrf *= factor
  a = __fmul_rn(a, (float)mask[i]);                 // arrf * mask   (uint8 -> float32 is exact)
  int seg = (int)(i / HW); int rem = (int)(i - (long long)seg * HW);
  out[(long long)seg * pitchW + rem] = a;           // dense when pitchW == HW, padded otherwise
}
"""


def divide_protected(num, den, vsub_zero=0):
    """psana.pyalgos.generic.NDArrUtils.divide_protected, verbatim, so the planes can be built off psana
    (tests) with the same dtype behaviour. psana's own is used when it imports."""
    try:
        from psana.pyalgos.generic.NDArrUtils import divide_protected as dp
        return dp(num, den, vsub_zero)
    except ImportError:
        pro_num = np.select((den != 0,), (num,), default=vsub_zero)
        pro_den = np.select((den != 0,), (den,), default=1)
        return pro_num / pro_den


def jungfrau_planes(peds, gain, offs, mask, inds):
    """psana's DetCache arithmetic -> (poff, gfac, mask) in RAW PANEL ORDER, ready for the kernel.

    peds (3, nseg_c, H, W) float32; gain / offs the same shape or None; mask (nseg_m, H, W) or None;
    inds: the constants index of each raw panel (det.raw._sorted_segment_inds). Returns
    poff, gfac (3, nseg, H, W) float32 and mask (nseg, H, W) uint8 (ones where psana has None), with
    plane iraw = constants[inds[iraw]] exactly as calib_jungfrau's panel loop selects them -- including
    its `mask[i] if i < mask.shape[0] else mask[0]` fallback."""
    peds = np.asarray(peds)
    if peds.ndim != 4 or peds.shape[0] != 3:
        raise ValueError(f"Jungfrau pedestals must be (3, nseg, H, W), got {peds.shape}")
    gfac = np.ones_like(peds) if gain is None else divide_protected(np.ones_like(peds), np.asarray(gain))
    poff = peds if offs is None else peds + np.asarray(offs)
    for name, a in (("poff (pedestals + pixel_offset)", poff), ("gfac (1/pixel_gain)", gfac)):
        if a.dtype != np.float32:
            raise NotImplementedError(
                f"{name} is {a.dtype}; psana would compute in that precision and round once, which the "
                "float32 kernel does not reproduce. Check the constants' dtypes in the calibration DB.")
    inds = [int(i) for i in inds]
    poff = np.ascontiguousarray(poff[:, inds])
    gfac = np.ascontiguousarray(gfac[:, inds])
    nseg, H, W = poff.shape[1:]
    if mask is None:
        maskf = np.ones((nseg, H, W), np.uint8)
    else:
        mask = np.asarray(mask)
        if mask.dtype != np.uint8 or not np.isin(np.unique(mask), (0, 1)).all():
            raise NotImplementedError(f"det.raw._mask() is {mask.dtype} with values other than 0/1; the kernel "
                                      "multiplies by a uint8 0/1 mask as psana's default mask is")
        maskf = np.ascontiguousarray(np.stack([mask[i] if i < mask.shape[0] else mask[0] for i in inds]))
    return poff, gfac, maskf


def planes_from_psana(det_raw):
    """The planes for a psana2 `det.raw` (jungfrau_raw_*), read where DetCache.add_calibcons reads them."""
    cc = det_raw._calibconst
    if cc is None or "pedestals" not in cc:
        raise RuntimeError("no pedestals in det.raw._calibconst: det.raw.calib would return raw here")

    def ctype(name):
        v = cc.get(name, None)
        return None if v is None else v[0]
    return jungfrau_planes(ctype("pedestals"), ctype("pixel_gain"), ctype("pixel_offset"),
                           det_raw._mask(), det_raw._sorted_segment_inds)


class JungfrauGpuCalibrator:
    """det.raw.calib(evt) for a Jungfrau on the device: pedestal, gain, mask; no common mode.

    JungfrauGpuCalibrator(det.raw)                  constants from psana2, dense output
    JungfrauGpuCalibrator(det.raw, out=buf)         write into a (nseg*pitch, W) float32 device buffer
    JungfrauGpuCalibrator(planes=(poff, gfac, mask))  constants given (tests)

    Per event: `load_segments(det.raw._segments(evt), det.raw._segment_numbers)` or a raw array, then
    `calib = cal()` -> (nseg, H, W) float32 device view. `cmpars` other than None is refused.
    """

    def __init__(self, det_raw=None, *, planes=None, out=None, cmpars=None, pinned=True):
        if cmpars is not None:
            raise NotImplementedError("common mode (cmpars=%r) is not implemented on the GPU for Jungfrau; "
                                      "hipar's det.raw.calib(evt) runs with cmpars None" % (cmpars,))
        if planes is None:
            if det_raw is None:
                raise ValueError("pass det_raw (psana2 det.raw) or planes=(poff, gfac, mask)")
            planes = planes_from_psana(det_raw)
        poff, gfac, maskf = planes
        import cupy as cp
        self.cp = cp
        self.nseg, self.H, self.W = poff.shape[1:]
        n = self.nseg * self.H * self.W
        self._poff = cp.asarray(poff, cp.float32)
        self._gfac = cp.asarray(gfac, cp.float32)
        self._mask = cp.asarray(maskf, cp.uint8)
        if out is None:
            out = cp.zeros((self.nseg * self.H, self.W), cp.float32)
        if out.dtype != cp.float32 or out.ndim != 2 or out.shape[1] != self.W or out.shape[0] % self.nseg \
                or out.shape[0] // self.nseg < self.H or not out.flags.c_contiguous:
            raise ValueError(f"out must be a C-contiguous (nseg*pitch, W) float32 buffer with pitch >= H; "
                             f"got {out.shape} {out.dtype} for nseg={self.nseg}, H={self.H}, W={self.W}")
        self.out = out
        self.pitch = out.shape[0] // self.nseg
        self._draw = cp.empty((self.nseg, self.H, self.W), cp.uint16)
        if pinned:
            mem = cp.cuda.alloc_pinned_memory(n * 2)
            self.host = np.frombuffer(mem, np.uint16, n).reshape(self.nseg, self.H, self.W)
            self._pinned = mem
        else:
            self.host = np.empty((self.nseg, self.H, self.W), np.uint16)
        self._kernel = cp.RawKernel(_SRC, "jf_calib")
        self._blk = 256
        self._grid = (n + self._blk - 1) // self._blk
        self._n = n

    @property
    def shape(self):
        return (self.nseg, self.H, self.W)

    def dense(self):
        """The (nseg, H, W) view of the output buffer: the frame as det.raw.calib would return it."""
        return self.out.reshape(self.nseg, self.pitch, self.W)[:, :self.H]

    def load_segments(self, segs, segment_numbers):
        """Fill the pinned host buffer from psana2's per-segment views (det.raw._segments(evt)) in
        det.raw._segment_numbers order -- the same order det.raw.raw(evt) stacks them in, minus the
        pageable np.stack copy. Returns False (nothing loaded) when segs is None, i.e. a damaged event."""
        if segs is None:
            return False
        H, W = self.H, self.W
        for k, s in enumerate(segment_numbers):
            self.host[k] = segs[s].raw.reshape(H, W)      # psana2 segment views are (1, H, W)
        return True

    def upload(self, raw=None):
        """H2D. raw: None (use `host`), a (nseg, H, W) uint16 host array, or a device uint16 array. The device
        input is always copied into the calibrator's own buffer: an earlier version kept a reference to a
        C-contiguous caller array, so the caller overwriting it before run() changed the calibration input."""
        cp = self.cp
        if raw is None:
            self._draw.set(self.host)
        elif isinstance(raw, cp.ndarray):
            if raw.dtype != cp.uint16 or raw.shape != self.shape:
                raise ValueError(f"raw must be {self.shape} uint16, got {raw.shape} {raw.dtype}")
            self._draw[...] = raw
        else:
            raw = np.asarray(raw)
            if raw.dtype != np.uint16 or raw.shape != self.shape:
                raise ValueError(f"raw must be {self.shape} uint16, got {raw.shape} {raw.dtype}")
            if raw is not self.host:
                self.host[...] = raw
            self._draw.set(self.host)

    def run(self):
        """The kernel on the uploaded raw frame -> (nseg, H, W) float32 device view of `out`."""
        self._kernel((self._grid,), (self._blk,),
                     (self._draw, self._poff, self._gfac, self._mask, self.out,
                      np.int64(self._n), np.int32(self.H * self.W), np.int32(self.pitch * self.W)))
        return self.dense()

    def __call__(self, raw=None):
        """upload(raw) then run(): det.raw.calib(evt)'s array, on the device."""
        self.upload(raw)
        return self.run()


def frozen_unmasked(raw, good):
    """Diagnostic: how many pixels of a raw frame read the frozen gain pattern (bits 10: the gain switch froze
    or the readout is invalid) while `good` (the peak finder's usable-pixel mask, e.g. pixel_status == 0) keeps
    them. psana and the kernel calibrate such a pixel as (raw & 0x3fff) * mask with pedestal 0 and factor 1, i.e.
    2,000-4,000 "keV": a guaranteed spurious local maximum for the peak finder unless pixel_status masks it.
    raw (nseg, H, W) uint16, good (nseg, H, W) bool -> int."""
    raw = np.asarray(raw)
    return int(np.count_nonzero(((raw >> BSH) == FROZEN) & np.asarray(good, bool)))


def calib_reference(raw, poff, gfac, maskf):
    """numpy twin of the kernel on planes from jungfrau_planes -- psana's single-panel arithmetic over the
    whole detector (np.select with the same defaults), for tests off psana. float32 throughout."""
    raw = np.asarray(raw, np.uint16)
    g = (raw >> BSH).astype(np.uint8)
    gr0, gr1, gr2 = g == 0, g == 1, g == 3
    factor = np.select((gr0, gr1, gr2), (gfac[0], gfac[1], gfac[2]), default=1)
    pedoff = np.select((gr0, gr1, gr2), (poff[0], poff[1], poff[2]), default=0)
    arrf = np.array(raw & MSK, dtype=np.float32)
    arrf -= pedoff
    arrf *= factor
    return arrf * maskf                       # float32 * uint8 -> float32, as in psana
