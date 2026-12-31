# Jungfrau calibration on the GPU, and one stacked PeakFinderV4 (hipar Phase 2)

Branch `hipar/jungfrau-gpu-calib` of the hipar GLINT fork. Everything here is measured; nothing is estimated.
Data: mfx101941027 r0451 (Jungfrau 16M, 32 x 512 x 1024, 35,328 events, 1.2 TB of xtc2). GPU: A100-SXM4-40GB
(`lcls:default@ampere`, QoS preemptable) unless stated. Env: conda2 `xpp_drp_gpu_311` (psana2, cupy 13.6).

## What changed

| file | what |
|---|---|
| `experiments/xtc_bridge/gpu_calib_jungfrau.py` | `JungfrauGpuCalibrator`: psana2's `det.raw.calib` for a Jungfrau (common mode off) as one cupy `RawKernel` from raw uint16, constants from `det.raw._calibconst` / `det.raw._mask()` exactly where psana's `DetCache` reads them; persistent device output buffer, optionally padded for the stacked finder; pinned host buffer filled from the per-segment views |
| `experiments/xtc_bridge/xtc_core.py` | `_StackedFinderV4` and `prep_geometry(peakfinder="v4-stacked", v4_gap=)`: one `PeakFinderV4` over `(nseg*(512+gap), 1024)` with the gap rows masked bad. `"v4"` (per-panel) is unchanged and still the default |
| `experiments/xtc_bridge/test_gpu_calib_jungfrau.py` | plane derivation off psana; kernel vs a numpy twin of psana's arithmetic; `--psana N`: vs `det.raw.calib` on real frames |
| `experiments/xtc_bridge/test_stacked_v4.py` | stacked vs per-panel peaks on synthetic frames (border, corner, seam-mirrored, masked-neighbour peaks; both CCL paths; gap 4 and 9) and a 16M timing |

Scratch with every run's parts, logs and scripts: `hipar_dev/scratch/peaks-gpu/` (`runs/<tag>/`, `logs/`, `bench_scale.sh`,
`bench_ab.sh`, `compare_parts.py`, `job_s*.sh`); the 12,000-event old-path reference for re-recording the baseline is
`runs/old12k/r10_c1_j0`.

hipar side (branch `ws/peaks-gpu`, `helpers/glint_peaks.py` + `glint_backend.py`): `hits.gpu_calib` (default on) selects raw
segments -> pinned -> calibrator -> stacked finder; `hits.stacked_finder` can be set on its own for A/B; `hits.batch_size`
(default 100) is the psana2 event-builder batch; `DataSource(detectors=[jungfrau, ebeamh])`. `gpu_calib: false` is the
pre-Phase-2 path (`det.raw.calib` + per-panel finders), untouched.

## The arithmetic, and why it is bit-identical

psana2 `UtilsJungfrau.calib_jungfrau_single_panel`, with `cmpars None` (hipar passes no kwargs):

    gr0 = raw < 1<<14; gr1 = (1<<14 <= raw) & (raw < 1<<15); gr2 = raw >= 3<<14      # bits 15-14: 00, 01, 11
    factor = np.select((gr0, gr1, gr2), (gfac[0], gfac[1], gfac[2]), default=1)       # bits 10: factor 1
    pedoff = np.select((gr0, gr1, gr2), (poff[0], poff[1], poff[2]), default=0)       # bits 10: pedestal 0
    arrf = np.array(raw & 0x3fff, dtype=float32); arrf -= pedoff; arrf *= factor; out = arrf * mask

with `poff = pedestals + pixel_offset`, `gfac = divide_protected(1, pixel_gain)`, `mask = det.raw._mask()` (uint8), all
float32 (numpy 2.3.5 keeps `np.select` and `divide_protected` in float32 — checked). The kernel does the same three
float32 operations in the same order with `__fsub_rn` / `__fmul_rn` (IEEE round-to-nearest, never FMA-contracted). The
bit pattern `10` ("frozen" gain switch) is real: every r0451 frame has exactly 117 such pixels, plus 1.5-3.2 M pixels in
gain 1 and ~11 k in gain 2, so any frame tests all four decodes. The constructor refuses non-float32 planes and any
`cmpars`.

**Result** (`test_gpu_calib_jungfrau.py --psana 40`, A100, r0451 frames 0-39, 672 M pixels, 62 M gain-1, 4,680 frozen,
438 k gain-2): `max |GPU - det.raw.calib| = 0.0`, every float32 word bit-identical on 40/40 frames; the uploaded planes
equal psana's cached `odc.poff / gfac / mask`; the `det.raw.raw(evt)` and `_segments` input paths agree.

## Why the stacked finder gives the per-panel peaks

Every neighbourhood operation in `pfv4_stats` is gated on `good`: a ring tap at a masked pixel adds `g*v = 0` to `s, sq,
nn` (what an out-of-bounds tap adds in the per-panel kernel, in the same loop order, so `mu`/`sigma` are the same
doubles); a masked pixel is never a local-max competitor; `valid` needs `good[idx]`, so a gap pixel has `grow = seed =
0` and the 4-connected CCL (right + down merges only) cannot cross a gap row. A pixel on a panel's first/last row reaches
`window_radius` (4) rows past it, so `gap >= max(r, local_max_radius) = 4` suffices; the default is `2r+1 = 9`. `gap=3`
is refused.

The one non-bit-exact quantity is the centroid row: the reduce kernel sums `I * absolute_row` in float64, and with rows
up to 16,700 instead of 500 a peak spanning a >64x intensity range loses exactness, so `ss` differs at the 1e-12 level
(measured max 1.8e-12 on a 16M frame, 5.7e-14 on small ones). `frame_q` rounds `ss` to the pixel; a flip needs a
centroid within 1e-12 of a half-integer. `fs` is bit-identical (`idx % W` is the same number in both layouts).

**Result** (`test_stacked_v4.py`): identical panel, integer `(ss, fs)` and count on every synthetic frame, both CCL
paths, gap 4 and 9; 16M frame with 478 peaks identical. Per 16M frame on the A100: per-panel 33.0 ms -> stacked 10.0 ms
(host frame copied in) -> **3.3 ms** when the calibrator writes into the finder's buffer.

## Per-event cost on a bd rank (A100, r0451, `HIPAR_PEAKS_TIMING=1`, medians)

| stage | ms/event | note |
|---|---|---|
| calib kernel | 0.40-0.48 | 16.8 Mpix, memory-bound (~250 MB traffic) |
| segments -> pinned + H2D (+sync) | 5.6-6.6 | 33.5 MB memcpy from the 32 psana views, then `set()`; the kernel alone + H2D is 1.74 ms wall |
| peak finder (stacked, own buffer) + q mapping | 3.5 | one `PeakFinderV4.find`, one sync, two small D2H |
| psana read (event delivery incl. pread) | 14-17 | unchanged; now the largest term |
| **old path: `det.raw.calib`** | **186-211** | numpy on one core (142 ms on an idle EPYC login node) |
| old path: per-panel finder | 39 | 32 finders, ~1000 launches, 64 syncs |

## Two things the identity test found that are not in the design

1. **CCL label capacity.** PeakFinderV4's sync-free CCL drops components past a fixed capacity (65,536 labels), in
   atomic order, and only a sticky flag tells. Per panel that is never reached; one finder over 32 panels shares it,
   and 61 of the first 2,000 r0451 frames (junk frames with thousands of components -- 1,475 and 2,264 peaks in two
   of them) lost peaks, differently on every call. `PeakFinderV4(ccl_capacity=)` is new; the stacked finder passes
   `nseg * 65536`, the per-panel total, and `test_stacked_v4.py` has a 77,000-component frame for it.
2. **Exact centroid rows.** Summing `I * absolute_row` and subtracting the panel offset afterwards is not bit-exact
   (1e-12 jitter, max 1.8e-12 on a 16M frame); `PeakFinderV4(row_period=)` makes the reduce kernel accumulate the
   panel-local row and report the panel, so the stacked `ss` is bit-identical. Both knobs default off, so every
   existing PeakFinderV4 user is untouched.

## The Oct-31 baseline is not reproducible by any code path today

`bench/peaks_identity.py` against `hipar_speed/bench_peaks/{off,ccl}` (12,000 events, 2,370 hits, 2026-10-31)
reports DIFFERENT for the UNCHANGED old path, from the shared `/sdf/group/lcls/ds/tools/glint/current` as well as
from this fork, while the two agree with each other 2,000/2,000. The per-event `n_raw` (peaks before the band
filter) is identical to the baseline; only `n_band` moves by +-1 on ~10 % of events (hits 2,373 vs 2,370). The
cause is outside GLINT and hipar: the psana calib-DB `geometry` constant for mfx101941027 was redeployed on
2026-12-12 (uid syagh, from an mfx102094427 work dir, valid from run 21), and `det.raw._pixel_coords()` reads it, so
per-pixel q shifted and peaks at the 25-3 A band edges changed side. `glint_peaks.py` and the mask are byte-identical
to the baseline-era `hipar_speed/repo`; psana's env has not changed since 2025-12. Consequence: the Phase 2 gate is
new path vs old path on today's constants, and the r0451_12k baseline should be re-recorded from today's old path.

**hits.csv reproducibility therefore depends on the psana calib-DB state, which is outside hipar's unit hash.** The
peaks unit now records the calib-DB documents it used (ctype -> run, version, time_stamp, uid, _id) in its parts,
`peaks_summary.json`, `outputs.json` and DONE record (`calibconst`), as provenance only; whether constants enter the
hash is an ADR decision (hipar OPEN_ITEMS #5).

## Throughput and identity on 12,000 events (today's constants)

All runs: r0451, first 12,000 events (6,000 where marked), `GLINT_PF_CCL=1`, `batch_size` 100, A100-SXM4-40GB,
`lcls:default@ampere` preemptable, one node. "wall" is mpirun start to end (includes ~80 s of startup/teardown, see
below); "steady" is events / the longest per-rank window from first to last event. bd = bigdata ranks = ranks - 1 - EB.

| path | bd ranks | jobs/node | wall ev/s per job | steady ev/s | GPU mem | gate vs old12k |
|---|---|---|---|---|---|---|
| **old** (`det.raw.calib` + per-panel finders) | 8 | 1 | **17.0** (12k in 707 s) | 18 | 6.9 GB | reference (2,372 hits) |
| old, Oct-31 baseline, RTX 2080 Ti, batch 1000 | 8 | 1 | 6.9 | | | |
| **gpu_calib + stacked** | 8 | 1 | **77.1** (12k in 156 s) | ~145 | 15 GB | IDENTICAL |
| gpu, 6k events | 8 | 1 | 59.8 | | 15 GB | |
| gpu, 6k events | 16 | 1 | 60.4 | | 27 GB | |
| gpu, 6k events | 24 | 1 | 48.8 | | 39 GB | |
| gpu | 32 | 1 | OOM (cupy, 13 of 32 ranks survive) | | > 40 GB | |
| gpu, 12k, PS_EB_NODES 1 / 2 / 4 | 16 | 1 | 69.7 / 67.9 / 67.4 | ~157 | 28-32 GB | IDENTICAL (EB 1) |
| gpu, 12k, PS_EB_NODES 2 | 8 | 1 | 67.9 | | 17 GB | |
| gpu, 12k, **MPS** | 8 | 1 | **73.7** | ~155 | 15 GB | IDENTICAL |
| gpu, 12k, MPS, PS_EB_NODES 2 | 16 | 1 | 71.2 | | 29 GB | |
| gpu, 6k, 2 jobs on 2 GPUs | 16 each | 2 | 65.7 each = **131 aggregate**, 4.5 GB/s read | | 27 GB each | |
| gpu, 6k, 2 jobs on 2 GPUs | 32 each | 2 | OOM | | 40 GB | |
| gpu, 6k, 4 jobs on 4 GPUs | 16-24 each | 4 | **not run**: a whole ampere node (4 GPUs, 1 node) did not schedule on `lcls:default` preemptable within the session (Slurm estimated start 3-5 h out); `scratch/peaks-gpu/job_s3.sh` / `job_s3b.sh` are ready to resubmit | | | |
| gpu, batch_size 1000 (psana default), 3k events | 16 | 1 | 33.7 (3 ranks did 990 events each, 13 did 8-16) | | | |

Per-rank steady state (medians, 8 bd ranks, MPS): read 23 ms (mean 37), segments->pinned + H2D 8, calib 0.3-0.5,
find + q 4.6-6 -> ~52 ms/event/rank. Without MPS and with 16 ranks the GPU terms grow 2-3x (time-slicing between
CUDA contexts: find 18 ms, h2d 10), which is why 16 ranks are no faster than 8. `read` is psana event delivery
(pread + dgram parse + waiting for the event builder's next batch): mean - median = 14-30 ms of waiting per event,
unchanged by PS_EB_NODES 2 or 4, so the per-job ceiling of ~150 ev/s steady (5 GB/s of bigdata) is psana's single
smd0 / bigdata delivery, not the GPU and not the event builder. Two jobs on one node scale linearly (4.5 GB/s observed
with two jobs reading at 6k events; the filesystem has not been the limit in any run here).

**Fixed cost per job** (`HIPAR_PEAKS_TIMING=1`, 10 ranks, 3,000 events, per rank): `DataSource` + `runs()` 29-31 s
(psana2 setup incl. the calib-DB fetch over HTTPS), `Detector()` 0 s, setup (pixel coords, mask erosion, finder
construction with NVRTC compile, calibrator upload) 8-18 s, first event 0.2-8 s; with mpirun launch and teardown
about 80 s of a 156 s 12k job. For a 35k-event run this is ~25 % of the wall (~5.5 min total); the calib-DB fetch
and the kernel compile are cacheable.

GPU memory per rank is 1.6-1.9 GB (CUDA context ~0.5 GB, finder buffers ~0.45 GB, calibration planes 0.45 GB, cupy
pool slack), so a 40 GB A100 holds 16 bd ranks (27 GB) but not 32; MPS does not reduce it (the allocations are per
process). Sharing the constant planes across ranks (CUDA IPC) would cut ~0.4 GB/rank if more ranks were ever useful.

## Recommendations

1. **Deploy** `hits.gpu_calib: true` (the default), `ranks: 10` (8 bd), `batch_size: 100`, and run **2 peaks jobs
   per ampere node** (`--gpus=1` each; 4 is the next test). Expected per run: 35k events at ~145 ev/s steady + ~80 s
   fixed = ~5.5 min against 60 min today (**~11x**); at two jobs per node the node delivers ~290 ev/s. Enable MPS in the
   job (+5 %, and lower GPU latency per rank) once the driver's preemption-retry path is confirmed to clean it up.
2. **Next lever is psana event delivery, not the GPU**: ~150 ev/s per job = one smd0 rank reading 8 smd streams and
   handing 100-event batches to one EB. Options in order of cost: psana's `PS_SMD_N_EVENTS` / smd chunking tuning
   (cheap, untested), two jobs per run on disjoint event ranges (needs `max_events`/skip support in `glint_peaks`),
   or Phase 5.4's reader. Also trim the ~80 s fixed cost (calib-DB fetch per rank, DataSource setup) -- see the
   startup table above.
3. **Rebase onto upstream slac-lcls/glint: not yet.** `git merge-tree` shows no conflicts (upstream touched
   `xtc_qreader.py` and tests in `experiments/xtc_bridge`, not `xtc_core.py`/`gpu_calib.py`), but upstream `9e8ed8d`
   ("ring variance from the unrounded mean", #289) changes PeakFinderV4's fp64 variance and therefore SNR values and
   peak flags. Rebasing would silently move hipar's peaks; do it as its own step with the 12k gate run before and
   after, and expect to re-record the baseline.
4. **Upstream the calibrator and the two PeakFinderV4 knobs** (`row_period`, `ccl_capacity`) plus `_StackedFinderV4`
   to slac-lcls/glint: their STATUS still lists "Jungfrau needs its own decode" as the GPU-calibration gap, the
   module is psana2-only and self-contained, both knobs default off, and the tests run without psana (parts A/B) or
   against real data (`--psana N`). Mention the capacity finding in the PR: any multi-panel stacked use of the
   sync-free CCL hits it.
