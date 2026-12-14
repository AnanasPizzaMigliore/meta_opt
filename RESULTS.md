> **Current paper mapping (NOSSDAV draft, 2026-12-11, main_v2026-12-11n):** Table 1 runtime changes, Table 2 matched
> placement/priority (Discover, Toybox), Table 3 split / prefill batch (Quill), Table 4 compositor traces, Table 5 heavy
> app (Quill, full loop), Table 6 accuracy (offline + real time); Fig 2 traces, Fig 3 deadlines, Fig 4 fix map. Older
> table/section numbers below are historical. Visual tokens = prompt_n - 197 (text overhead; was 187, fixed R37).

# Results not shown in the paper

The paper shows the main results; this file collects the remaining tables and numbers.
same study; scripts and raw data are in this repository (see README.md).

## Device, build and model details

- Meta Quest 3S: Snapdragon XR2 Gen 2, 4x2.36 GHz + 2x2.05 GHz CPU cores (dot-product, no i8mm), Adreno 740 GPU,
  Hexagon v69 NPU; Horizon OS build UP1A.231005.007.A1 (Android 14), GPU driver V@0837.0.9.
- Qwen3.5-0.8B: 18 Gated DeltaNet and 6 attention layers; 12-layer ViT, one visual token per 32x32 pixels.
  Q4_0 language weights, Q8_0 vision encoder. llama.cpp commit 8f9ae20 with `patches/`.
- Latency: 40 seeded crops, 3 rounds per configuration in alternating order; per-round medians differ by at most
  0.03 s and every answer is identical across rounds. Energy: 2 rounds per configuration in opposite order on
  battery; rounds agree within 12 % above idle and 5 % in total.

## Stock runtime (paper Sec. 3)

- NPU: opening a FastRPC session on the compute DSP fails with AEE_ERPC (0x200) from a shell and from an installed
  app; the compute-DSP device node is absent and the only FastRPC node is writable by the system user alone.
- Vulkan backend: wrong quantised matrix products on the Adreno 740 driver; garbled output.
- Prefill grows from 2.1 s (smallest crop) to 31.4 s (largest) with the encoder on the CPU; on the GPU with the tiled
  kernel the largest takes 11.5 s and no crop more than 14.4 s.
- Speculative decoding (own multi-token-prediction head, 10 images, task-vocabulary model): GPU 3 draft tokens,
  78 % accepted, decode 44.4 -> 68.9 ms/token; CPU 57.1 -> 45.0 ms/token.
- Frequency scaling: encoder follows the CPU clock, prefill the GPU clock, decode mostly the GPU clock; per-phase
  switching takes effect within 50 ms but reaches the same latency-energy points as the best fixed setting.

## Full latency table (paper Table 1 shows the endpoints)

| Configuration | Median (s) | p90 (s) | Speed-up within clock (95 % CI) | Exact (of 39) |
|---|---|---|---|---|
| Default clocks: baseline (ViT on CPU) | 4.87 | 33.6 | 1.00 | 20 |
| + tiled ViT kernel | 3.75 | 13.9 | 1.33 (1.26-1.50) | 20 |
| + task-vocabulary head | 3.12 | 13.3 | 1.53 (1.50-1.71) | 20 |
| + early stop | 2.23 | 12.3 | 2.15 (2.13-2.23) | 20 |
| Maximum clocks: baseline | 3.39 | 23.9 | 1.00 | 20 |
| All three changes | 1.51 | 8.4 | 2.23 (2.20-2.30) | 20 |
| + 384-token cap | 1.51 | 2.7 | 2.23 (2.21-2.31) | 20 |

Clocks alone: 1.43x; combined with the changes: 3.20x against the default-clock baseline. One answer changes,
from one wrong date to another, when the encoder moves to the GPU. Battery 36-38 C over the 100-minute run.
The 384-token cap costs 5.6 points of single-frame accuracy with the on-device detector (59.0 -> 53.4 %; 1.9 with
the server-grade detector) and raised invented dates on pilot no-date sides from 9 to 17 of 45 frames.

CPU decode with the task-vocabulary head and three speculative tokens: 70 -> 45 ms/token.

## Energy

Idle with the model loaded: 7.2 W (7.5-7.8 W at maximum clocks). Default clocks: energy a read adds above idle
8.7 -> 3.2 J (0.37x), total 43.7 -> 19.6 J (0.45x). Maximum clocks: 13.4 -> 4.9 J (0.36x), total 40.6 -> 16.2 J.
Maximum clocks lower total energy (16.2 vs 19.6 J) but raise the energy added above idle 1.5x (4.9 vs 3.2 J).

## Prompt-order pitfall

Placing the instructions before the image lets the server reuse 187 tokens; accuracy on dated products is
unchanged (74.2 vs 74.0 %), but the model (fine-tuned with the image first) invents a date for 24 of the 25
undated products instead of 7. We keep the image first.

## Localisation cost and accuracy

The server-grade detector takes 6.2 s per frame on the headset; the mobile detector 0.39 s on a 960 px frame and
1.24 s on a full 1728x1728 frame; recognition adds 59 ms per line (32 lines at the median), 3.3 s per real frame
(p90 5.1 s). With the mobile detector single-read accuracy drops from 63.4 to 58.4 %. The headset with all three
changes reads the same 544 crops at 58.6 % (304 of 519 dated) vs 58.4 % on the desktop backend; same answer on
477. PP-OCRv6 on the same 259 frames: tiny 1.25 s, small 3.50 s, v5 mobile 3.34 s (same session).

## Simulation (paper Sec. 5, one sentence)

545 products, seven simulated frames each (rotation +-3 deg, distance +-10 %, blur, sensor noise, brightness and
contrast +-8 %, JPEG quality 85-92), on-device detector, 1024-token cap. Exact counts abstentions as wrong;
precision is over answered dated inputs.

| Policy | Exact (%) | Coverage (%) | Precision on dated (%) | False dates | Frames read |
|---|---|---|---|---|---|
| One frame: OCR + date rules, no VLM | 29.9 | 37.8 | 79.2 | 3/175 | 1.0 |
| One frame: VLM | 59.0 | 100.0 | 59.0 | 70/175 | 1.0 |
| One frame: VLM confirmed by OCR | 27.3 | 28.0 | 97.2 | 0/175 | 1.0 |
| Vote over 3 | 64.0 | 100.0 | 64.0 | 10/25 | 3.0 |
| Until 2 agree | 64.8 | 99.4 | 65.2 | 6/25 | 2.7 |
| Vote over 5 | 65.4 | 100.0 | 65.4 | 6/25 | 5.0 |
| Answer if 3 of 5 agree | 60.0 | 78.8 | 76.1 | 4/25 | 5.0 |
| Until OCR confirms or 2 agree | 65.6 | 99.4 | 66.0 | 6/25 | 2.4 |
| Oracle: any of 7 frames correct | 80.2 | | | | |

Modelled time (cost models fitted to headset measurements; read time vs prompt tokens at maximum clocks,
R^2 = 0.875 over 78 reads): one frame 2.6 s median; until 2 agree 8.0 s (7.3 s with the 384-token cap; p90 27 ->
15 s); voting over 5 or 7 frames adds under one point for 2-3x the time. The cost model underestimates
localisation on real frames (2.4 vs 3.3 s). Figure: `figures/simulation_latency_accuracy.png`.
Repeated errors in simulation: 39 % of pairs of wrong reads of one image are identical (945 of 2425); "April
2027, no day" is emitted on 161 frames of 62 images.

## Full real-video table (paper Table 2)

PP-OCRv5 mobile, 37 held-out products, 111 dated clips, 37 no-date sides; decisions from desktop reads; time is
the serial sum of per-frame headset costs, median (p90).

| Rule | Correct | Wrong | No date | Abstain | Coverage % | False | Precision % (95 % CI) | VLM calls/clip | Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| VLM repeat (until 2 agree) | 63 | 25 | 20 | 3 | 79.3 | 16 | 60.6 (50-71) | 3.0 | 26.2 (46.8) |
| Gated VLM repeat (fixed policy) | 63 | 24 | 13 | 11 | 78.4 | 11 | 64.3 (53-75) | 2.8 | 22.2 (40.5) |
| Until OCR confirms or 2 agree | 65 | 24 | 20 | 2 | 80.2 | 16 | 61.9 (52-72) | 2.7 | 22.4 (45.1) |
| OCR cross-check, as specified | 53 | 0 | 0 | 58 | 47.7 | 0 | 100.0 | 5.1 | 43.9 (94.3) |
| OCR cross-check, OCR-date skip (post hoc) | 53 | 0 | 0 | 58 | 47.7 | 0 | 100.0 | 0.7 | 19.2 (33.8) |
| OCR first parsed date (post hoc) | 53 | 15 | 0 | 43 | 61.3 | 2 | 75.7 (62-87) | 0 | 15.6 (28.9) |
| OCR repeat, 2 frames (post hoc) | 49 | 3 | 0 | 59 | 46.8 | 0 | 94.2 (84-100) | 0 | 18.9 (30.2) |
| OCR repeat, 3 frames (post hoc) | 47 | 1 | | | 43.2 | 0 | 97.9 | 0 | 19.4 (30.4) |
| OCR repeat, 4 frames (post hoc) | 44 | 0 | | | 39.6 | 0 | 100.0 | 0 | 20.4 (31.6) |

Headset's own reads (871 of 1036 frames identical to the desktop): VLM repeat 62/26/13 false; gated 62/25/10;
cross-check 54/0/0, 19.5 (33.8) s. Paired, cross-check vs OCR repeat (2): 7 clips gained, 3 lost, net +4 (95 %
product-bootstrap CI -3 to +11). Posture (gated VLM repeat correct): bent arm 24, close 22, straight arm 17 of 37;
the cross-check abstains on 13 / 19 / 26. Repeated errors: 35 % of pairs of wrong reads within a clip identical
(895 of 2569) vs 4.8 % across products; 41 % of pairs of invented dates on no-date sides (493 of 1197).

## PP-OCRv6 (paper Table 3)

| OCR model | OCR date correct per dated frame | Gated VLM repeat precision | OCR repeat (2) | Cross-check correct / wrong / false (precision, 95 % CI) |
|---|---|---|---|---|
| PP-OCRv5 mobile | 38.5 % | 64.3 % | 94.2 % | 53 / 0 / 0 (100.0) |
| PP-OCRv6 tiny | 26.5 % | 64.1 % | 90.2 % | 45 / 1 / 1 (95.7, 85-100) |
| PP-OCRv6 small | 39.0 % | 63.4 % | 86.7 % | 51 / 3 / 0 (94.4, 87-100) |
| PP-OCRv6 medium | 43.9 % | 62.7 % | 85.3 % | 60 / 3 / 1 (93.8, 87-99) |

At no more errors than the cross-check, OCR repeat (2-4 frames) has 9 (v5), 11 (tiny) and 11 (medium) fewer
correct dates; with v6 small no OCR-repeat setting is as precise. Every confirmed v6 error is listed in
`data/real/clips_ppocrv6/ppocrv6_confirmed_errors.csv`.

## Packages with a second printed date

Six of the 37 products (`data/real/multidate_products.txt`). Precision on dated clips:

| OCR model | Cross-check, single-date (31) | Cross-check, multi-date (6) | Gated VLM repeat, single / multi |
|---|---|---|---|
| PP-OCRv5 mobile | 100 % (45/0) | 100 % (8/0) | 74.7 / 58.3 % |
| PP-OCRv6 tiny | 97.4 % (38/1) | 100 % (7/0) | 78.5 / 61.5 % |
| PP-OCRv6 small | 97.8 % (44/1) | 77.8 % (7/2) | 73.3 / 56.2 % |
| PP-OCRv6 medium | 98.1 % (51/1) | 81.8 % (9/2) | 75.3 / 52.9 % |

## Offloading estimate

A GPU server 16 ms away on campus Wi-Fi reads a median crop (44 kB) in 0.20 s: offloading the read takes about
3.5 s per frame plus transfer, nearly all on-headset localisation, against 7.0 s on device (median localisation
plus read per frame).

## Test-split screening

The split is image-level. Screening every test image against its nearest training images (DINOv2 embeddings, 189
candidate pairs checked by eye) found no shared product among the screened pairs, but 13 test images whose
product line, in another flavour, is in training; without them the headset reads 58.9 % (298/506; 95 % CI
54.3-63.0) against 58.6 % with them. Embedding screening can miss a product photographed very differently.

## Tuned OCR-only baseline (paper Sec. 5)

OCR-only rule OCR(k, tau): a date counts only if the recogniser's confidence in its line is >= tau; answer the
first date counted k times. Tuned on the simulated photos only (`policies/ocr_conf_tune.py`,
`data/measurements/ocr_conf_choice.json`, registered before any held-out evaluation): no setting reached the
OCR cross-check's development precision (best 88.9 % vs 96.0 %), so two fallbacks were registered: (a) the most
precise setting, k=2, tau=0.99; (b) the coverage-matched setting, k=3, tau=0.80. Held-out (37 products,
`policies/ocr_conf_eval.py`, output `data/measurements/ocr_conf_eval_2026-11-24.txt`):

| Rule | Correct | Wrong + false | Precision | Median time (s) |
|---|---|---|---|---|
| OCR cross-check (OCR-date skip) | 53 | 0 | 100 % | 19.2 |
| OCR-only (a) k=2, tau=0.99 | 28 | 0 | 100 % | 21.2 |
| OCR-only (b) k=3, tau=0.80 | 47 | 1 | 97.9 % | 19.4 |
| OCR repeat, k=2, no threshold | 49 | 3 | 94.2 % | 18.9 |

Paired by product (5000 resamples): cross-check minus (a) +25 correct (95 % CI +14..+36), same errors; minus (b)
+6 (-2..+14), one error fewer. The pilot products are uninformative here: OCR parses a date on 1 of their 63
dated frames. Confidence scores come from a rerun of the same OCR whose text is identical on all 1120 frames
(`data/real/ocr_scores_v5.json`).

## Live decision loop on the headset (paper Table 4)

`live/liveloop.cpp` runs on the Quest: sampled frames of each recorded clip arrive every 0.75 s, the loop
localises the newest frame (PP-OCRv5 mobile, ONNX Runtime, 4 CPU threads) and drops older ones, sends the crop
to the persistent llama-server asynchronously (reading overlaps with localising the next frame), and abstains
after 7 examined frames or at the clip's end. VLM replies are the headset's own; the date parsed from the OCR
text is taken from the offline pipeline (`live/make_live_plan.py`). Outputs in `data/real/live/`, summary with
`python policies/live_eval.py data/real/live/*.tsv`:

| Run | C / W / no-date / abstain / F | Cov. | Prec. | Decision median (p90) | To correct | To abstain | VLM calls |
|---|---|---|---|---|---|---|---|
| Gated VLM repeat | 63 / 15 / 9 / 24 / 4 | 70.3% | 76.8% | 17.2 (36.0) s | 17.0 (39.9) s | 17.6 (22.2) s | 2.26 |
| OCR repeat | 47 / 2 / 0 / 62 / 0 | 44.1% | 95.9% | 15.5 (20.0) s | 9.2 (17.8) s | 16.2 (19.9) s | 0 |
| OCR cross-check | 52 / 1 / 0 / 58 / 0 | 47.7% | 98.1% | 15.9 (21.2) s | 10.5 (19.7) s | 16.6 (21.3) s | 0.56 |
| Cross-check, stock read, 37 bent-arm clips | 23 / 1 / 0 / 13 / – | 64.9% | 95.8% | 17.9 (34.7) s | 18.4 (35.2) s | 17.8 (28.9) s | 0.92 |
| Cross-check, optimised read, same clips | 23 / 1 / 0 / 13 / – | 64.9% | 95.8% | 15.2 (20.9) s | 10.6 (19.7) s | 17.2 (20.9) s | 0.95 |

The cross-check's one wrong date (p013, side a) is the production date of a package that prints two dates.
Stock and optimised reads give the same answer on all 37 bent-arm clips. Per-frame times while both run:
localisation median 3.5–3.7 s (p90 5.5 s), VLM read median 2.5–2.8 s (p90 12 s, large crops); stock read median
8.1 s. Paired by product (10,000 resamples), the cross-check has 14 fewer wrong answers than gated VLM repeat
(95% CI [7, 22]) and 11 fewer correct ones ([3, 20]); against OCR repeat, +5 correct ([−2, +12]) and −1 wrong
([−6, +3]).

## On-device localisation port (live/onloc.hpp)

C++ port of the whole offline localisation (PaddleOCR 3 pipeline with PP-OCRv5 mobile detector and latin
recogniser: DB post-processing, quad sorting, rectified line crops, batched recognition, CTC decoding; then the
gate level, the crop and the date rules), so that the live loop (`live/liveloop2.cpp`) needs nothing from the
offline pipeline. Checked against the offline pipeline on all 2292 sampled frames of the 148 held-out clips
(`live/onloc_dump.cpp`, `live/onloc_compare.py`; per-frame output in `data/real/live2/onloc_port_2292_frames.tsv.gz`):

| | Port vs offline |
|---|---|
| Same OCR date | 96.5% of frames (both a date 728, offline only 35, port only 32, different 14) |
| Same gate level | 92.5% |
| Crop box IoU | median 0.995; >= 0.9 on 81.4% |
| OCR date correct on dated frames | 38.7% (port) vs 38.9% (offline); wrong 86 vs 88; false on no-date frames 5 vs 3 |

Recognised text is rarely identical line for line: on the same probability map the port reproduces the line
boxes within 1 px for 46 of 47, but recognition depends on batching and padding (the ONNX recogniser fed
PaddleOCR's own crops one at a time changes 6 of 49 lines).

## Live loop, fully on device (2026-11-26)

OCR (port in `live/onloc.hpp`) and VLM both on the headset; 148 clips per run, frames every 0.75 s, budget 7 frames.
Files: `data/real/live2/live2_*.tsv`; evaluate with `policies/live_eval.py`, paired product-level bootstrap with `policies/live_paired.py`.

| Rule | C / W / F | Coverage | Precision | Decision s, median (p90) | To correct s | VLM calls |
|---|---|---|---|---|---|---|
| Gated VLM repeat | 57 / 14 / 4 | 64.0% | 76.0% | 16.9 (38.2) | 15.7 (41.1) | 2.30 |
| OCR repeat (k=2) | 43 / 2 / 0 | 40.5% | 95.6% | 14.9 (19.5) | 8.9 (15.9) | 0 |
| Tuned OCR (k=3, conf >= 0.80) | 38 / 1 / 0 | 35.1% | 97.4% | 15.5 (20.6) | 12.1 (20.3) | 0 |
| OCR cross-check | 48 / 1 / 0 | 44.1% | 98.0% | 15.6 (21.5) | 9.9 (24.9) | 0.53 |
| Cross-check, stock runtime | 49 / 1 / 0 | 45.0% | 98.0% | 16.7 (33.8) | 18.4 (45.0) | 0.52 |

Paired vs the cross-check (37 products, 95% CI): gated +17 wrong-or-invented [9, 25]; OCR repeat -5 correct [-11, 1];
tuned OCR -10 correct [-18, -3], +0 errors [-3, 3]; stock runtime: same answer on 147/148 clips.

### Under a rendering load (2026-11-26)

Cross-check, optimised runtime, with Meta's Discover sample app rendering in the foreground for the whole run
(`live/watch_fg.sh` checked the foreground every 30 s): 49 / 2 / 0, coverage 45.9%, precision 96.1%, decision
17.8 (25.0) s, to correct 12.8 (31.4) s, VLM calls 0.52. Per frame, localisation 3.46 -> 4.81 s (median) and a
read 2.68 -> 3.37 s versus the run without rendering. Paired: +1 wrong [0, 3], +1 correct [-5, 6]; same answer on
140/148 clips. The added error (p026_d) is a 29 read as 28 by both OCR and VLM on a later frame.

## Reading beside rendering (2026-11-27; paper Sec. 6, Figure 4, Table 5)

Foreground app: Meta's Discover sample, 72 Hz, one scene, headset at rest; reader = live loop (cross-check, replayed
clips) in 10-minute blocks, alternating order; per-second compositor line (VrApi) logged on the headset.
Scripts: `live/run_compositor.sh`, `live/compositor_eval.py`; logs: `data/compositor/`; figure: `figures/fig_render.py`.

| Condition (2 blocks each) | App fps | Missed refreshes (stale) | s below 72 fps | Longest run | App GPU p95 |
|---|---|---|---|---|---|
| App alone | 72.7 | 0.06 % | 0-1 | - | 2.8 ms |
| + optimised reader (default priority; original / priority-capable server) | 62.7 / 61.4 | 18.2 % / 20.1 % | 251 / 297 | 31 / 37 s | 81 / 86 ms |
| + stock reader (vision encoder on CPU) | 69.6 | 6.5 % | 92 | 6 s | 9.2 ms |
| + optimised reader, low GPU context priority | 72.3 | 3.3 % | 38 | 2 s | 11.7 ms |

80-85 % of the misses fall in seconds with a VLM read in progress (app ~26 fps then); OCR on the CPU alone leaves 72 fps.
Priority: the Adreno driver refuses cl_khr_priority_hints (clCreateCommandQueueWithProperties -> CL_INVALID_VALUE)
but lists and accepts cl_qcom_priority_hint (context property 0x40C9, low = 0x40CC); patch
`patches/opencl-gpu-priority.patch`, enabled with GGML_OPENCL_CONTEXT_PRIORITY=low. Cost on the clips each block
reaches: median read 4.1 -> 5.2 s, median time to a correct date 11.1 -> 11.8 s (stock: 22.4 s); no wrong or false dates.

Tails per block (paper Table 5): worst one-second sample 73 stale refreshes (a whole second) with the optimised or
stock reader, 14-27 at low priority; compositor tears per minute 0.6-1.0 alone, 8.7-9.7 stock, 33-55 optimised,
33-46 optimised at low priority. Tears fall almost only in seconds overlapping a VLM read: 3.4-3.6 per second at
default priority, 1.9-2.5 at low, 0.3 with the stock reader, ~0.1 otherwise. Low priority protects the app's frames
but not all of the compositor's deadlines; next test: shorter GPU kernels (smaller ubatch).

## Faster localisation variants (2026-11-27, negative)

`live/exp3/`: detector input capped at 960 / 1280 px and skipping lines with width/height > 12, on all 2,292 frames
(x86, relative times). 960 px: 2.3x faster per frame but the cross-check (with desktop VLM reads) falls from 51 to
39 correct dates; the line filter removes only ~0.6 lines per frame and saves nothing. Outputs: data/real/live2/exp3_*.tsv.gz.

## Strict day scoring (paper Table 2, "Strict" column)

The main tables accept any day when the ground truth prints only month and year. Counting an added day as wrong
(`policies/replay_time.py`, column `strict`), correct / wrong on the 111 dated clips: VLM repeat 60/28, gated VLM
repeat 60/27, repeat or cross-check 62/27, OCR first date 52/16, OCR repeat 47/5, tuned OCR only 44/4, cross-check
50/3. Over the four OCR models the cross-check keeps 89-94 % precision, OCR repeat 81-90 %. Live replay (Table 4
runs): cross-check 45/4 (lenient 48/1), OCR repeat 40/5 (43/2).

## Timed estimate with PP-OCRv6 tiny (paper Sec. 5.2)

`policies/timed_ocr_model.py` (output: `data/measurements/timed_ocr_model_2026-12-01.txt`). Pipelined like the live
loop, all seven frames available at once (optimistic: on PP-OCRv5 it gives 32 and 27 correct by 10 s for OCR repeat
and the cross-check, where the live replay measured 27 and 24). PP-OCRv6 tiny localisation measured on 259 of the
1,036 frames, the rest scaled by the median tiny/v5 ratio 0.38. Correct / wrong / false by deadline:

| | 5 s | 10 s | 20 s | 30 s | all |
|---|---|---|---|---|---|
| v5 OCR repeat | 4/0/0 | 32/0/0 | 45/0/0 | 49/2/0 | 49/3/0 |
| v5 cross-check | 4/0/0 | 27/0/0 | 47/0/0 | 52/0/0 | 53/0/0 |
| v6 tiny OCR repeat | 31/1/0 | 37/1/0 | 37/4/0 | 37/4/0 | 37/4/0 |
| v6 tiny cross-check | 13/0/0 | 33/1/1 | 42/1/1 | 43/1/1 | 45/1/1 |

## Discover, 148 clips at both GPU priorities (2026-11-28)

`data/real/live2/disc_prio148/`: the 148 clips in four blocks (D L L D, one half of the clips per block, Discover in
front). Cross-check correct / wrong / false: default 51/2/0, low priority 49/2/0; same answer on 146 of 148 clips;
30 and 52-53 VLM reads per block for each half of the clips at either priority.

## Toybox, OCR only against the cross-check (2026-12-01; paper Table 5, last panel)

`data/real/live2/toy_ocr_vs_vlm/`: Meta's Toybox sample (90 Hz) in front; blocks O D L L D O, each block one half
of the 148 clips; the text finder on two cores (`taskset 30`, 2 threads) in every block. O = OCR only
(`ocronly`: the ocr2 / conf3_80 / conf2_99 rules on the same frames), D / L = cross-check at default / low GPU
priority. Outcomes: OCR repeat 45/3/0, cross-check 45/2/0 (default) and 47/1/0 (low). By 10 s the low-priority
cross-check has 15 fewer correct dates than OCR repeat (95 % product CI -24 to -7); overall +2 (-3 to +7).
Compositor (`live/compositor_split.py`): stale 5.4-5.9 / 16.7-23.1 / 4.9-5.0 %, tears 1.3 / 42-86 / 38-77 per
minute, app GPU p95 5.9-6.1 / 79-98 / 9.0-9.7 ms for O / D / L.

## Matched-work GPU sharing (2026-12-02; paper Table 6)

`bench/matched_gpu.py`: the same 24 crops (seeded sample of held-out frames with an OCR date, `crops.txt`), one
every 25 s from the block start, same model, task-vocabulary head, image-first prompt and stop rule, no OCR; only
the vision encoder's placement (G = GPU, C = CPU with `--no-mmproj-offload`) and the GPU context priority (D/L)
vary. Order A GD CD GL CL CL GL CD GD A, 10-minute reader blocks, 5-minute app-alone blocks; one session per app.
Every reader block returns the same 24 answers. Analysis: `live/matched_eval.py <session>`.

| Condition | Read median (s) | Discover stale % | Discover tears/min | Toybox stale % | Toybox tears/min |
|---|---|---|---|---|---|
| App alone | - | 0.00-0.07 | 1.8-2.0 | 0.00 | 4.2-4.5 |
| GPU, default | 3.85-3.99 | 26.2-26.8 | 116-117 | 23.1 | 127-128 |
| GPU, low | 4.64-5.10 | 1.6-2.0 | 99-101 | 1.6-1.7 | 142-145 |
| CPU, default | 6.82-7.48 | 10.1-10.7 | 19-21 | 10.9-11.3 | 56-57 |
| CPU, low | 7.26-8.55 | 0.6-1.2 | 21 | 0.8-0.9 | 51-54 |

Longest dip below rate: GD 13-21 s, CD 10-11 s, GL 0-6 s, CL 0-2 s. Queueing: with the encoder on the CPU, the
largest crops (about 1,200 prompt tokens, 34-51 s reads) delay the next arrivals by up to 68 s. Notes: the Discover
session's Wi-Fi adb link dropped after block 7 had finished its reads; its end time is its scheduled end (start +
600 s) and blocks 8-10 ran over USB (block 2 over Wi-Fi and block 9 over USB agree: 26.8 vs 26.2 % stale). Toybox
was started fresh by adb for its session and rendered a lighter scene (app GPU p95 0.9 ms against 7.1 ms in the
earlier Toybox runs).

## Live replay with PP-OCRv6 tiny (2026-12-02; paper Table 4, last rows)

The on-device port (`live/onloc.hpp`) with PP-OCRv6 tiny's ONNX models and its own 6,904-character dictionary
(`live/v6tiny/v6tiny_dict.txt`); the PaddleOCR pipeline uses the same detector settings for v6 tiny as for v5
(thresh 0.3, box 0.6, unclip 1.5, limit side 64, min). Port vs. offline PaddleOCR on the 1,036 sampled frames (x86):
same OCR date on 209 of the 213 frames where both parse one (19 only offline, 16 only the port); OCR date correct
on 209 vs. 206 of 777 dated frames (`data/real/live2/onloc_port_v6tiny_2292_frames.tsv.gz`).
Runs (`live/run_v6t_live.sh`, no foreground app, as the PP-OCRv5 runs of Table 4):
OCR repeat 36/4/0, coverage 36.0 %, precision 90.0 %, decision 10.2 (13.3) s, correct 4.6 (7.4) s;
cross-check 46/1/0, 42.3 %, 97.9 %, 10.4 (14.2) s, 7.0 (14.4) s, 0.45 VLM calls per clip. Strict scoring: 34/6 and
43/4. Cross-check minus OCR repeat (correct, 95 % product CI): 5 s -11 [-18, -5]; 10 s -4 [-14, 6]; 15 s +6 [-2, 14];
20 s +8 [1, 16]; all +10 [4, 17], wrong or false -3 [-7, 0]; all 10 discordant clips favour the cross-check.
Against the PP-OCRv5 cross-check: 46 vs 48 correct (-2 [-9, 5]), +12 [5, 20] by 7.5 s.
The timed estimate (`policies/timed_ocr_model.py`) had predicted 37/4/0 and 45/1/1.

Tuned OCR only with PP-OCRv6 tiny (same run and frames as OCR repeat; k=3, confidence >= 0.80, fixed on simulated
photos): 34/2/0, precision 94.4 %, correct 6.7 (10.6) s; conf2_99: 13/0/0. Cross-check minus tuned OCR only:
5 s +4 [-3, 11]; 10 s +3 [-5, 11]; 15 s +8 [1, 16]; all +12 [6, 19], wrong or false -1 [-4, 2].

## Matched end-to-end beside a heavy app (Quill Player demo scene, 2026-12-04)

`data/compositor/matched_e2e_quill/` (script `live/run_matched_live.sh`, keeper `live/keep_front.sh`). Quill Player
opens into the same animated scene without input: app GPU 10.1 ms median / 10.4 ms p95 alone, 72 Hz, GPU level 4
(both app-alone blocks). Every reader block runs the full live loop (on-device OCR on cores 4-5, 2 threads, OCR
cross-check) over the same 30 clips (`live_plan_m30.txt`: seeded 22 dated + 8 no-date sides). Order A GD CD GL CL X X
CL GL CD GD A, all 12 blocks valid, app never left the front. X = whole VLM on the CPU (-ngl 0 --no-mmproj-offload
--no-op-offload).

| Cond | Stale % | Tears/min | Stale % in VLM seconds | Read median (s) | Correct by 10/20/30 s / end (of 44) | Wrong+false |
|---|---|---|---|---|---|---|
| A (alone) | 0.00-0.03 | 0.2-0.4 | - | - | - | - |
| GD | 15.9-17.2 | 19-24 | 73-75 | 3.2-4.3 | 5 / 14 / 16 / 18 | 1 |
| GL | 0.92 | 26-28 | 0.9 | 18.0-23.8 | 0 / 3 / 5 / 17 | 1 |
| CD | 6.7-6.8 | 6.9-7.4 | 16 | 9.6-9.9 | 1 / 6 / 10 / 16 | 0 |
| CL | 0.55-0.58 | 8.0-8.1 | 0.2 | 19.2-25.3 | 0 / 2 / 6 / 16 | 1 |
| X | 0.45-0.47 | 0.7-1.2 | 0.0-0.1 | 21.6-22.6 | 0 / 2 / 7 / 16 | 0 |

OCR-only seconds: 0.9-2.2 % stale in every condition (beside Toybox on 2026-12-03: 15-20 %, i.e. Toybox is
CPU-sensitive). Low priority removes the app's stale frames but beside this app slows reads 5-6x; the CPU encoder
cuts tears ~70 %; the whole VLM on the CPU brings tears to the app-alone level with no stale frames, at the cost of
answers: by 20 s, 2 correct dates against 14 at GPU/default.

OCR only beside Quill (`data/compositor/matched_e2e_quill/ocr_only/`, same day, same script with condition O:
`run_live2.sh ... ocronly`, no VLM server; order A O O A, all valid; app alone 0.03-0.04 % stale, 0.0-1.0
tears/min): 0.87-0.88 % stale, 1.1-1.4 tears/min. Same 30 clips per block, correct by 10/20/30 s / end (of 44),
wrong+false: OCR repeat (ocr2) 6 / 12 / 14 / 14, 0; tuned OCR only (conf3_80) 2 / 8 / 8 / 8, 0; conf2_99
2 / 6 / 6 / 6, 0. Median time to a correct date: OCR repeat 10.6 s (cross-check GD 12.5 s, CD 21.9 s, X 31.1 s).

## Per-kernel GPU time of one read (2026-12-04)

`data/kprof/`: profiling build of llama-mtmd-cli (GGML_OPENCL_PROFILING=ON, OpenCL event timestamps), headset idle,
tiled kernel enabled (GGML_OPENCL_A7X_F32_LM_BYPASS=0), two held-out crops (452 and 1,187 visual tokens).
E = encoder on the GPU, language model on the CPU; L = encoder on the CPU, language model on the GPU (prefill +
decode); `_ub<N>` = ubatch size N (default 512). Analysis: `python kan.py *.csv.gz` after gunzip.

| Run | Kernels | GPU ms | Max kernel (ms) | Kernels > 13.9 ms (share of GPU time) |
|---|---|---|---|---|
| 452 tok, E | 335 | 1511 | 72.5 (mul_mat_f32_f32) | 14 (61 %) |
| 1187 tok, E | 335 | 14194 | 760.2 (mul_mat_f32_f32) | 76 (95 %) |
| 452 tok, L | 21324 | 2319 | 9.8 (gated_delta_net) | 0 |
| 1187 tok, L | 22207 | 4768 | 18.5 (mul_mm_f16_f32_kq) | 44 (15 %) |
| 452 tok, L, ub 128 | 23090 | 2518 | 6.2 | 0 |
| 1187 tok, L, ub 128 | 28388 | 5286 | 8.2 | 0 |
| 452 tok, L, ub 64 | 25739 | 2869 | 3.1 | 0 |
| 1187 tok, L, ub 64 | 36347 | 6362 | 4.3 | 0 |

In the encoder, half of the attention matrix products still use the unblocked F32 kernel (12 calls, 57-63 % of
encoder GPU time); the tiled kernel takes the other 12. ubatch 128 bounds every language-model kernel below 8.3 ms
at +9-11 % GPU time; ubatch 64 below 4.4 ms at +24-33 %.

### Bounded prefill kernels beside Quill (ubatch 128, 2026-12-04 afternoon)

`data/compositor/matched_e2e_quill/ubatch128/`, same script and 30 clips; order A BD BL X X BL BD A, all valid.
BD/BL = encoder on the CPU with `-ub 128` (every language-model kernel <= 8.2 ms, see the kernel table above).
App alone: 0.00-0.01 % stale, 0.0-1.8 tears/min.

| Cond | Stale % | Tears/min | Tears/s in VLM seconds | Read median (s) | Correct by 10/20/30 s / end (of 44) | Wrong+false |
|---|---|---|---|---|---|---|
| BD | 6.49-6.51 | 4.0-5.7 | 0.20-0.26 | 9.9-10.3 | 1 / 4 / 10 / 14 | 2 |
| BL | 0.01-0.03 | 5.6-5.7 | 0.19-0.20 | 22.8-27.8 | 0 / 1 / 2 / 13 | 2 |
| X | 0.02 | 0.6-0.7 | 0.01 | 16.5-18.2 | 0 / 4 / 7 / 12 | 2 |

Against the morning session (CD 7, CL 8 tears/min, X 0.7-1.2), bounding kernels to <= 8.2 ms cuts tears 20-40 %
at the same read time but leaves them far above the whole VLM on the CPU (same-session X: 0.6-0.7). With an app at
10.4 ms of each 13.9 ms frame, GPU work by the reader of any length costs compositor deadlines. Answers vary between
sessions (X ends at 12 here, 16 in the morning), so compare answers within a session.

## Table 2 from headset reads, single-read baselines, and what the VLM adds (2026-12-04)

Table 2 now uses the headset's own VLM reads (deployed configuration; every one of the 1,036 frames was read on the
headset). Headset and desktop reads agree on 871/1036 frames (84 %). `policies/replay_time.py` (output
`data/measurements/replay_time_2026-12-04.txt`) gained two baselines: VLM single read (the first frame's answer)
and VLM first date (first date read; not in the paper). Headset reads, correct / wrong / false: VLM single read
51/38/15 (prec 49.0 %), VLM repeat 62/26/13, gated VLM repeat 62/25/10, repeat or cross-check 63/26/13, OCR
cross-check 54/0/0 (strict 51/3). Paired cross-check vs OCR repeat: 8 gained, 3 lost, net +5 (95 % product
bootstrap -3 to 13).

Discordant clips (headset reads): on all 8 clips the cross-check gains, OCR found the correct date on exactly one
of the seven frames (the VLM on 1-7, median 5): p014_d, p022_a, p022_d, p024_a, p029_b, p035_a, p039_a, p039_d.
On the 3 it loses (p010_b, p030_a, p030_b), OCR read the date on 6-7 frames and the VLM on none.

Matched Discover (Table 6) duty cycle: reads have a long tail (GD p90 14.7 s), so with the encoder on the GPU they
overlap 190 of ~600 s per block (32 %), in which 79 % of refreshes are stale (`live/matched_eval.py`).
Toybox app alone for Table 5 (session comp_toybox1, 2026-11-30): 0.00-0.01 % stale, 0.3-0.4 misses/min, 7.1 ms.

## Offline -> real time, paired latency, deadline band (2026-12-04, paper Sec. 6.2)

Same first seven frames per clip, headset VLM reads, OCR dates from the C++ port (`data/real/live2/onloc_port_2292_frames.tsv.gz`)
instead of the offline pipeline: cross-check 54/0/0 -> 51/0/0, OCR repeat 49/3/0 -> 51/4/0. Live (Table 4): 48/1/0 and
43/2/0, so frame dropping costs the cross-check 3 and OCR repeat 8 (it needs two frames).
Live PP-OCRv5 cross-check minus OCR repeat (`policies/live_deadline.py data/real/live2/live2_ocronly.tsv:ocr2
data/real/live2/live2_xcheck_opt.tsv`): final +5 [-1, 11]. (2026-12-09: live_deadline.py now times decisions when the
loop acts and shares its bootstrap with figures/fig_deadline.py and live/ocrfirst_session.py: 10,000 product resamples,
seed 0. With act times the band is below zero at 5.75-8.25 s and never above; by 10 s -7 [-17, 2], by 20 s -1 [-7, 5],
end +5 [-1, 11] in both script and figure. Toybox -15 [-24, -7], PP-OCRv6 tiny +10 [4, 17], OCR-first traces +7 [3, 12]
and all Table 7 intervals are unchanged.) (The older `data/real/live/` runs give 47/52; the paper uses live2.)
Correct-date latency on the 45 clips (24 products) that the optimised, stock and beside-Discover cross-check runs
all get right: medians 9.0 / 17.9 / 12.5 s; paired median delay stock +7.2 s [6.0, 9.6], Discover +2.2 s [1.9, 2.9].

## Misses during reads; "no date" answers (2026-12-04, paper Sec. 6.1 and 7)

Beside Quill (matched_e2e_quill, `live/compositor_split.py`): share of compositor misses in seconds with a VLM read
in flight: GD 96.8 %, GL 97.9 %, CD 92.1 %, CL 93.9 % (VLM on the GPU), X 34.4 % (whole VLM on the CPU; 25 misses).
"No date" answers and abstentions (headset reads, 111 dated clips / 37 no-date sides): VLM single read says "no
date" on 22 dated clips and 22 no-date sides; VLM repeat 21 / 24 (abstains on 2 dated); gated VLM repeat 15 / 13
(abstains on 9 dated and 14 no-date); OCR repeat and the cross-check never say "no date" (abstain on 59 / 57 dated
and all 37 no-date sides).
Matched replay read times (Table 6 "Read"): Discover GD 3.85-3.92, CD 6.87-7.48, GL 4.69-5.10, CL 8.38-8.55 s;
Toybox GD 3.94-3.99, CD 6.82, GL 4.64, CL 7.26-7.27 s.

## Offline baselines and strict counts from the Codex co-author discussion (2026-12-04, paper Sec. 6-7)

- Same-crop OCR retry (`policies/crop_retry.py`, output `data/measurements/crop_retry_2026-12-04.txt`): the desktop
  x86 build of the headset OCR port rerun on the saved x2 crops in place of the VLM. Strict C/W/F, OCR repeat /
  crop retry / cross-check (desktop VLM reads): PP-OCRv5 47/5/0, 42/5/0, 50/3/0; PP-OCRv6 tiny 35/6/0, 39/4/1, 42/4/1.
- Single-sighting rule on the live OCR-only traces (recogniser confidence >= 0.90 + expiry keyword, OCR repeat as
  fallback): no extra strict correct decision over OCR repeat (40/5/0 either way).
- Strict live (Table 4): v5 cross-check 45/4/0 vs OCR repeat 40/5/0; v6 tiny 43/4/0 vs 34/6/0 (same margins as lenient).
- Strict Quill (Table 7): 4 fewer correct at the end in every condition; by 20 s GPU default 10 (14 end, 5 wrong),
  OCR repeat only 8 (10 end, 4 wrong). The 22 dated Quill clips come from 17 products.
- Matched Toybox read exposure (`live/matched_eval.py data/compositor/matched_toy`): seconds with a read in flight
  171-176 (GD) -> 240-243 (GL) per block; misses per such second 399-410 -> 347-350/min while the block rate rises 127-128 -> 142-145/min.
- Corrections: kernel crops have 452- and 1,187-token *prompts* (not visual tokens); camera saves ~7.47 fps, every
  sixth frame median 0.81 s apart (replays use 0.75 s); 8.2 ms bound is from the two idle kprof reads; p020_c is a
  date printed on a side labelled undated (v6 medium's one false date).

## Frame-matched live margin (2026-12-04, paper Sec. 6.2; `policies/frame_matched.py`, output `data/measurements/frame_matched_2026-12-04.txt`)

OCR repeat applied to the port-OCR results of exactly the frames the cross-check run localised (both rules on the same
evidence). Reproduces the logged decisions (cross-check 48/1/0, OCR repeat own run 43/2/0).
- PP-OCRv5: cross-check 48/1/0 vs OCR repeat on the same frames 40/2/0: +8 (product bootstrap 95% CI [2, 15]).
  By deadline (same frames): 5 s 1 vs 3; 10 s 24 vs 26; 12 s 27 vs 29; 20 s 41 vs 38; end 48 vs 40.
  Frames localised per clip: 3.95 (cross-check run) vs 4.47 (OCR-only run); identical frame ids on 77/148 clips.
- PP-OCRv6 tiny: 46/1/0 vs 30/4/0: +16 [9, 23]; 5 s 11 vs 22; 10 s 31 vs 29; 20 s 44 vs 30. Frames 5.68 vs 6.64.
- Correct before the 12 s clip ends (logged runs): v5 cross-check 27, OCR repeat 32; v6 tiny 34, 36.
- Interpretation: offline (7 consecutive frames, port OCR) the two rules tie at 51; live only ~4 frames spread over the
  clip are localised, which favours single-frame confirmation over two OCR sightings. Replaces the earlier
  "dropped frames decide the margin" reading (which was wrong in direction).

## Loop-act timing and unbiased same-evidence check (2026-12-06, paper Sec. 6.2, Table 4, Fig. 3, Table 7)

- `policies/live_eval.py` now has `act_times()`; `ACT=1` scores VLM decisions at the time the loop acts on them
  (max(read completion, last localisation before the read's log line); live/liveloop2.cpp polls the read only between
  localisations). The paper now uses act times throughout. Cross-check (v5): correct median 9.9 -> 10.9 s (p90 24.9 -> 30.3),
  decision p90 21.5 -> 21.7; beside Discover 12.8 -> 14.9 s; gated 15.7 -> 16.9 s; stock and PP-OCRv6 tiny unchanged.
  Correct by 10 s: cross-check 24 -> 20 (OCR repeat 27); by 12 s 27 -> 26. Paired delays on the 45 common correct clips:
  stock 7.2 -> 6.6 s, beside Discover 2.2 -> 2.7 s. Quill GPU default by 20 s 14 -> 12 (strict 10 -> 8); others unchanged.
  Toybox low-priority cross-check vs OCR repeat by 10 s unchanged (-15 [-24, -7]).
- Fig. 3 (`figures/fig_deadline.py`, output `data/measurements/fig_deadline_act_2026-12-06.txt`): with act times the
  pointwise 95 % band lies below zero at 5.75-8.25 s (cross-check behind) and never above zero.
- Fixed subsets (`policies/fixed_subsets.py`, `data/measurements/fixed_subsets_2026-12-06.txt`): every fixed set of
  4 of the first 7 frames, headset VLM reads. Port OCR: cross-check leads by +1.8 on average (min -2, max +5), lenient;
  +1.5 strict. Offline OCR: +3.9 (+3.7 strict). k = 7 reproduces 54/49 and the port tie 51/51. The retrospective
  "same frames as the cross-check run" comparison (+8) is biased toward the cross-check (its run ends the frame set).

## OCR-first, estimated from the real-time traces (2026-12-06, paper Sec. 6.2, Table 4 last column, Figure 3)

`policies/ocr_first.py` (output: `data/measurements/ocr_first_2026-12-06.txt`; decisions for Figure 3:
`data/real/live2/live2_ocrfirst_from_xcheck_opt.tsv`). OCR-first answers at whichever comes first of OCR repeat (an
OCR date seen on two localised frames) and the cross-check (timed when the loop acts). The cross-check run sends
every localised frame with an OCR date to the VLM, which OCR-first also does until it stops, so the trace is
OCR-first's own up to its decision; reads started before the decision are counted. The script reproduces every
logged cross-check result (idle 48/1/0, 20 correct by 10 s; Quill GD 12/18 (1), etc.).

- Idle headset, vs the separate OCR repeat run: +3 correct by 10 s [-1, 8], +6 by 20 s [2, 11], 50/3/0 against
  43/2/0 at the end (+7 [3, 12]); strict 47/6 against 40/5; 0.45 VLM reads per clip against the cross-check's 0.53.
- PP-OCRv6 tiny: 46/4/0 against OCR repeat 36/4/0 (+10 [4, 17]).
- Beside Toybox, low priority: 21 by 10 s against OCR repeat's 20, 49/3 against 45/3 at the end (+4 [1, 8]).
- Beside Quill (44 dated decisions), correct by 20 s / end (wrong), OCR-first against the cross-check: GD 15/18 (1)
  vs 12/18; GL 11/17 (1) vs 3/17; CD 9/16 (0) vs 6/16; CL 8/17 (1) vs 2/16; X 7/18 (0) vs 2/16; ubatch-128 session
  BD 8/14 (2) vs 4/14, BL 6/14 (2) vs 1/13, X 6/14 (2) vs 4/12. OCR repeat alone (separate session): 12/14 (0).

## Review-17 checks (2026-12-06)

- Table 5 (render) vs 0.5 VLM calls per clip: the Discover cross-check blocks have 13-15 reads per 10 minutes, median
  4 s but up to 25 s (whole-frame and large crops), in flight 21-23 % of the block with 74-78 % of refreshes stale
  then; Toybox default blocks 31-52 reads, in flight 15-24 % of the time (`live/compositor_split.py`).
- Localisation (live OCR-only run, 662 frames, 4 threads, 1728 px detector input): median 3.32 s = detection 1.38 s +
  recognition 1.88 s of ~27 boxes.

## Tears per read-second by crop size (2026-12-06, paper Table 7 "mechanism")

`live/miss_vs_crop.py` (output `data/measurements/miss_vs_crop_2026-12-06.txt`). Per live-loop read: crop tokens from
its OCR box (2x enlarged, 32x32 px per token, whole frames ~980), VrApi Tear counts in the seconds the read overlaps.
With the encoder on the GPU, crops with >= 400 tokens cause 1.3-8x the tears per read-second of crops < 150 tokens
in every session (rank correlation +0.11 to +0.82); with it on the CPU, fewer (-0.11 to -0.76). Discover session 1
(comp_full1 + comp_full1b pooled): optimised (GPU encoder) 0.96 / 1.20 / 1.27 (27 reads); stock (CPU encoder)
0.44 / 0.29 / 0.25 (23 reads). Meta defines Tear as a screen tear when ATW takes too long (Logcat Performance
Statistics Guide). Paper Table 5 now uses the in-session app-alone and stock rows of comp_full1/1b for Discover.
Tears per read and within-read phase (`live/tear_phase.py`, output `data/measurements/tear_phase_2026-12-06.txt`; paper
Table 7 now uses these): crops >= 400 tokens cause 4-23x the tears per read of crops < 150 tokens with the encoder on
the GPU, 1.4-1.8x with it on the CPU; middle seconds of reads >= 3 s: 0.9-6.7 tears/s (GPU encoder) vs 0.2-0.3 (CPU).
Mean read (40 crops, 3 rounds): 10.47 s stock -> 5.83 tiled -> 5.26 task head -> 4.37 early stop (tiled = 76 % of the
mean reduction).

## Fixed-crop, stage-resolved tear rates (2026-12-06, paper Table 7; `live/matched_stage_tears.py`, output `data/measurements/matched_stage_tears_2026-12-06.txt`)

Matched sessions (same 24 crops per block, `bench/matched_gpu.py`). Tears per one-second VrApi sample lying wholly
inside a read's prompt phase (encoder + prefill), so read length cannot inflate the rate. Encoder on the GPU: crops
>= 300 visual tokens 5.6-10.4 tears/s vs 1.3-2.0 for < 300; encoder on the CPU (language model still on the GPU):
0.3-1.3 either way. Crop-paired GPU-CPU difference (bootstrap 95 % CI): Discover D +6.70 [+3.60, +10.02] (15/16
crops), L +3.35 [+1.98, +4.81] (21/24); Toybox D +4.18 [+2.09, +6.48] (18/24), L +3.72 [+1.92, +5.72] (19/24). Rank
correlation of crop tokens with the rate: GPU encoder +0.63 / +0.86, CPU encoder +0.17 / +0.24.

## Coverage-matched accuracy (2026-12-06, paper Sec. 5.1; `policies/coverage_matched.py`, output `data/measurements/coverage_matched_2026-12-06.txt`)

Headset reads, 111 clips. Making VLM agreement stricter (k agreeing valid dates) lowers coverage toward the
cross-check's 48.6 %, but at k = 5 (46.8 % coverage) it still answers 3 wrong dates and 4 dates on dateless clips
(87.5 % precision; gated 43.2 %, 93.9 %), vs 0 and 0 for the cross-check and 3 and 0 for OCR repeat.

## Display and replay checks for the focused revision (2026-12-06)

Run `python live/display_revision.py` from the repository root. Saved output:
`data/measurements/display_revision_2026-12-06.txt`. This is a reanalysis of archived runs.

- Tears/read is the sum of Tear counts in the union of one-second samples overlapping any read in a block,
  divided by its 24 reads. We use the same log window as `live/matched_eval.py`, count a shared sample once,
  and do not subtract the app-alone baseline. Table 6 reports ranges across the two blocks. Beside Toybox,
  low GPU priority increases pooled exposure from 347 to 483 samples and read-overlap tears from 2,340 to 2,809,
  despite a 13.8% decrease in the rate within those samples.
- The crop-paired placement contrast stays positive when requiring the same crops across all four settings or
  when counting prompt-boundary samples that overlap the prompt. The boundary check includes short prompts
  but can mix encoder/prefill with other work. Exact whole-prompt sample and crop counts for each cell are in
  `data/measurements/matched_stage_tears_2026-12-06.txt`.
- Display logs record clock levels, sampled frequencies, the power state (PLS) and battery temperature.
  Toybox's 22–29-minute blocks report 1,651/456 MHz, normal power state and 35–37 C battery temperature.
  Discover and the fixed-crop Toybox run report the same frequencies. Quill reader blocks report 545 MHz GPU
  and a varying sampled CPU clock, 1,382–1,920 MHz. Across these display logs the sensor field is zero.
  The scripts do not set a governor or log compositor layer types or the reader's scheduling class/cgroup.
  These samples do not establish SoC temperature or rule out thermal effects.
- For each correct PP-OCRv5 cross-check, the deciding read's input frame is identified by its VLM log record.
  Median input availability was the first replay frame (0 s); all 48 source frames arrived by 12 s, while
  26 corresponding decisions were acted on by then. Times use the replay cadence and `live_eval.act_times()`.
- The maximum kernels in the two idle encoder profiles are 72.5 and 760.2 ms. Both dispatch the untiled
  `kernel_mul_mat_f32_f32`, although `data/kprof/run_kprof.sh` enabled the tiled path in that build.
- `live/fig_matched_toy.py` plots archived per-second Stale and Tear counts for the first valid GPU-encoder
  block at each priority in the matched Toybox session, shading each logged read's request interval. The
  rendered output is `data/measurements/matched_toy_timeline_2026-12-06.pdf`.
- The same reanalysis tabulates correct decisions at 5, 10 and 20 s for OCR repeat and the cross-check with
  both OCR versions, using the loop-act timestamp. With v6 tiny, OCR repeat and the cross-check respectively
  reach 22/10 by 5 s, 35/31 by 10 s and 36/44 by 20 s.
- The Toybox app-alone diagnostics include p95 of the per-second `TW` field, 1.56–1.57 ms for the
  with-objects blocks and 1.56 ms in both no-objects blocks. These aggregates do not provide
  event-level corroboration for Tear or explain the baseline difference.
- The offline desktop/headset comparison has 871 identical parsed answers, 117 different dates, 29
  desktop-only dates and 19 headset-only dates across 1,036 held-out frames. The counts describe how
  the answers differ. The traces do not isolate the causes of the differences.

## Refresh-normalised display comparisons and Quill timing (2026-12-06)

Run `python live/refresh_cost.py`. Output: `data/measurements/refresh_cost_2026-12-06.txt`.
The analysis uses valid blocks and samples beginning three seconds after each block starts, as
in `live/matched_eval.py` and `live/compositor_split.py`. The denominator for both display
counters is the sum of the target refresh rate in the retained per-second samples. It excludes
unsampled intervals and uses no imputation. App p95 is the nearest-rank approximation used
by the previous analysis (nearest sample to the 95th percentile of the logged App values).

- The two matched blocks per setting are pooled by summing counts and refreshes. The pooled
  raw reductions from CPU placement are 83.17% and 79.01% beside Discover and 55.86% and 63.53%
  beside Toybox, at default and low priority respectively. Subtracting the pooled same-session
  app-alone rate from each placement gives excess-rate reductions of 84.56% and 80.57% beside
  Discover and 57.83% and 65.52% beside Toybox. The two apps' baselines are 0.447 and 0.808
  tears per 1,000 observed refreshes. Subtraction is descriptive and assumes an additive
  background rate for the purpose of comparison.
- Both matched Toybox GPU-default log blocks have gaps. The gap check counts missing integer
  seconds between the rounded first and last sample and tests whether they overlap a read.
  The output gives the average omitted event count that would erase the low-priority increase.
  The exposure comparison uses observed samples only.
- The Quill trade-off table uses the median loop-act time among correct answers, pooled within
  setting and session. The correct counts at 20 s and at completion show which answers contribute.
  VLM request medians are block-level medians. CPU encoder time grows between the fixed-crop
  runs and Quill, but the latter uses different crops, a different foreground workload and OCR
  on two of the four fast cores to which the server is pinned. These traces cannot isolate
  the effect of overlapping OCR.
- The fixed-crop sessions each record 10 valid blocks. The archive inventory lists all recorded
  blocks for the archived experiments. The lab notes document a separate incomplete full-loop
  Toybox attempt, stopped before the all-CPU block finished and before the mirrored half.
  It is excluded from the complete Quill comparison. Discover check runs and a fixed-crop smoke
  test also precede the reported experiments. Discover's matched run resumed over USB after
  a link drop following the reads in block 7. The scheduled endpoint is used for that block.
- The isolated stock and optimised benchmark settings do not request a clock override.
  Display scripts likewise make no performance-level requests. The foreground runtime reports
  level 2 / 456 MHz for the GPU in the Discover and Toybox sessions used here, and level 4 /
  545 MHz in Quill reader blocks. The saved VrApi records do not distinguish app requests
  from runtime policy as the source of the applied level.
- The updated `live/fig_matched_toy.py` normalises both counters per observed refresh and marks
  unsampled nominal seconds with crosses. Its PDF is
  `data/measurements/matched_toy_refresh_timeline_2026-12-06.pdf`.

## Implemented OCR-first beside Quill, same session (2026-12-09; `live/ocrfirst_session.py`, output `data/measurements/ocrfirst_session_2026-12-09.txt`)

New rules in `live/liveloop2.cpp`: `ocrfirst` (OCR repeat races the cross-check; every OCR-dated frame is read, a read
in flight when OCR answers is not cancelled) and `ocrdelay` (delayed VLM fallback: OCR repeat alone for the first 2
examined frames, then the VLM cross-checks the most recent unread OCR-dated frame, one read at a time, and the last
unread one when the frames run out). Session `data/compositor/matched_e2e_quill_of1/`: Quill Player demo scene, same 30
clips (live_plan_m30), order A O K F Y Y F K O A, VLM rules on the optimised runtime (GPU encoder, default priority),
OCR on 2 cores; all 10 blocks valid, keeper never needed. Pooled over two blocks (44 dated decisions; no false dates):

| Rule | Stale % | Tear/1k | VLM reads/clip | Correct by 10/12/20 s/end (W at end) | Strict end | Median to correct |
|---|---|---|---|---|---|---|
| App alone | 0.03 | 0.12 | - | - | - | - |
| OCR repeat | 0.43 | 0.17 | 0 | 6/7/11/13 (0) | 9/4 | 11.7 s |
| Cross-check | 15.94 | 5.32 | 0.53 | 4/6/11/17 (1) | 13/5 | 13.4 s |
| OCR-first (race) | 13.99 | 4.90 | 0.47 | 6/10/13/16 (2) | 12/6 | 11.5 s |
| Delayed fallback | 5.96 | 2.23 | 0.17 | 6/7/13/17 (0) | 13/4 | 12.7 s |

Paired by product vs OCR repeat (bootstrap over 17 products): delayed fallback +2 [-2, +7] by 20 s, +4 [0, +9] at
the end (strict also +4 [0, +9]); OCR-first +3 [0, +8] by 12 s; cross-check +4 [0, +9] at the end.

Second session `data/compositor/matched_e2e_quill_of2/` (same day, reverse order A Y F K O O K F Y A; all 10 blocks
valid). Both sessions pooled (four blocks per rule, 88 dated decisions; no false dates; output appended to
`data/measurements/ocrfirst_session_2026-12-09.txt`):

| Rule | Stale % | Tears/min | VLM reads/clip | Correct by 10/12/20 s/end (W) | Strict end C/W | Median to correct |
|---|---|---|---|---|---|---|
| App alone | 0.02 | 0.5 | - | - | - | - |
| OCR repeat | 0.68 | 0.8 | 0 | 12/16/25/29 (0) | 21/8 | 11.2 s |
| Cross-check | 15.27 | 20.3 | 0.52 | 8/13/22/33 (3) | 25/11 | 12.6 s |
| OCR-first (race) | 13.54 | 19.0 | 0.47 | 12/20/27/33 (3) | 25/11 | 11.1 s |
| Delayed fallback | 5.51 | 8.1 | 0.17 | 12/13/27/34 (0) | 26/8 | 12.9 s |

Paired by product (bootstrap over 17 products, both sessions): delayed fallback vs OCR repeat +2 [-2, +7] by 20 s,
+5 [0, +11] at the end (strict +5 [0, +11]); delayed fallback vs cross-check +5 [0, +14] by 20 s, +1 [0, +3] at the
end; OCR-first race vs OCR repeat +4 [0, +10] by 12 s, +4 [0, +9] at the end.

## Phase-resolved tears, tears per read, and the split-dispatch encoder (2026-12-10)

Correction: the 3 wrong Quill OCR-first/cross-check dates (clip p026_d, 2026-11-23 for 2026-11-29) are the package's
printed production date ("23-11-2026 R-26", frame x2/f054; p026 is in `data/real/multidate_products.txt`), read by OCR
and the VLM on one frame, not a shared misread digit.

`live/matched_phase_tears.py data/compositor/matched_disc data/compositor/matched_toy` credits every one-second VrApi
sample to the prompt phase, decode phase or idle (no read within 0.5 s) by overlap. Discover (72 Hz), tears/s:
prompt <300 tok. GD 1.50, GL 1.70, CD 0.48, CL 0.62; prompt >=300 GD 7.94, GL 5.26, CD 0.37, CL 0.40; decode 0.6-2.3
in every condition (paired GPU-CPU encoder, decode: GD-CD +0.25 [-0.28, 0.74], GL-CL -0.33 [-0.68, 0.02]; prompt
+4.25 [2.17, 6.52] and +2.98 [1.78, 4.31]); idle 0.01-0.03. Toybox (90 Hz) decode 1.8-4.4, also no placement
difference. Tears per read (credited over the read), Discover small/large: GD 4.6/98.2, GL 5.2/83.4, CD 3.4/12.2,
CL 4.4/13.6; Toybox GD 4.7/99.4, GL 5.1/120.7, CD 4.1/43.0, CL 4.8/39.1. VrApi `Preempt` per second: ~163-170
outside reads (Discover), 258 (GD) / 402 (GL) in large-crop prompt phases, 176-195 with the CPU encoder, 240-440 in
decode; Toybox ~205 idle. The counter is undocumented; it rises with GPU work and more at low priority.

Kernel profile (data/kprof, idle): the long encoder dispatches are `kernel_mul_mat_f32_f32` (attention x V; the
tiled kernel needs ne00 % 16 == 0 and 1020/3960 tokens are not) at 72 ms (1,020 tokens) / 760 ms (3,960), 57 % / 63 %
of encoder time; then the tiled QK^T (12 / 169 ms), softmax (4 / 108 ms), Q8_0 GEMMs (11 / 35 ms), F16 patch
embedding (29 / 118 ms, 2 dispatches).

Split dispatch (llama.cpp, opt-in `GGML_OPENCL_SPLIT_MS=<ms>`): `kernel_mul_mat_f32_f32`, `kernel_mul_mat_f16_f16`
and `kernel_mul_mm_f32_f32_l4_lm` are enqueued per (head, block of src1 rows) sized by a throughput estimate
(GMAC/s 11 / 30 / 70, env-overridable) so each dispatch takes ~the target; kernels unchanged, only offsets and
ne11/ne12. Built 2026-12-10 into build-android-opencl (server, mtmd-cli, test-backend-ops) and
build-android-opencl-prof; the previous binaries are kept in ~/llama.cpp/.bin_backup_20261210/. Headset session
script: `live/run_split_session.sh [verify|main|h1|all]`; `bench/matched_gpu.py` conditions S (split), M/K (CPU
encoder, -ub 128 / -ub 32). Not yet run (tunnel down).

### Split-dispatch GPU encoder beside Quill (2026-12-10, `data/compositor/matched_split_quill/`)

`live/run_split_session.sh all`, `bench/matched_gpu.py` with MATCHED_BIN=llama-server-opencl-split; order
A GD SD SD GD GD SD A; G = original GPU encoder, S = same binary with GGML_OPENCL_SPLIT_MS=2.5; 24 crops per block,
one every 25 s. All 8 blocks valid, keeper never intervened. Verification (`data/compositor/split_verify/`):
test-backend-ops MUL_MAT 1571/1575 with the split off and with it forced on every eligible op (333 split ops); the
same 4 f16 x f32 tests fail in both (kernels the split does not touch). Kernel profile beside Quill: small crop
max dispatch 57.4 -> 8.9 ms, time in dispatches > 3.5 ms 1052 -> 212 ms; large crop 597 -> 99 ms (softmax and Q8_0
GEMMs are not split), 11008 -> 2081 ms; total GPU time +1 %; same answers.

| Block | Cond | Tears/min | Stale % | Median read (s) |
|---|---|---|---|---|
| 1 | A | 0.8 | 0.03 | - |
| 2 / 5 / 6 | GD | 33.7 / 33.8 / 32.8 | 26.24 / 26.21 / 26.13 | 4.13 / 4.15 / 4.15 |
| 3 / 4 / 7 | SD | 15.6 / 17.9 / 18.1 | 28.70 / 29.08 / 28.67 | 4.15 / 4.20 / 4.15 |
| 8 | A | 0.6 | 0.02 | - |

(Block numbers from `live/matched_eval.py`; an earlier version of this table, written from a quick inline script, gave
stale 32-37 % and median reads 4.30-4.44 s and is superseded.)
Identical answers for all 24 crops in all 6 reader blocks. Tears per read (credited over the read, mean of 3 blocks),
crop-paired SD - GD, 10,000 crop resamples: small crops (<300 tok., 13) 4.1 -> 4.2, +0.1 [-0.5, 0.7];
large (11) 24.7 -> 10.1, -14.6 [-25.7, -4.0] (-59 %); all 24: 13.5 -> 6.9, -6.6 [-12.8, -1.5] (-49 %). Prompt-phase
tears/s, large crops 2.44 -> 0.85; Preempt/s unchanged (277 -> 290). Stale refreshes per read: all 24 402 -> 455,
+53 [21, 94] (+13 %), large +117 [65, 184] (+16 %), small -0.8 [-4.0, 3.0]; mean read large 12.24 -> 13.15 s, small
3.01 -> 3.01 s. So bounding the attention dispatches halves the
logged tears but makes 13 % more refreshes stale and large reads 0.9 s slower (`live/matched_paired.py`), entirely on large crops (dispatches of hundreds of ms); splitting 57 ms dispatches
of small crops changed nothing.

### Prefill batch size with the encoder on the CPU, beside Quill (H1, 2026-12-10, `data/compositor/matched_ub_quill/`)

`live/run_split_session.sh h1`: order A CD MD KD KD MD CD A; C = encoder on CPU (`--no-mmproj-offload`), default
prefill batch (-ub 512); M = -ub 128; K = -ub 32; LM on the GPU, BYPASS=0, same 24 crops. All 8 blocks valid; identical
answers for all 24 crops in all 6 reader blocks.

| Block | Cond | Tears/min | Stale % | Median read (s) |
|---|---|---|---|---|
| 1 / 8 | A | 0.6 / 0.6 | 0.03 / 0.02 | - |
| 2 / 7 | CD (-ub 512) | 12.1 / 10.2 | 12.99 / 13.04 | 6.91 / 6.92 |
| 3 / 6 | MD (-ub 128) | 9.6 / 10.8 | 14.64 / 14.63 | 7.27 / 7.26 |
| 4 / 5 | KD (-ub 32) | 5.6 / 5.7 | 25.01 / 24.96 | 9.03 / 9.04 |

Crop-paired, per read (mean of 2 blocks), 10,000 crop resamples:
- MD - CD: tears small 3.7 -> 2.5, -1.2 [-1.8, -0.6]; large 5.3 -> 5.7, +0.4 [-0.5, 1.5]; all -0.5 [-1.1, 0.2];
  stale all 180 -> 207, +26 [20, 33] (+15 %); mean read 14.95 -> 15.38 s.
- KD - CD: tears small -2.1 [-2.9, -1.2] (-57 %); large 5.3 -> 3.1, -2.2 [-2.8, -1.5] (-41 %, 11/11 lower); all
  4.4 -> 2.3, -2.1 [-2.7, -1.6] (-48 %); stale all 180 -> 399, +219 [166, 273] (+121 %); mean read 14.95 -> 18.02 s.
- Phase credit (live/matched_phase_tears.py): prompt-phase tears/s, large crops 0.20 (CD) / 0.18 (MD) / 0.08 (KD);
  Preempt/s ~290 in every cell.

Reading: shorter GPU dispatches (split encoder attention; smaller LM prefill batches) let the compositor in on time
and halve the logged tears, but the app gets fewer frames (stale up 13 % for the split, 121 % for -ub 32) and reads
slow. Bounding dispatch length moves the display cost from compositor misses to app frames rather than removing it.
Paper: new paragraph + Table 5 (tab:split) in Sec. 6, abstract, contribution 1, Sec. 7, limitations (2026-12-10).

### Per-frame compositor traces beside Quill (2026-12-10, `data/compositor/matched_trace_quill/`)

`live/run_split_session.sh trace` (TRACE_CFG=live/trace_compositor.cfg: Perfetto track_event category
xr_runtime_markers), order A GD SD SD GD A with 12 crops per block; stopped by the user during block 2, so the data
are block 1 (Quill alone, 120 s) and 7 complete GPU-encoder reads (+1 cut short) of block 2. On this user build
KGSL ftrace and android.log are not available to Perfetto; the compositor's own markers are: per half-frame
SliceGpu0/1 (GPU execution), SliceScanout0/1 (scanout window), SliceCpuStart, SliceTear. Raw traces (~320 MB) are
not in the artifact; `live/compositor_trace.py` derives `compositor_slices.csv.gz` (one row per compositor slice).

- VrApi Tear vs trace SliceTear per second (VrApi line reports the second before it is logged): 312 s, 62 vs 61,
  equal in 96.2 % of seconds, within 1 in 99.0 %, r = 0.944. All 61 SliceTear markers sit on a slice whose GPU work
  ended after its scanout began; 18 late slices carry no marker (the compositor's own test is stricter).
- Quill alone: 17,718 slices, none late; wait (GPU start - CPU start) p50 0.55, p99 0.93, max 1.15 ms; run 0.57 ms.
- GPU-encoder reads: prompt phase 15.2 late per 1k slices, wait p99 4.85 ms, max 9.40 ms; 97.8 % of late slices had a
  wait above the alone p99, 0 % a run above the alone p99. Decode phase: 0 late of 1,415, wait max 1.78 ms.
- Reading: the GPU does preempt the 72-760 ms encoder kernels for the compositor, but with up to ~9 ms latency; a
  tear is a half-frame whose compositor job waited past its slack. Figure: figures/fig_compositor_trace.py; summary
  of all fixes: figures/fig_fix_map.py. Paper: Fig. trace + Fig. fixmap, 7 pp (6 + refs) version 2026-12-10j.

## Traced repeat sessions: original vs split beside Quill, and Discover placement/priority (2026-12-11)

`live/run_split_session.sh tomorrow`: `matched_split_trace_quill` (A GD SD SD GD GD SD A) and `matched_disc2_trace`
(A GD CD GL CL CL GL CD GD A, `llama-server-opencl-prio`, as `matched_disc`), every block traced with
`live/trace_compositor.cfg`; all 18 blocks valid, answers identical to the first GD block on every crop, no
keep-front interventions. Analysis: `<OUT>/<name>_analysis.txt` (matched_eval + matched_paired + compositor_trace).

**Replication.** Discover per-block ranges (session 1 -> 2): GD stale 26.2-26.8 -> 26.2-26.3 %, tears/min 116-117 ->
114-117; CD 10.1-10.7 -> 10.2 %, 18.5-20.8 -> 18.7-21.1; GL 1.6-2.0 -> 1.6 %, 99-101 -> 102-105; CL 0.6-1.2 -> 0.5 %,
21.0 -> 24.3-25.2 (CL median read 8.4-8.6 -> 7.2-7.3 s). Quill split, large-crop tears/read paired: -14.5
[-25.5, -4.1] (session 1) and -15.7 [-27.4, -4.4] (session 2); pooled -15.1 [-26.5, -4.3]; stale/read pooled +55
[23, 95].

**VrApi crediting fixed.** A VrApi line stamped T reports (T-2, T-1] (from the trace alignment); `matched_paired.py`
credited it to (T-1, T]. Fixed (default `VRAPI_SHIFT=1`; sessions can now be pooled with comma-separated dirs).
Per-read tears change by < 0.5, stale levels by ~10 %, paired differences by < 1 %. The paper's earlier "decode logs
0.6-2.3 tears a second" came from this one-second lag (prompt tears credited to the decode that follows): the traces
show **no late compositor job during decode** in any condition beside either app (0 of 55,819).

**Traces (prompt-phase jobs; late = finished after scanout began).** Trace vs VrApi tears: Discover 5,294 vs 5,308
(r = 0.92, equal in 87 % of s), Quill 1,541 vs 1,549 (r = 0.91, 92 %).

| app | reader | late /1k | wait p99 | max | late wait median (ms) |
|---|---|---|---|---|---|
| Discover | alone | 0.4 | 1.1 | 1.8 | 1.0 |
| | GD | 59.4 | 11.0 | 12.7 | 7.6 |
| | GL | 38.8 | 10.6 | 12.8 | 8.1 |
| | CD | 3.9 | 3.5 | 10.7 | 3.7 |
| | CL | 4.7 | 3.8 | 10.5 | 4.3 |
| Quill | alone | 0.1 | 0.9 | 1.2 | 0.8 |
| | GD | 17.8 | 5.4 | 10.6 | 4.4 |
| | SD | 7.9 | 4.1 | 8.8 | 2.5 |

98 % of late prompt-phase jobs waited longer than 99 % of alone jobs (both apps); 11 % (Discover) / 2 % (Quill) ran
longer. Low priority: a third fewer late jobs per prompt second, but a longer prompt phase (tears barely fall).
Discover vs Quill (98 vs 25 tears per large read): longer waits beside Discover (p99 11.0 vs 5.4 ms); cause unknown
(GPU 456 vs 545 MHz). Clocks: GPU 456 MHz (Discover) / 545 MHz (Quill) in every reader block (11 s at 492 MHz at the
start of Quill's first alone block), PLS=0 throughout, battery 30-39 C.
Paper: `main_v2026-12-11b_replication.tex` (Table 3 = split, pooled; Table 4 = traces, replacing the VrApi
prompt-second table; Figure 2(b) = alone / original / split; fix map pools both sessions).
- 2026-12-11: same one-second lag fixed in `live/compositor_split.py` (default `VRAPI_SHIFT=1`). Live-loop Discover
  cross-check: 73.7-79.0 % of refreshes stale while a read is in flight (was 73.2-78.1 %), in flight 116-141 s per
  10-min block; the paper's "a fifth of the time ... three quarters stale" stands.
- 2026-12-11 (R35 Codex check): tear-marker matching in `live/compositor_trace.py` fixed. A SliceTear ends when the
  late slice's GPU job ends (median 0 ms, same screen slice >99 %), starting 0-4 ms after scanout; the old rule
  (marker at scanout start, +-0.2 ms) matched only ~1/3. With the fix: Discover 5,160 of 5,856 late jobs carry a
  marker (3 markers on on-time jobs), Quill 1,548 of 1,620. Unmarked late jobs (12 % / 4 %) are all the latest ones:
  overrun >= ~4.5 ms (p10 4.5-4.7, median 5.8-6.0 ms), while every marked job overran by at most 4.3 ms (half-frame
  scanout ~6.9 ms). So VrApi tears = late jobs that finish within ~4.4 ms of their scanout start; later ones are not
  logged as tears (they probably miss the half-frame entirely). Prompt-phase late (marked): Discover GD 2,683 (2,195),
  GL 2,179 (2,013), CD 389 (368), CL 491 (470); Quill GD 1,069 (1,007), SD 512 (502). Table 4 rates unchanged.
- 2026-12-11 (paper fill, from existing data): split dispatch durations (`data/compositor/split_verify/*_quill.csv.gz`,
  OpenCL events beside Quill, small p014 and large p034 crop): split attention dispatches median 1.2-1.7 ms, max
  2.9 ms; share of encoder GPU time in dispatches > 3.5 ms 87-97 % -> 17-18 %; longest remaining = softmax (98.6 ms),
  quantised products up to 26 ms. Tear bursts (VrApi, per second, reader blocks): Discover repeat GD 81 % of tears in
  seconds with >= 8 (max 38/s), GL 72 %, CD 11 %; Quill trace session GD 32 % (max 14/s), SD 0 % (max 6/s).
- 2026-12-12 (R38, from existing traces; `live/compositor_wait_split.py <raw pftrace dir> <data dir>` ...,
  output `data/compositor/*/compositor_wait_split.csv.gz`): the compositor's wait (CpuStart -> GPU job start) split
  at the end of its `Flush` slice on the `OVR::TimeWarp` thread. CPU part (CpuStart -> Flush end) p99 in the prompt
  phase: Quill 0.81 (GD), 0.79 (SD) vs 0.65 ms alone; Discover 1.14-1.50 vs 0.99 ms alone. Queue part (Flush end ->
  GPU start) p99: Quill 0.33 alone -> 5.23 GD, 3.78 SD; Discover 0.23 alone -> 10.68 GD, 10.18 GL, 2.97 CD, 3.27 CL.
  Late jobs: queue part a median 95 % of the wait (GPU encoder, both apps), 90 % (split), 88-90 % (CPU encoder);
  no late job while decoding. Marker reconciliation (`compositor_slices.csv.gz`): Discover 5,160 late & marked,
  3 on-time & marked, 696 late & unmarked; Quill 1,548 late & marked, 72 late & unmarked.
- 2026-12-14 split at low priority beside Quill (`run_split_session.sh t1low`, session matched_split_trace_low_quill,
  A GL SL SL GL GL SL A, every block traced; all 8 blocks valid, answers identical on all 24 crops in every block):
  GL tears 46.5-48.3/min, stale 0.08-0.10 %, read median 18.3-19.4 s; SL 21.8-23.2/min, 0.03 %, 18.6-19.5 s
  (app alone 0.2/min, 0.02 %). Reads outlast their 25 s slot (median queue 87-97 s). Paired SL-GL: tears/read large
  62.2 -> 28.6 (-33.7 [-51.7, -15.8]), all -15.5 [-27.1, -5.7]; stale/read -1.7 [-3.1, -0.5]; mean read +5 %.
  Traces, prompt phase: late/1k GL 7.29, SL 2.97; wait p99 5.12 / 2.89 ms, max 10.46 / 8.77; late median 5.41 / 3.25 ms;
  0 late while decoding. VrApi vs trace tears 2,366 vs 2,356 (80 % of seconds equal). Wait split: CPU p99 <= 0.72 ms;
  queue share of a late job's wait 95 % (GL), 86 % (SL). In paper Table 3 (middle block) and Table 4 (Quill low rows).
- 2026-12-14 mislabelled no-date side p020_c (prints the product's date): `RELABEL_P020C=1 python policies/replay_time.py`
  scores it as dated. Headset-read rules of Table 6: no correct / wrong / false count changes (cross-check, OCR repeat,
  gated VLM repeat abstain; single VLM read answers "no date"); only "VLM first date" (not in the paper) turns one
  false date into a wrong one. Real time: every rule abstains on p020_c.
- 2026-12-14 split-target sweep beside Quill, default priority (`run_split_session.sh sweep`, untraced, session
  matched_splitsweep_quill, A GD FD SD WD WD SD FD GD A; F/S/W = 1/2.5/5 ms; all 10 blocks valid, answers identical):
  tears/min GD 34.5-35.3, F 17.3-19.3, S 17.0-17.9, W 17.4-18.1; stale % 26.0-26.3, 32.7-33.0, 28.7-28.9, 27.8-27.9.
  Paired vs GD (24 crops): tears/read -6.6 [-12.9,-1.3] (1 ms), -6.9 [-13.0,-1.8] (2.5), -6.9 [-12.7,-2.1] (5);
  stale/read +29 % [+66,+192 abs], +13 %, +8 % [+7.5,+75 abs]; mean read +19 %, +6 %, +2 %. F vs S/W tears/read
  -0.3 [-1.1,+0.5]: no gain below 5 ms. Kernel profiles (split_verify/*split{1.0,5.0}*): dispatches small/large crop
  1 ms 1,505/17,061 (GPU total +2.5/+3.8 %), 5 ms 751/3,509; time in dispatches > 3.5 ms 16-18 % (1 ms), 33-46 % (5 ms).
