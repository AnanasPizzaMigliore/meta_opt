# meta_opt

Code and data for "Reading the Fine Print on a Standalone XR Headset: Latency, Reliability, and Sharing the GPU".

A fine-tuned 0.8B vision-language model (Qwen3.5-0.8B) reads expiration dates on a Meta Quest 3S with
llama.cpp (OpenCL backend), next to an OCR pipeline (PP-OCRv5 mobile, ONNX Runtime) on the CPU. This repository
holds the runtime changes, the benchmark and replay harnesses, the stopping rules, and the per-frame data behind
every table and figure. Results that the paper gives in a sentence are in [RESULTS.md](RESULTS.md).

## Quick start: reproduce the tables and figures

Python 3.10+ with `numpy` (and `matplotlib` for the figures). Every command below runs from the repository root
and reads only files in `data/`; none needs the headset, the model weights or the video.

```
pip install numpy matplotlib

# Table 1 (latency and energy of the three changes; 3 rounds x 40 crops)
python bench/table1.py
python bench/table1_energy.py      # energy column

# Table 2 (real video, offline, PP-OCRv5): all rows except "Tuned OCR only", from the section "decisions from
# headset reads" (the paper's Table 2; the section above it uses desktop reads, given in the table note), incl.
# strict scoring, the Time column and the cross-check timed with and without skipping frames without an OCR date.
# Paired cross-check vs OCR repeat with headset reads: python -c "import replay_time as r; r.paired('hvlm')"
# Clips the two rules disagree on (Sec. 6.1, "The VLM confirms what OCR sees once"): see RESULTS.md
cd policies && python replay_time.py && cd ..
# Table 2, "Tuned OCR only" (k=3 frames at confidence >= 0.80, chosen on simulated photos)
cd policies && python ocr_conf_eval.py && cd ..
# per-rule outcomes with bootstrap CIs, posture breakdown
cd policies && python real_eval.py && cd ..

# Table 3 (each OCR model with its own crops, VLM reads and dates)
cd policies && python eval_ppocrv6.py tiny small medium && cd ..
# Sec. 6.2: timed estimate, OCR repeat vs cross-check by deadline with PP-OCRv5 and PP-OCRv6 tiny
cd policies && python timed_ocr_model.py && cd ..

# Table 4 (real-time replay on the headset, 148 clips); RULE after ':' selects one rule of an OCR-only file
L=data/real/live2
python policies/live_eval.py $L/live2_gated_opt.tsv $L/live2_ocronly.tsv:ocr2 $L/live2_ocronly.tsv:conf3_80 \
    $L/live2_xcheck_opt.tsv $L/live2_xcheck_stock.tsv $L/live2_xcheck_opt_discover.tsv
# Table 4, "With PP-OCRv6 tiny" rows, and the Sec. 6.2 deadline comparison with PP-OCRv6 tiny
python policies/live_eval.py $L/live2_v6t_ocronly.tsv:ocr2 $L/live2_v6t_xcheck.tsv
python policies/live_deadline.py $L/live2_v6t_ocronly.tsv:ocr2 $L/live2_v6t_xcheck.tsv:xcheck
# Figure 3 and the Sec. 6.2 deadline comparison (paired by clip, 95% product bootstrap)
python figures/fig_deadline.py
python policies/live_deadline.py $L/live2_ocronly.tsv:ocr2 $L/live2_xcheck_opt.tsv:xcheck

# Table 5 (reading beside a rendering XR app; one session folder per run, blocks in the order run)
#   Discover: comp_full1, comp_full1b (app alone, stock, optimised), comp_prio1 (D/L = default/low GPU priority)
#   Toybox:   comp_toybox1 (A C D L L D C A), comp_toybox_cpu (L, N = OCR at nice 19, T = OCR on two cores)
#   Toybox, all 148 clips: data/real/live2/toy_ocr_vs_vlm (O = OCR only, D, L; every block OCR on two cores)
python live/compositor_eval.py data/compositor/comp_prio1     # stale %, longest dip, app GPU p95 per block
python live/compositor_split.py data/compositor/comp_prio1    # stale and tears in seconds with / without a VLM read
python live/compositor_split.py data/real/live2/toy_ocr_vs_vlm
# Toybox, 148 clips: decisions per condition (each block is one half of the clips)
T=data/real/live2/toy_ocr_vs_vlm/live2_toy_ocr_vs_vlm
cat ${T}_b1_O.tsv ${T}_b6_O.tsv > /tmp/toy_O.tsv; cat ${T}_b2_D.tsv ${T}_b5_D.tsv > /tmp/toy_D.tsv
cat ${T}_b3_L.tsv ${T}_b4_L.tsv > /tmp/toy_L.tsv
python policies/live_eval.py /tmp/toy_O.tsv:ocr2 /tmp/toy_D.tsv /tmp/toy_L.tsv
python policies/live_deadline.py /tmp/toy_O.tsv:ocr2 /tmp/toy_L.tsv:xcheck

# Table 6 (matched work: same 24 crops, one every 25 s; encoder on GPU/CPU x default/low GPU priority)
python live/matched_eval.py data/compositor/matched_disc
python live/matched_eval.py data/compositor/matched_toy

# Table 7 (end to end beside a heavy app: full live loop, same 30 clips per block, encoder GPU/CPU x priority + whole VLM on CPU)
python live/compositor_split.py data/compositor/matched_e2e_quill   # stale, tears, read median per block
#   correct by deadline per condition: concatenate each condition's blocks and run policies/live_eval.py (see RESULTS.md)

# Sec. 7 kernel timing (per-kernel GPU durations, idle headset; ubatch 128/64): data/kprof/, python data/kprof/kan.py <csv>
# Table 7, "OCR repeat only" row and "Second session" panel: data/compositor/matched_e2e_quill/{ocr_only,ubatch128}/
# Figure 2 (where a read's time goes); fig_render.py draws the frame-rate trace (Discover, both priorities) no longer in the paper
python figures/fig_breakdown.py
python figures/fig_render.py
```

Figures are written to the repository root (`breakdown.pdf`, `deadline.pdf`, `render.pdf`). Figure 1 is a diagram.

### Which script and data behind each result

| Paper | Script | Data |
|---|---|---|
| Table 1, Figure 2 | `bench/table1.py`, `bench/table1_energy.py`, `figures/fig_breakdown.py` | `data/measurements/latency_r{1,2,3}.jsonl`, `energy_battery.jsonl` |
| Table 2 | `policies/replay_time.py`, `policies/ocr_conf_eval.py`, `policies/real_eval.py` | `data/real/clips/` (per-clip OCR and VLM reads), `data/real/truth.json`, `data/measurements/replay_loc.tsv` (localisation per frame on the headset), `replay_vlm.jsonl` (headset reads) |
| Table 3 | `policies/eval_ppocrv6.py` | `data/real/clips_ppocrv6/{tiny,small,medium}/`, `data/measurements/replay_loc_{v5sub,v6tiny,v6small}.tsv` |
| Sec. 6.2 timed estimate | `policies/timed_ocr_model.py` | as Table 2 and 3 |
| Table 4, Figure 3 | `policies/live_eval.py`, `policies/live_deadline.py`, `figures/fig_deadline.py` | `data/real/live2/live2_*.tsv` |
| Table 6 | `live/matched_eval.py` (driver: `bench/matched_gpu.py`) | `data/compositor/matched_{disc,toy}/` (blocks, per-read times and answers, VrApi log) |
| Table 7 | `live/compositor_split.py`, `policies/live_eval.py` (session: `live/run_matched_live.sh`, `live/keep_front.sh`) | `data/compositor/matched_e2e_quill/` |
| Table 5 | `live/compositor_eval.py`, `live/compositor_split.py`, `figures/fig_render.py` | `data/compositor/*/`, `data/real/live2/{toy_ocr_vs_vlm,disc_prio148}/` (VrApi log + reader output per block) |

Notes on timing. Table 2's times are serial: per-frame costs measured on the headset, summed along each rule's
stopping path. Its cross-check row reads only frames on which OCR parsed a date (same decisions; the footnote gives
the time when every frame is read, row "OCR cross-check, every frame"). Table 4 and the Toybox runs are wall-clock
times of the live loop on the headset. The Sec. 6.2 estimate pipelines the per-frame costs (see the script's
docstring for its assumptions).

## Layout

| Folder | Contents |
|---|---|
| `patches/` | Patch against llama.cpp commit `8f9ae20` (task-vocabulary output head, server prefix-cache fix, vision-encoder changes) and `opencl-gpu-priority.patch` (GPU context priority via `cl_qcom_priority_hint`, `GGML_OPENCL_CONTEXT_PRIORITY=low`). The tiled F32 kernel is re-enabled at run time with `GGML_OPENCL_A7X_F32_LM_BYPASS=0`. |
| `model/` | `add_task_vocab.py`: builds the 285-token task-vocabulary head into the GGUF model. |
| `bench/` | On-headset latency, energy and accuracy harnesses (`e2e_bench.py`, `energy_bench.py`, `server_bench.py`), the VLM replay (`replay_vlm.py`), Table 1 (`table1.py`), the prompt and the 40-crop latency sample. |
| `ocr/` | On-headset localisation timing: `ocrreplay.cpp` (ONNX Runtime, PP-OCRv5 mobile detector + latin recogniser), the line boxes it replays, the PP-OCRv6 variants (`dump_lines_v6.py`, `run_replay_loc_v6.sh`). |
| `live/` | The live loop that runs on the headset (`liveloop2.cpp`, `onloc.hpp`: localisation and the rules in C++), the session scripts (`run_live2*.sh`, `run_compositor.sh`, `watch_fg.sh`) and the compositor analysis. |
| `capture/` | The passthrough-camera capture app (`MainActivity.java`, manifest) and the recording script. |
| `policies/` | Localisation of real clips, VLM reads, the stopping rules (`reading_policy.py`, fixed before the held-out products were evaluated), offline evaluation and timing, live-run evaluation. |
| `simulation/` | Simulated headset frames, OCR-only baseline, voting policies (paper Sec. 6.1, "In simulation"). |
| `figures/` | Figures 2-4 and the shared plot style (`style.py`; Linux Biolinum if TinyTeX is installed, else the default font). |
| `data/measurements/` | Raw headset measurements: latency (3 rounds), energy on battery, deployed accuracy on 544 crops, VLM replay reads, localisation timings (PP-OCRv5 and v6), the frame list, and saved outputs of the evaluation scripts. |
| `data/real/` | Ground truth for the 40 recorded products (`truth.json`, dates as printed, day first); per clip the localisation output (`meta.json`) and the VLM reads at the 1024- and 384-token caps (`clips/`, `clips_ppocrv6/`); live runs (`live2/`). |
| `data/compositor/` | Reading-beside-rendering sessions: `blocks.tsv` (block order, start/end on the headset clock), the reader's output per block, and the per-second VrApi compositor log (`vrapi.log.gz`). |

## Running on the headset

The capture, benchmark and live scripts drive a Quest 3S over adb and need the model files
(`qwen35_groupA_a3_Q4_0[_tv].gguf`, vision encoder), the patched `llama-server` built for Android/OpenCL, the
ONNX models and the recorded clips; these are distributed separately. Large inputs are looked up under
`$META_OPT_WORK` (default: your home directory) with the original layout, e.g. `$META_OPT_WORK/qwen/quest_sim/` for
crops and `$META_OPT_WORK/Dataset/` for the test photos. Set `SERIAL=<headset ip>:5555` for the session scripts.

## Not included

- The 160 passthrough clips (about 10 GB of frames) and the model weights are distributed separately.
- The test-set photos used for the simulated frames.

## Measurement notes

- Latency is the server's own prompt + decode time, excluding the adb transport.
- Localisation timing runs the detector on the full 1728x1728 frame and the recogniser on that frame's line
  crops, batched by 6; JPEG decoding is reported separately and not counted.
- Energy integrates a 100 ms battery current/voltage trace over each read, on battery, with the display on.
- Compositor counters (VrApi, once per second): Stale = display refreshes that reuse the app's previous frame;
  Tear = refreshes where the compositor itself misses its deadline; App GPU = the app's GPU time per frame.
