# meta_opt

Code and data for "What an On-Device Vision-Language Model Costs an XR Headset's Display" (NOSSDAV 2027 submission).

A fine-tuned 0.8B vision-language model (Qwen3.5-0.8B) reads expiration dates on a Meta Quest 3S with
llama.cpp (OpenCL backend), next to an OCR pipeline (PP-OCRv5 mobile, ONNX Runtime) on the CPU. This repository
holds the runtime changes (including the split-dispatch GPU encoder), the benchmark, matched-work and replay
harnesses, the per-second VrApi logs and per-frame compositor data of every display session, and the scripts behind
every table and figure. Numbers the paper gives in a sentence are in [RESULTS.md](RESULTS.md) (its first lines map
the current paper; older section and table numbers there are historical).

## Quick start: reproduce the tables and figures

Python 3.10+ with `numpy` (and `matplotlib` for the figures). Every command below runs from the repository root
and reads only files in `data/`; none needs the headset, the model weights or the video.

```
pip install numpy matplotlib

# Table 1 (three runtime changes: latency and energy; 3 rounds x 40 crops) - the note's "without the 6 whole
# frames" figures drop the six crops read whole (the longest stock reads, ~33 s)
python bench/table1.py
python bench/table1_energy.py

# Table 2 (matched work, same 24 crops every 25 s: encoder GPU/CPU x default/low GPU priority; Discover two sessions,
# Toybox one); per block and per condition, then crop-paired contrasts
python live/matched_eval.py data/compositor/matched_disc
python live/matched_eval.py data/compositor/matched_disc2_trace
python live/matched_eval.py data/compositor/matched_toy
python live/matched_paired.py data/compositor/matched_disc2_trace GD CD GL CL

# Table 3 (beside Quill: original vs split GPU encoder at default priority, two sessions; the same at low priority;
# prefill batch with the encoder on the CPU)
python live/matched_eval.py data/compositor/matched_split_quill
python live/matched_eval.py data/compositor/matched_split_trace_quill
python live/matched_eval.py data/compositor/matched_split_trace_low_quill
python live/matched_eval.py data/compositor/matched_ub_quill
python live/matched_paired.py data/compositor/matched_split_trace_quill GD SD
python live/matched_paired.py data/compositor/matched_split_trace_low_quill GL SL
# Sec. 5 split-target sweep (F/S/W = 1/2.5/5 ms dispatches, default priority)
python live/matched_eval.py data/compositor/matched_splitsweep_quill
python live/matched_paired.py data/compositor/matched_splitsweep_quill GD FD   # likewise GD SD, GD WD, FD WD

# Table 4 and Figure 2 (per-frame compositor traces), from the per-slice CSVs
python live/trace_table.py
python figures/fig_compositor_trace.py
# compositor wait split into CPU part and GPU-queue part (Sec. 5 text): needs the raw traces (see "Not included")
#   python live/compositor_wait_split.py <raw trace dir> data/compositor/<session>

# Table 5 (full reader beside Quill: encoder GPU/CPU x priority + whole VLM on the CPU)
python live/compositor_split.py data/compositor/matched_e2e_quill
#   dates by deadline per condition: concatenate each condition's blocks and run policies/live_eval.py (RESULTS.md)

# Table 6, offline columns: section "decisions from headset reads" of replay_time.py (the section above it uses
# desktop reads and gives 53 / 63 instead of 54 / 62)
cd policies && python replay_time.py && python real_eval.py && cd ..
# Table 6, real-time columns, and Figure 3 (148 clips replayed on the headset)
L=data/real/live2
python policies/live_eval.py $L/live2_gated_opt.tsv $L/live2_ocronly.tsv:ocr2 $L/live2_xcheck_opt.tsv
python policies/live_eval.py $L/live2_v6t_ocronly.tsv:ocr2 $L/live2_v6t_xcheck.tsv
python policies/live_deadline.py $L/live2_ocronly.tsv:ocr2 $L/live2_xcheck_opt.tsv:xcheck
python figures/fig_deadline.py

# OCR-first rules (Sec. 6): data/compositor/matched_e2e_quill_of1, _of2 (RESULTS.md, 2026-12-09)

# Figure 4 (cost of each fix, means over the blocks of Tables 2 and 3)
python figures/fig_fix_map.py
```

Figures are written to `figures/` (`fig_deadline.py`: `deadline3.pdf` in the repository root). Figure 1 is a diagram.

### Which script and data behind each result

| Paper | Script | Data |
|---|---|---|
| Table 1 | `bench/table1.py`, `bench/table1_energy.py` | `data/measurements/latency_r{1,2,3}.jsonl`, `energy_battery.jsonl` |
| Table 2 | `live/matched_eval.py`, `live/matched_paired.py` (driver: `bench/matched_gpu.py`, `live/run_split_session.sh`) | `data/compositor/matched_{disc,disc2_trace,toy}/` (blocks, per-read times and answers, VrApi log) |
| Table 3 | as Table 2 | `data/compositor/matched_{split_quill,split_trace_quill,split_trace_low_quill,ub_quill,splitsweep_quill}/` |
| Table 4, Figure 2 | `live/trace_table.py`, `figures/fig_compositor_trace.py` (CSVs written by `live/compositor_trace.py` from the traces) | `data/compositor/{matched_disc2_trace,matched_split_trace_quill,matched_split_trace_low_quill}/compositor_slices.csv.gz`, `compositor_wait_split.csv.gz` |
| Table 5 | `live/compositor_split.py`, `policies/live_eval.py` (session: `live/run_matched_live.sh`) | `data/compositor/matched_e2e_quill/` |
| Table 6, Figure 3 | `policies/replay_time.py`, `policies/real_eval.py`, `policies/live_eval.py`, `policies/live_deadline.py`, `figures/fig_deadline.py` | `data/real/clips/`, `data/real/truth.json`, `data/measurements/replay_*.tsv`, `data/real/live2/live2_*.tsv` |
| Figure 4 | `figures/fig_fix_map.py` | as Tables 2 and 3 |
| Split encoder | `patches/opencl-split-dispatch.patch` (`GGML_OPENCL_SPLIT_MS=2.5`); kernel timings `data/kprof/`, `data/compositor/split_verify/` | |

## Layout

| Folder | Contents |
|---|---|
| `patches/` | `llama.cpp-8f9ae20-all-changes.patch`: every runtime change used in the paper against llama.cpp commit `8f9ae20` (applies with `git apply`). The same changes split by topic: `llama.cpp-8f9ae20.patch` (task-vocabulary output head, server prefix-cache fix, vision-encoder changes), `opencl-split-dispatch.patch` (split-dispatch encoder, opt-in via `GGML_OPENCL_SPLIT_MS`) and `opencl-gpu-priority.patch` (GPU context priority via `cl_qcom_priority_hint`, `GGML_OPENCL_CONTEXT_PRIORITY=low`). The tiled F32 kernel is re-enabled at run time with `GGML_OPENCL_A7X_F32_LM_BYPASS=0`. |
| `model/` | `add_task_vocab.py`: builds the 285-token task-vocabulary head into the GGUF model. |
| `bench/` | On-headset latency, energy and accuracy harnesses (`e2e_bench.py`, `energy_bench.py`, `server_bench.py`), the VLM replay (`replay_vlm.py`), Table 1 (`table1.py`), the prompt and the 40-crop latency sample. |
| `ocr/` | On-headset localisation timing: `ocrreplay.cpp` (ONNX Runtime, PP-OCRv5 mobile detector + latin recogniser), the line boxes it replays, the PP-OCRv6 variants (`dump_lines_v6.py`, `run_replay_loc_v6.sh`). |
| `live/` | The live loop that runs on the headset (`liveloop2.cpp`, `onloc.hpp`: localisation and the rules in C++), the session scripts (`run_live2*.sh`, `run_compositor.sh`, `watch_fg.sh`) and the compositor analysis. |
| `capture/` | The passthrough-camera capture app (`MainActivity.java`, manifest) and the recording script. |
| `policies/` | Localisation of real clips, VLM reads, the stopping rules (`reading_policy.py`, fixed before the held-out products were evaluated), offline evaluation and timing, live-run evaluation. |
| `simulation/` | Simulated headset frames, OCR-only baseline, voting policies (paper Sec. 6.1, "In simulation"). |
| `figures/` | Figures 2-4 and the shared plot style (`style.py`; Linux Biolinum if TinyTeX is installed, else the default font). |
| `data/measurements/` | Raw headset measurements: latency (3 rounds), energy on battery, deployed accuracy on 544 crops, the task-head identity check (`taskhead_identity/`: full vs restricted head, identical raw output on all 545 photos), VLM replay reads, localisation timings (PP-OCRv5 and v6), the frame list, and saved outputs of the evaluation scripts. |
| `data/real/` | Ground truth for the 40 recorded products (`truth.json`, dates as printed, day first); per clip the localisation output (`meta.json`) and the VLM reads at the 1024- and 384-token caps (`clips/`, `clips_ppocrv6/`); live runs (`live2/`). |
| `data/compositor/` | Reading-beside-rendering sessions: `blocks.tsv` (block order, start/end on the headset clock), the reader's output per block, and the per-second VrApi compositor log (`vrapi.log.gz`). |

## Running on the headset

The capture, benchmark and live scripts drive a Quest 3S over adb and need the model files
(`qwen35_groupA_a3_Q4_0[_tv].gguf`, vision encoder), the patched `llama-server` built for Android/OpenCL, the
ONNX models and the recorded clips; these are distributed separately. Large inputs are looked up under
`$META_OPT_WORK` (default: your home directory) with the original layout, e.g. `$META_OPT_WORK/qwen/quest_sim/` for
crops and `$META_OPT_WORK/Dataset/` for the test photos. Set `SERIAL=<headset ip>:5555` for the session scripts.

## Not included

- The raw Perfetto traces of the traced sessions (about 0.5 GB per block, 26 blocks); the per-slice CSVs derived
  from them are included.

- The 160 passthrough clips (about 10 GB of frames) and the model weights are distributed separately.
- The test-set photos used for the simulated frames.

## Measurement notes

- Latency is the server's own prompt + decode time, excluding the adb transport.
- Localisation timing runs the detector on the full 1728x1728 frame and the recogniser on that frame's line
  crops, batched by 6; JPEG decoding is reported separately and not counted.
- Energy integrates a 100 ms battery current/voltage trace over each read, on battery, with the display on.
- Compositor counters (VrApi, once per second): Stale = display refreshes that reuse the app's previous frame;
  Tear = refreshes where the compositor itself misses its deadline; App GPU = the app's GPU time per frame.
