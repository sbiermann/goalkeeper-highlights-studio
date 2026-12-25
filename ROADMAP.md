Current development release: 0.16.27 (V16.0.27). Tracking callback mutation removed, persistent warmup restored, conservative apparel continuity/reference bank and detection health added. Next: validate the 300-frame A/B and a fresh full match on Windows/CUDA; inspect post-tracker person and ball coverage and keeper identity health before resuming event/clip quality tuning.


# Roadmap

## Current focus: Action Merging and False Positive Reduction (v0.13.10)
- Automatic merging of related events within 2.5s or via possession flow.
- Improved interaction validation to reduce non-action clips.
- Dynamic clip ends triggered by detected restarts (kick/throw).

## 0.13.x
- Version 0.13.33 is completed as a follow-up stabilization pass based on root patches `v13.1` to `v13.7.3`, focused on scene-boundary quality and false-positive reduction without changing event/recovery/threshold fundamentals.
- 0.13.33 introduces a configurable internal phase split for clear catch/control -> later distribution sequences (`internal_phase_gap_split`), including dedicated split pre/post windows and phase-merge guards.
- 0.13.33 keeps forward-leading distribution context attached to stronger immediate follow-up keeper actions and avoids accidental split regressions in that path.
- 0.13.33 adds stricter interaction-validation false-positive guards (weak distribution without release, weak merged control without release, implausible long static merged control).
- 0.13.33 adds contextual rescue markers so weak transitions embedded in coherent same-keeper catch phases are not wrongly rejected by the new guards.
- 0.13.33 refines boundary behavior for restart/recovery-inflated merged distributions (compact restart-recovery core) and preserves a short extra tail for strong controlled releases.
- 0.13.33 keeps backward-compatible behavior when split settings are absent (opt-in guard) and synchronizes new split defaults across `config/default.yaml` and `src/goalkeeper_highlights/default.yaml`.
- 0.13.33 validation scope includes added/updated regression tests for split/guard/boundary paths plus fixture-only correction patches for deterministic assertions.
- Version 0.13.32 is completed as the verified quality/boundary baseline for the first 20 chronological clips/candidates of the reference material; full regression suite: **209 passed, 0 failed**.
- 0.13.32 outcome: compact distribution/clearance cores preserve a small preparation pre-roll after final core trimming; the verified cases 8/10 retain about 2 seconds of useful preparation context.
- 0.13.32 recovery outcome: conservative neighbor-context evidence rescues the verified uncovered-activity case while `diagnostic-recovery-0004` and `diagnostic-recovery-0005` remain rejected; the accepted recovery clip uses a compact 11-second window.
- 0.13.32 long-phase outcome: the verified long `catch_or_control` final-overlap case is limited to a 24-second relevant core.
- 0.13.32 keeps PyTorch FP32 + OpenCV prefetch + packed conversion as the production basis; no new performance default is introduced.
- No candidate-id, clip-number, filename or timestamp hardcodings. Future quality preferences should increasingly be expressed through configurable policy/boundary rules rather than one-off code branches.
- Next validation milestone: review clips 21+ on the current reference match, then run the same acceptance/boundary review on additional independent videos before further tuning or micro-performance work.
- Version 0.13.31 is completed as a credit-efficient logic/boundary release for clip classes 12/15/17/20 with strict regression protection for already approved clips.
- 0.13.31 outcome: strong merged distribution phases can survive outside-box restart rejection when multi-signal release evidence is present; weak isolated restart situations remain rejected.
- 0.13.31 adds conservative contextual recovery rescue for compact uncovered-activity windows while preserving rejection of unsupported recovery windows.
- 0.13.31 boundary outcome: rescued distribution/recovery clips use compact core-focused windows and long multi-catch final-overlap phases are trimmed by relevance instead of pure max-duration clamping.
- 0.13.31 validation scope for this implementation: targeted unit/regression tests plus one full pytest suite run; no real-video runs performed by Junie (`MAX_REAL_VIDEO_RUNS=0`).
- Version 0.13.30 is completed as a credit-efficient boundary-fix release for the first block (clips 1–7) with unchanged event/candidate/recovery threshold semantics.
- 0.13.30 outcome: clip 3 (`raw-0005`) is shifted to later start and longer post-context; clip 7 (`raw-0020`) is shortened to a conservative isolated safety tail; clip 2 remains rejected; clips 1/4/5/6 remain unchanged.
- 0.13.30 validation was executed on the bounded real run window (`--duration 625`) and confirmed stable candidate mapping/invariants for clips 1–7.
- Decision for 0.13.30: no performance optimization work; PyTorch FP32 + prefetch + packed + current track path remain unchanged.
- Recommendation for 0.13.31: only continue with broader quality validation after locking this 0.13.30 baseline.
- Version 0.13.29 is completed as a credit-efficient boundary-fix release for clips 1–7 with a short real-run validation window (`--duration 625`).
- 0.13.29 outcome: clip boundaries for the first block were corrected via generalizable core-selection rules; clip 2 remains rejected; clips 6/7 remain regression-stable.
- `analyze` now accepts optional `--duration` for bounded real validations; default full-length analysis remains unchanged.
- Decision for 0.13.29: no performance optimization work; PyTorch FP32 + prefetch + packed + current track path remain unchanged.
- Recommendation for 0.13.30: continue quality-focused boundary validation on broader real samples only after locking the new 0.13.29 baseline.
- Version 0.13.28 is completed as a credit-efficient reproducibility and hotspot-screening release.
- Benchmark runs now force non-interactive keeper selection to avoid user-click waiting-time skew; keeper selection metadata is exposed via `keeper_selection_mode` and `keeper_selection_timed`.
- Analysis timing now excludes interactive keeper waiting-time via `interactive_wait_seconds`, so `analysis_seconds`/`realtime_factor` remain benchmark-clean.
- 60s production-path screening (`start=0`, `duration=60`, `frame_stride=2`, OpenCV+Prefetch, FP32, packed, baseline `image_size`) measured `analysis_seconds=43.879`, `processed_fps=17.115`.
- Decision for 0.13.28: no new optimization default. Remaining dominant hotspot is still inside `model.track` framework cost; input-handling-related blocks did not show a simple local >=5% low-hanging-fruit path under current constraints.
- Recommendation for 0.13.29: isolate and measure safe reductions around Ultralytics callback/predictor-pre overhead with strict functional equivalence guards.

## 0.14.0 completed

- Separator/title cards are implemented between highlights in `goalkeeper_highlights.mp4`.
- Official default separator duration is `highlights_complete.separator.duration_seconds: 1.0`.
- Internal event categories are rendered as human-readable separator titles.
- Windows font resolution for FFmpeg `drawtext` is stabilized via explicit font-file resolution.
- Complete-video generation is timestamp-normalized for robust A/V sync when separators are present.
- `analyze --rebuild-highlights-only` rebuilds only the final combined highlight video from existing clips without rerunning analysis/detection/classification/extraction.
- Detection/event/recovery/threshold behavior remains the validated 0.13 baseline.
- Version 0.13.27 is completed as a constrained low-effort sweep on the established FP32/Packed/Prefetch path.
- Screening/confirmation outcome: `tf32` gave a small speedup but remained below the 5% default threshold on 120s; `cudnn_benchmark` was slower; `imgsz=576` and `imgsz=512` were faster but not functionally equivalent (candidate-count deltas).
- Event-rich Teil22 validation (`start=540`, `duration=220`) confirms functional equivalence for `tf32` (`4/3/1` vs `4/3/1`, keeper unchanged), but default criteria were still not met.
- Decision for 0.13.27: keep current production defaults unchanged (PyTorch FP32, existing baseline `image_size`, packed conversion, OpenCV prefetch, optimized track path).
- Recommendation for 0.13.28: target detection-quality-preserving acceleration around model input handling with stricter ball-sensitivity guards before considering any imgsz default change.
- Version 0.13.26 is completed as an isolated backend research release: `yolo.backend` (`pytorch|tensorrt|onnx`) was added with explicit `requested_backend`/`effective_backend`/`backend_fallback_reason` diagnostics.
- Version 0.13.26 completed real serial FP32 runs on the 120s reference segment (`pytorch_run1`, `tensorrt_run1`, `pytorch_run2`, `tensorrt_run2`); TensorRT was only counted as TensorRT where `effective_backend=tensorrt`.
- Version 0.13.26 confirms engine-cache separation (`engine_build_seconds` vs `analysis_seconds`) and stable PyTorch fallback behavior when backend requirements are unavailable.
- Version 0.13.26 does not promote a backend default switch: PyTorch remains default, TensorRT remains optional due measured variability and observed candidate-merge divergence in the reference runs.
- Recommendation for 0.13.27: focus on strict backend-equivalence instrumentation (candidate/detection/track deltas incl. IoU/confidence/track semantics) and validate on a second event-rich excerpt before any default-change decision.
- Version 0.13.25 is completed: callback/preparation hotspot profiling was refined (`track_callback_dispatch_ms`, per-event callback timings, `track_pre_*` substages) and benchmarked in real 120s FP32 A/B runs.
- Version 0.13.25 confirms functional equivalence in the A/B runs (same processed frames/candidates/accepted/rejected/merged/keeper and no candidate timing/boundary diffs in exported artifacts).
- Version 0.13.25 observed a small but reproducible median gain for the optimized track path (`analysis_seconds` ~`+1.79%`, `model_track_wall_ms` ~`+2.18%`, `track_overhead_ms` ~`+2.87%` improvement) while preserving track semantics and event/candidate/boundary logic.
- Primary remaining framework hotspot is still callback-related predictor-pre work (`track_predictor_pre_ms`, mainly `track_callback_predict_start_ms`).
- Next isolated performance candidate for 0.13.26 is targeted reduction of unavoidable predictor-pre callback/setup cost, with strict tracking-equivalence checks.
- Version 0.13.24 is completed: track/framework-overhead profiling was refined (`track_callback_ms`, `track_predictor_pre_ms`, `track_predictor_post_ms`, `track_tracker_update_ms`, `track_result_build_ms`, `track_result_wrap_ms`, `track_ultralytics_misc_ms`) and benchmarked in real 120s FP32 A/B runs.
- Version 0.13.24 confirms functional equivalence in the A/B runs (same processed frames/candidates/accepted/rejected/merged/keeper and no candidate timing/boundary diffs in exported artifacts).
- Version 0.13.24 observed a measurable median gain for the optimized track path (`analysis_seconds` ~`+6.91%`, `model_track_wall_ms` ~`+5.70%`, `track_overhead_ms` ~`+7.94%` improvement), while preserving track semantics and event/candidate/boundary logic.
- OpenCV decoder prefetch from 0.13.23 remains runtime default; 0.13.24 does not change decoder semantics.
- FP32 remains default precision; FP16 stays rejected based on 0.13.21 real benchmarks.
- Version 0.13.22 is completed: track/framework overhead was decomposed further, a persistent predictor track path (`legacy` vs `optimized`) was implemented and A/B-tested, functional equivalence was confirmed, but no measurable performance gain was observed; therefore this path is not promoted as a performance default.
- Version 0.13.22 keeps FP32 as default runtime precision and does not use FP16 as an optimization path (FP16 remained rejected based on 0.13.21 real benchmarks).
- Next isolated performance candidate after 0.13.22 is decoder prefetch/decode-processing overlap (not implemented or validated in 0.13.22, and not a default decision).
- Version 0.13.21 adds isolated FP16/CUDA precision gating, fallback diagnostics and benchmark comparison metrics while keeping detection/candidate/boundary logic unchanged.
- Version 0.13.20 extends stage-level performance profiling (decode, model.track wall time, track overhead, source-level metrics) and keeps detection/boundary semantics unchanged.
- Version 0.13.19 fixes multi-source state leaks at source boundaries, keeps semantic keeper identity stable, and adds source-level diagnostics/regression tests without threshold changes.
- Version 0.13.18 fine-tunes adaptive catch/control idle tails: LOW stays 3s, MEDIUM increases from 5s to 6s, HIGH from 6s to 7s; classification logic remains unchanged.
- Version 0.13.17 replaces the fixed 3s catch/control idle tail with adaptive LOW/MEDIUM/HIGH classification based on multi-signal evidence.
- Version 0.13.16 tightens weak recovery continuation absorption and makes catch/control post-roll dynamically idle-aware (11s stays a maximum).
- Version 0.13.15 adds conservative context trimming in final overlap dedup when only outer context violates duration limits.
- Version 0.13.14 introduced a final overlap dedup pass to consolidate near-identical final highlight windows.
- Version 0.13.6 established complete diagnostics. 
- Version 0.13.10 introduced intelligent merging and action-aware clips.
- Version 0.13.9 improved goalkeeper identity and selection logic.
- Version 0.13.10 improves highlight quality and recall through smarter merging and validation.

# Roadmap

## 0.9.0

- Confirmed-contact fallback for missed distributions and clearances
- Rejected clips exported by default
- Fast FFmpeg input seeking
- NVENC auto-detection
- Parallel clip generation
- Stream-copy concatenation
- Accurate and fast clipping modes
- FFmpeg performance report

## 0.9.x

- Tune confirmed-contact thresholds with more full-match runs
- Detect whether a distribution is a pass, throw, punt or goal kick
- Improve side-switch and halftime keeper re-identification
- Add optional per-event user labels to SQLite
- Benchmark parallel job counts on HDD, SSD and NVMe storage

## 0.10.0 completed

- Multi-frame automatic goalkeeper bootstrap
- Shirt-colour uniqueness scoring in HSV space
- Camera-proximity and bounding-box-size scoring
- Goal-region occupancy and movement-pattern scoring
- Ball-contact and track-persistence evidence
- Interactive fallback for inconclusive selections
- Stable `Keeper #1` identity across ByteTrack changes
- Explainable HTML and JSON goalkeeper-detection report
- Preserve the validated 0.9.3 dynamic clip length behavior

## 0.10.x

- Tune bootstrap weights with additional full matches and different camera heights
- Detect the near-goal orientation instead of assuming lower-image proximity
- Add optional jersey-colour swatches and bootstrap thumbnails to the report
- Use later confirmed hand contacts to retroactively strengthen keeper identity

## 1.0

- Stable end-user release
- Reproducible model installation
- Windows installer
- Validated presets for common behind-goal camera positions

## 0.9.2 completed

- Dynamic clip endings and continuation chaining
- Safety tail after the final goalkeeper action
- Maximum clip duration guard

## 0.10.4 completed

- Expanded final terminal summary with source, event statistics, goalkeeper quality and performance.
- Added raw candidate and merge statistics.
- Added stabilized keeper confidence, re-identification count and realtime factor.

## 0.10.3 completed

- Clean single-line terminal progress UI without raw tqdm counters.
- Separate analysis, selection, clip-generation and concatenation phases.
- Structured final run summary.
- Detailed diagnostics remain available through `--verbose`.

## Completed in 0.12.0

- Non-recursive directory input for sequential camera files
- Natural source ordering
- Continuous multi-source timeline
- Cross-file highlight situations
- Source manifest with global offsets

## 0.13 validation

Validate action-aware clip boundaries on complete matches, especially set pieces, long goalkeeper distributions, chained attacks, source/half-time transitions, false-positive static ball tracks and the single-frame save recovery pass.


## 0.13.1

- Generic missed-action recovery pass
- Stronger false-positive validation
- Robust OpenCV packet reading and automatic reopen
- Refined action-aware clip margins

## 0.13.4 completed

- Correct routing and Qwen-pass accounting
- Add measured routing and Qwen runtimes
- Improve per-candidate retry diagnostics
- Extend tests without changing detection thresholds or clip behavior


## Version 0.13.5
Verified audit/stabilization release with last-source analysis and an explicit feature verification matrix.


## 0.15.0 completed

- Bootstrap-window recovery from stored detections.
- Recovery override guard plus independent keeper-dynamics / sustained-pressure rescue paths.
- Catch/control-to-distribution rescue for strong contact evidence.
- Minimum 2.5 s distribution tail after observed action end.
- V14 complete-video export behavior preserved.

## V0.16.28 — P0 identity and ball evidence

- Relax pose/edge visibility gates; preserve established identity through bounded occlusion, without training from uncertain frames.
- Admit anchor-matching clothing snapshots at the garment threshold; require repeated full-outfit evidence for new tracks.
- Capture raw ball detections before ByteTrack using an observation-only callback; retain tracked persons.
- P1/P2 and event classification unchanged. Real-video validation pending.

## V0.16.29 — P0.7–P0.10: Qwen, manual selection and action coverage

- Qwen uses native eager attention; Transformers 5 optional Hub kernels are disabled explicitly. If configured CUDA 4-bit loading fails, retry native CUDA FP16. No silent CPU fallback from CUDA.
- Requested visual review cannot silently succeed on a model-load failure. Persist all attempts, exception types and tracebacks in `analysis/qwen_load.json`, retain detection and its preclassification snapshot, and fail the run before publishing new clips. Retry with `--reclassify-only --qwen`. Successful reports identify effective model mode and review counts/errors.
- Default manual-first selection requires a new confirmation for each fresh detection (including overwrite). Reuse of the persisted profile is only allowed in explicit retracking, unless forced reselection is enabled; completed detection resume/reclassification do not repeat detection.
- Final export preserves the known action start/end for accepted and rejected candidates; source boundaries remain mandatory unless the existing cross-source policy allows otherwise. A source-limited action is recorded without altering the observed action timestamps. The observed core takes precedence over duration trimming.
- No changes to event thresholds, routing decisions, recovery or P1/P2. Actual Windows RTX 5070 Ti Qwen execution and real-video validation remain pending.

## V0.16.30 — P0.11–P0.16: reliable visual review

- Six-field JSON contract: a single evidence enum, matching category, actual image references, bounded numeric scores and short description. Derive legacy contact/corner booleans only from the validated contract. Contradictions and invalid data remain unknown.
- Enforce schema during greedy generation through LM Format Enforcer's public core (compatible with Transformers 5.27 tokenizer relocation). Log constraint setup/callback failures and fall back explicitly to strict prompt validation. Never accept schema validity alone as visual truth.
- Stop generated-token/punctuation loops, bound token budget, preserve raw responses and pass-specific validity/constraint/loop counters. Retry prompts address the specific failure without anchoring the next review to the prior prediction; conflicting valid passes remain unknown regardless of confidence.
- Large FRAME labels, no timestamp on image, numbered text/image pairs and actual frame-count bounds. Timestamps remain in image filenames.
- `--qwen-precision auto|4bit|fp16|bf16`; explicit modes never silently fall back. `--qwen-compare --reclassify-only` replays the original preclassification snapshot without YOLO or clip updates, emits `analysis/qwen_precision_comparison.json`, including first-pass image hashes and per-mode evidence/decision/error statistics. Accuracy requires human labels; no automatic choice of a different production precision.
- P1/P2, routing eligibility, event thresholds, YOLO, tracking and clip boundaries unchanged. GPU precision-quality comparison must be run on the target machine.

## 0.16.31 — Qwen input audit

Auto precision prefers BF16, then 4-bit, then FP16 on CUDA. Explicit precision remains strict. Lossless input/original PNG pairs and frames.json record timestamps, boxes and crop bounds; comparison exports per precision. Processor grid is recorded in generation metadata. Isolated human-labelled review: `analyze VIDEO --output EXISTING --qwen-confirmed-actions labels.json`. Labels are a JSON list of objects with start, contact, end (global seconds) and expected (visible_contact, visible_corner or visible_no_contact). No cached decisions or clips are changed. Real visual verification remains pending.

## 0.16.32 — P0 Qwen visual-input experiment

- Isolated cache-only audit: BF16 by default, one model load, seven controlled variants (production baseline, neutral prompt with JSON constraints, identical prompt without constraints, free description, unmarked composite, native keeper detail, contact-focused temporal sequence).
- Export lossless originals, marked/unmarked/detail inputs, crop and ball-coverage metadata, frame timestamps and decoder indices. Reconstruct the actual Qwen2-VL processor patches into RGB PNG previews; record exact tensor hashes, grid, resolution and visual tokens. Unsupported layouts are reported explicitly.
- Compare image and processor hashes for prompt-only trials; retain raw outputs, validation and optional human-label matches. No changes to routing, event thresholds, detection, candidate records or clips. The comparison uses a strictly read-only database and generates a separate video-free, lossless ZIP. Actual visual quality still needs verification on the target GPU.

## 0.16.33 — P0 evidence audit

- New isolated `--qwen-evidence-audit`: select plausible ball hypotheses from all cached frame detections, keep discontinuities, competing hypotheses, insufficient support and ambiguous shoe/ball observations explainable. Never promote a tracking hypothesis to contact evidence by itself.
- Select an evidence-supported contact-time hypothesis (explicit unverified trigger fallback, or human-labeled contact), sample densely, and use one source-bounded native union crop encompassing the confirmed goalkeeper and supported ball boxes. Keep the ordinary baseline as a reference.
- Compare 384/768 requested image tokens on the same ROI sequence and prompt. Verify actual token grids and image hashes, report projected ball dimensions and CUDA peak allocated/reserved memory. Do not equate upsampling with recovered source detail; failed high-resolution runs are explicit.
- Two-stage free observations and independent structured visual verification on identical processor pixels; the experimental single-action enum derives evidence/category together, preventing contradictory pairs; require cited distinct frames with coherent supported tracking for a decisive diagnostic result. Unsupported or contradictory claims remain UNKNOWN, not a rejection of the candidate. Human labels, not decisiveness, determine accuracy.
- Content-addressed lossless processor previews (including deduplication of repeated temporal slices), report and split ZIPs (target 32 MiB). No duplicate raw source images or videos. Old input/precision audits and production pipeline remain available and unchanged in behavior. Real-video and real-GPU validation required before enabling experimental decisions in production.

## 0.16.34 — P0 evidence audit correction

- Explicit native ROI resize to patch/merge-aligned 384/768-token grids; disable processor auto-resize only for audit requests and restore it afterward. Validate every actual grid; the comparison requires identical native images, strictly larger processed areas and token counts, and different tensor hashes.
- Select a close, unambiguous moving-ball hypothesis, prioritize before/contact/after observations on the same trajectory, and record remaining uncertainty. Bounded native-resolution ball-only YOLO retry on CPU (max 25 frames, 960px inference, 0.06 confidence); revalidate the retry independently before replacing insufficient cached evidence.
- Keep free observations diagnostic-only. Independent verification receives images and a neutral prompt, never previous free-text claims. Confirm only corroborated matching evidence/category with shared supported frames on identical model-input pixels.
- Export a snapshot-bound reference-label template. Humans supply labels; report evidence/category matches, errors and abstentions separately. No production detection, routing, candidate, or clip changes. Real-video and real-GPU validation remains necessary.

## 0.16.35 — P0 multi-episode evidence and native-resource audit

- Use the same timestamp association policy for planning, sampling, and decoded-frame validation. Re-evaluate the actual decoded temporal support before deciding on a local retry; search bounded later/earlier windows with larger native ROIs, retaining competing hypotheses and independent retry diagnostics. At most three 25-frame retries per candidate.
- Use velocity-aware links and conservative ambiguity/unsupported stationary-jump filtering. Read keeper and other person boxes from the same cached frame; distinguish keeper, other-player, away and ambiguous proximity. Tracking can corroborate, never prove physical contact.
- Review up to four distinct source-local action hypotheses across the review window, including acquisition/release and later keeper actions. The audit-only enum distinguishes receiving a pass, deliberate distribution, hands catches, and field-player contact; require a genuine consistent incoming/departing ball trajectory where applicable. Independent verification remains mandatory; unknown is not a rejection.
- Token ceiling adapts to native crop area, frame count and available GPU memory; release unused CUDA allocator blocks before and after each trial. Preserve actual processor-grid validation and report explicit native-budget skips. Upsampling cannot recover source detail.
- Reference labels may specify an ordered action sequence and category; report ordered matches, abstentions, and keeper false positives separately. Human-confirmed snapshots are evaluation fixtures, never recognition rules or prompt inputs. No production candidate, detection, routing or clip changes. Real-video and real-GPU validation remains required.

## 0.16.36 — P0 quality-first contact and action verification

- Recognition quality takes precedence over runtime and VRAM optimization. The read-only evidence audit uses 384/768-token resolution comparisons and 768 tokens per image for all decisive reviews, including secondary episodes and fresh context. Native crop size and free CUDA memory are diagnostic only; upsampling does not restore lost source detail. Failed high-quality inference is recorded, never silently replaced by low-quality evidence.
- Require explicit visible contact frame numbers, body part (hand/foot/body), and observed before/after state in the audit JSON. Compare source-local motion with those exact contact frames; a ready stance, proximity or merely an incoming ball cannot certify a save/catch. Distinguish hand catch/control, foot reception/release, deflection, and field-player contact. Native CPU pose inference (default `yolo11s-pose.pt`, first use may download weights) corroborates wrist/ankle geometry without changing keeper identity. Missing or ambiguous pose measurements are reported and are not proof of contact.
- Preserve up to eight distinct player/action hypotheses, including closely spaced different actors and arrival/release phases. Wider native redetection searches up to five distributed windows per initial phase and up to 150 sampled frames per candidate, including full-frame 1920px inference when the source size warrants it. Order confirmed actions by actual cited contact time rather than trigger time.
- Re-decode new wider-context frames and verify agreement by actual contact time, body part and action; if unresolved, independently review the fresh sequence. Never resolve a contradiction between two verified views by confidence alone. Preserve raw trials, actual processor previews, pose status and abstentions. No match-specific labels or reference JSON required.
- The experimental audit remains read-only. Production detection, routing, classification decisions and clips are unchanged until actual-video validation supports promotion. The real Windows/CUDA run and pose-weight availability must be verified on the target machine.

## 0.16.37 — Model-independent visual comparison

- `--vlm-compare --reclassify-only` compares six local model profiles serially (Qwen2.5-VL-3B BF16, Qwen3-VL-4B BF16, Qwen3-VL-8B NF4, Qwen3.5-9B NF4, InternVL3.5-8B-HF NF4, experimental Cosmos-Reason2-8B NF4). Use `--vlm-models` to select a subset. Default profiles require CUDA and a recent Transformers version (5.27.1 used for processor tests); no remote model code, precision fallback, hidden CPU offload, or automatic production switching. Cosmos is experimental on 16 GB; official recommendations exceed that hardware. Failed model loads/inference are recorded and the remaining models continue.
- Freeze uniform source-bounded sequences once (overview plus cached local action hypotheses, 12 frames by default; `--vlm-frame-count 8|12|16` explicitly chooses a shared count). Save lossless numbered images with the tracked keeper box, record decoded indices, timestamp mapping, sampling FPS and source/processor hashes. Compare identical source images through separate image and actual video inputs. Qwen uses explicitly sized 768-token image grids and native temporal patch processing without processor resampling; InternVL uses its native tile/video preprocessing. Record actual spatial/temporal grids or tensor shapes; identical source pixels do not imply identical model encodings.
- Use the same neutral contact-action prompt and strict post-generation JSON validation (no grammar bias); retain raw proposals, contact/body-part evidence and tracking/pose corroboration separately. Report per-modality category/abstention/error counts, ordered candidate actions and optional snapshot-bound human reference metrics. No accuracy or model winner inferred from confidence or decisiveness; inspect actual candidate actions and test independent recordings. Cached candidate selection still limits recall evaluation.
- Report `debug/vlm_model_comparison/run_*/report.json`, with one shared lossless input set next to it. No analysis database, detection, existing clips or production model changes. Native-video processor tests and simulated model failures are not real model/GPU accuracy validation.

## 0.16.38 — P0 staged quality-first model comparison

- Diagnostic comparison only: preserve the cached analysis, production classification and clips. Normalize unambiguous lexical aliases (approaching/approach, held/controlled, hands/hand etc.) and retain the complete original description while adapting the legacy 160-character display field. Never invent missing fields, contact frames or actions. Report normalization and validation counts.
- Independently review ball/keeper visibility, actor/body-part and before/after motion, then classify. Only agree on independently cited contact frames and compatible motion; existing trajectory/pose gates remain mandatory. Missing or inconsistent evidence stays unknown. Raw responses from every stage are retained.
- Source-local overview plus 6.25, 12.5 and 25 FPS target windows around each phase (integer native frame stride; actual FPS reported; never duplicate frames). Scan the candidate review context at >=5 FPS with full-frame and overlapping native tiles, then native-frame scans around contact hypotheses. Deduplicate observations before trajectory validation. Use the existing YOLO model by default; optionally supply a locally trained football detector with `--vlm-ball-model path/to/weights.pt` (named ball class required). No new trained weights are supplied; actual ball recall requires real-video validation.
- InternVL video: explicitly letterbox each native input to the model's square patch-aligned vision size, disable further resize and check the actual tensor dimensions to avoid the rectangular pixel-shuffle failure. Native image inputs still use its tiling path; source hashes match, processor pixels can differ.
- Cosmos: request access at https://huggingface.co/nvidia/Cosmos-Reason2-8B and run `hf auth login` locally. Its profile uses the cached Hugging Face login, reports access-required separately, never saves a token in the repository or report. No permission bypass. GPU compatibility and checkpoint access must be verified by the operator.
- Recommended first comparison: `--vlm-compare --reclassify-only --vlm-models qwen3-8b qwen35-9b`. Additional models remain selectable; independent stages and dense windows increase runtime substantially. Report at `debug/vlm_model_comparison/run_*/report.json`. Real target GPU and independent recordings remain required before production promotion.

## 0.16.39 — Diagnostic YOLO precision warning fix

- The tiled ball detector reuses the established Ultralytics precision compatibility helper: explicit FP32 via `quantize=32` when supported, otherwise legacy `half=False`. Avoid deprecated arguments on every image tile; retain actual precision, tile sizes, confidence, tracking and classification. Do not globally suppress warnings. A running comparison can finish unchanged; the fix takes effect on the next launch.

## 0.16.40 — P0: independent goalkeeper-relevant game context

- Production analysis with Qwen enabled now runs a second, candidate-independent full-field search over all source files (overlapping 8s windows, 6s stride), including windows with no ball detection, contact or prior candidate. Standalone opponent corners, conceded goals, shots off target, dangerous crosses, active sweeping/angle closing and missed save attempts are eligible; threatening free kicks are configurable. The defended goal must be visually attributable to the selected keeper. No recording-specific labels, filenames or timestamps.
- Use the existing local Qwen3-VL-8B NF4 adapter for this new pass only (configurable); the contact model and read-only comparison/audit modes remain unchanged. Review 16 full-field frames and independently verify proposed events on fresh samples (24 frames by default, alternate frame/native video mode); require the same category, temporally compatible evidence and valid frame references. Unknown, contradictory, low-confidence or failed reviews are not positive evidence. A negative contact review alone is not a negative game-context review.
- For an accepted contact candidate with explicit valid visual no-contact evidence, reject as ordinary play only when independent frame/video negatives cover the complete observed action and no overlapping uncertain or relevant situation remains. Don't reject supported contact or an active no-contact event based on proximity alone.
- Preserve category-specific pre/post context, including build-up to corners and goals; merge related action cores within a source and keep all event labels and absorbed-candidate ancestry. Do not merge unrelated events solely because padded clips overlap. Store original detection snapshots separately; cached reclassification can discover new scenes without tracking again.
- Record raw decisions, source mappings, processor diagnostics, abstentions, stage failures, and status in `analysis/game_context.json`; report status/counts in CLI and HTML. No video or frame-image dump for the new scan. Qwen disabled and benchmark runs retain their former behavior. Real match and Windows/CUDA validation still required; full-timeline visual inference may materially increase runtime.


## v0.16.41 — football-first diagnostic review

Use `analyze VIDEO --output EXISTING --reclassify-only --football-review --qwen-audit-indices 1 16 29` or repeat `--football-range START END` (global seconds). Qwen3-VL-8B reviews overlapping 12-second full-field windows with 24 frames, using cached keeper boxes as optional hints. Four categories: A goal defense, B space defense, C distribution, D set pieces. No contact gate, no new YOLO, no reference labels, no clip or database changes. Raw proposals and timestamps in `debug/football_review/run_*/report.json`; overlapping proposals are not deduplicated and are not verified ground truth. Production pipeline unchanged pending evaluation.

## v0.16.42 — P0 football-first quality comparison

- [x] Isolated NF4/BF16, images/native video, dense 6.25/12.5 FPS target windows, higher spatial resolution, full-field/keeper detail and evidence-focused prompt ablations plus combined trial.
- [x] Per-variant/per-selection diagnostics and explicit failure reporting without rerunning detection or altering production decisions.
- [ ] Run the same small scene selection on Windows/CUDA; inspect ball/actor attribution, correct categories and event intervals, not proposal counts alone.
- [ ] Verify on independent matches before promoting any variant to production.

## v0.16.43 — P0 mathematische Erkennung

- [x] Isolated pre-Qwen snapshot and model-free motion A/B, plus matching prior visual proposals.
- [x] Conservative two-sided track stitching, actor separation, arrival/control/release chains, visibility/ambiguity diagnostics and optional source-local full-cache search.
- [x] Selected-window native tiled ball redetection path without full retracking.
- [ ] Validate assisted ball recall and complete action chains on original videos on Windows/CUDA; compare correct intervals and classifications to actual video, not only positive counts. Evaluate additional recordings as they become available.
- [ ] Separate geometric defended-goal/set-piece recognition (goals and corners without keeper contact); hybrid promotion only once verified. No-contact situations must not be discarded by contact-only evidence.

## 0.16.44 – Mathematical trajectory P0

- [x] Global path, two motion models, camera translation, original evidence
  preservation, static/foot filters, occlusion and phase tracking.
- [x] Diagnostic MP4, reusable measurement cache and per-scene comparisons.
- [ ] Verify on the original Windows/CUDA recordings. Review ball identity,
  possession and release against the video before production use.

## 0.16.45 – Football categories

- [x] Calibrated source-wide A/B/C/D proposal review, fallback, multi-label
  clip planning, isolated export and diagnostics.
- [ ] Validate shot outcomes, set pieces, keeper involvement and cut timing
  against manually reviewed matches before changing production defaults.
- [ ] Assess depth ambiguity, player team attribution, and off-screen restarts.

## 0.16.46 – Wide-angle calibration

- [x] Support curved lines and partially visible areas in cached A/B/C/D review.
- [ ] Verify alignment at the posts, centre and frame edges across camera setups.

## 0.16.47 – Calibration feedback

- [x] Preview unfinished lines, preserve valid overlays and retry invalid clicks.

## 0.16.48 – Calibration display

- [x] Fit calibration to available desktop space with separate instructions.

## 0.16.49 – Temporal football review

- [x] Review short gaps, build-up phases, independent clearance and keeper
  events, relative player motion and category decisions from existing data.
- [ ] Validate newly proposed actions across unseen matches and camera angles.

## 0.16.50 – Action review

- [x] Add optional action-based selection, restart checks, release context,
  independent cuts and overlap handling to cached review.
- [ ] Validate misses, corner hypotheses and edited boundaries on other games.

## 0.16.51 – Score review

- [x] Review all sources for unlabelled action, direct touches and possible
  off-screen corners. Keep action comparisons and diagnostic timelines.
- [ ] Check extra proposals and missed events on independent full matches.

## 0.16.52 – Identity and football context

- [x] Reconcile continuous keeper tracks across disputed intervals per source,
  retain quick touches, and route isolated clearances and setup to review.
- [ ] Validate handovers, shots, executed restarts and borderline exclusions
  on further full matches with independent manual review.

## 0.16.53 – Executed deliveries

- [x] Check full-source reactions, high flights and alternative measurements
  before selecting clips. Track selection changes between compatible reviews.
- [ ] Check the delivery rule against further camera angles and matches,
  including aerial clearances and non-executed restarts.
