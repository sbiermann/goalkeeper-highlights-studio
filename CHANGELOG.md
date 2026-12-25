## v0.16.27 - Tracking recovery and identity stability (P0–P2)

- Use persistent public YOLO tracking for warmup and all frames; remove callback and tracker-update monkey patches. Keep source-boundary resets. The former optimized selection is now a compatibility alias.
- Preserve external wall/YOLO timings; internal profiling fields are retained for compatibility but explicitly marked unavailable.
- Keep an already confirmed keeper briefly through a mild single-garment fluctuation or unknown visibility, without learning or switching identities. Use up to six coherent outfit references anchored to the immutable manual profile; require complete matching outfits for handovers.
- Distinguish visible garment mismatch from unknown visibility; record per-garment visibility and bank size in decision diagnostics.
- Export per-source and global detection coverage, trackless/qualified ball counts and sustained empty-person gaps to `detection_health.json`; warn on major coverage failures. Counts are post-tracking, not raw pre-tracker inference.
- Declare `lap`; synchronize defaults; use `quantize` where supported, falling back to the older Ultralytics precision API.
- Regression tests use real Ultralytics registration and ByteTrack with 300 deterministic frames, without needing model weights. Real CUDA/video validation remains pending.

## v0.16.26 - Routing regression coverage

- Update HIGH routing fixtures to include corroborating tracking evidence.
- Cover weak tracking, rejected candidates and disabled Qwen; expose the reason for HIGH downgrade.

## v0.16.25 - P2.1/P2.2

- Cache recovery observations between database writes with defensive copies.
- Periodic Qwen allocator cleanup and explicit tensor reference release; retain frame budget and review rules.
- Record extraction, cleanup, planning and cache metrics.
- Add action review audit with boundary flags and both normalized visual passes.

## v0.16.24 - P1.4–P1.6

- Prioritize action boundaries and contact-near frames.
- Validate actual image indices, boolean types, numeric ranges and semantic consistency; retry malformed/unknown evidence.
- Require corroboration for direct high routing and visual rescue; protect strong rejection reasons and allow corroborated borderline review.

## v0.16.23 - P1.1–P1.3

- Mask recovery by action cores rather than padded clips; reject motion estimates across observation gaps or track changes.
- Localize recovery triggers using close dynamic evidence instead of search-window starts.
- Plan accepted action windows with category-specific context and evidence-linked continuation, bounded by source and next accepted trigger.
- Preserve existing rules for distribution, corners and unlocalized recovery.

## v0.16.22 - P0.3/P0.4

- Separate visual review windows from export boundaries; include detected action core and trigger within source limits.
- Retry context no longer mutates export boundaries.
- Enforce trigger containment after final clip refinement and source clamping, with diagnostics.
- Rebuild stale clips after retracking.

### P0.2 follow-up

- Require independent agreement of all three clothing regions for manual-anchor tracking and reuse; no compensation by location or track ID.
- Conservative geometric visibility gate; brief existing-track grace without reference updates, no new track confirmation on unknown visibility.

## v0.16.21 - manual goalkeeper anchor

- Add manual-first selection on the first frame containing detected people, with automatic modes retained.
- Persist recording-scoped torso, shorts and socks colour histograms outside the analysis output; reuse only on a clear appearance match.
- Keep the original anchor immutable during adaptive tracking; allow explicit reselection.
- Leave event classification and clip boundaries unchanged.

## v0.16.19 - split debug archives

- Separate diagnostics, tracking database and independently extractable image archives (20 MB target).
- Apply split export to both analysis and debug-export.

## 0.16.20

- Separate keeper identity and multipart appearance profiles with protected reference and identity provenance.
- Improve observed ball continuity, visual review and defensive corner proposals.
- Require corroborated release evidence and adapt isolated clip boundaries.
- Add cached detection replay via `--retrack-only` with database backup and timeline validation.
- Unit tests: 328 passed on Windows; end-to-end video validation pending.

## v0.16.18 - compact debug export

- Save debug image copies as JPEG without changing inference images.
- Repackage existing diagnostics with debug-export --compact, without rerunning analysis.
- Preserve original files and exclude video and nested archives.

## v0.16.17 - inspectable visual inputs

- Action-centered sampling, numbered debug images, aspect-preserving keeper crops and ball hypotheses.
- Conservative normalization of visual evidence and visible Qwen progress.
- Exclude nested ZIP archives from diagnostics.
- Full match validation pending.

## v0.16.15 - cached visual review and bounded inference

- Add --reclassify-only to reuse cached candidates and regenerate exports.
- Bound visual frame count and image tokens; release first-pass tensors before retry.
- Distinguish weak continuation markers from corroborated continuation for compact windows.
- Add regression tests; full video and GPU validation pending.

## v0.16.14 - general event review and compact action windows

- Route uncertain recovery and sweep candidates to optional visual review, including previously rejected candidates.
- Allow visually confirmed defending corners without goalkeeper contact when Qwen is enabled.
- Trim excess context around isolated observed actions while preserving merged phases and possession.
- No recording-specific overrides. Real-match validation pending.

## v0.16.13 - remove recording-specific review overrides

- Remove the recording-specific review-feedback hook and hardcoded per-event accept/reject and trim overrides introduced in v0.16.11 and v0.16.12.
- Preserve the general-purpose detection, classification, and clip-window logic from v0.16.10.
- Disable recording-specific keeper-identity trace timestamps by default; diagnostics remain configurable.
- Add regression tests asserting no built-in match overrides or trace timestamps.
- IMPORTANT: Output for 162_0913 will revert to automatic decisions, and may be worse than the manually overridden v0.16.12 result.

## v0.16.12 - clip 006 reviewed timing adjustment

- Move the verified 162_0913 clip 006 start and end 20 seconds later (478.0-513.0 s).
- Preserve all other human-reviewed decisions and clip boundaries.

## v0.16.11 - reviewed clip calibration (162_0913)

- Source-fingerprint-guarded visual-review corrections for clips 001, 004, 006, 007, 009, 010 and 018.
- Corner kicks can be explicitly marked editorial highlights without keeper contact, only where visually verified.
- Audit trail in debug/human_review_applied.json; unmatched/ambiguous candidates never receive edits.
- Detection, Re-ID and automatic event scoring unchanged; review decisions are not disguised as model predictions.

## 0.16.10 (V16.0.10)

- Keep an existing pending keeper handover alive during a narrowly tied score only when one real ball clearly favors that player over all rivals.
- Require strong reference appearance, spatial continuity and repeated pending evidence; do not shorten confirmation or relax existing diving-save validation.
- No automatic acceptance of the 1301-second recovery candidate without independent ball-motion evidence.
- Full-game validation is required before claiming either missing highlight is restored.

## 0.16.6 (V16.0.6)

- Revert the accelerated keeper re-identification cooldown introduced in V16.0.5 after the real-game run lost three previously accepted highlights.
- Preserve the V16.0.5 distant diving-save validation that rejected the known false positive near 288 s.
- Add a regression assertion that even strong re-identification evidence must respect the normal cooldown.
- Keep all V16.0.4 appearance-reference handling, candidate merging and clip-boundary logic unchanged.

## 0.16.5 (V16.0.5)

- Require credible ball proximity or corroborated trajectory for low-confidence diving saves; prevent distant field-player motion from becoming a save.
- Permit faster confirmed re-identification only after repeated strong reference, continuity and score evidence; preserve ambiguity and confirmation guards.
- Keep sparse-ball recovery (1301 s) conservative: insufficient ball evidence is not automatically promoted to a highlight. Further detector-level work requires visual validation.
- Preserve all V16.0.4 clip boundary rules and the confirmed 1327 s highlight.

## 0.16.4 (V16.0.4)

- Update appearance reference only after confirmed keeper re-identification (conservative, no change to provisional track acceptance).
- Replace deprecated TOML license table with SPDX `Apache-2.0` expression.
- Keep existing interaction-validation thresholds and clip boundaries unchanged pending real-game verification at 288, 613 and 1301 seconds.

## 0.16.3 (V16.0.3)

- Keep a pending goalkeeper track through brief near-ties only with strong appearance and continuity evidence; stable identity still requires confirmation.
- Prevent weak non-possession recovery candidates from forming overlong action chains; leave genuine possession merges unchanged.
- Add focused regression tests. Changes require real-match validation before release.

## 0.16.3 (V16.0.2)

- Add focused per-frame keeper identity decision tracing (confirmed/provisional/rejected, candidate scores, event-engine gating).
- Export JSON and CSV traces in debug packages for match 162_0913; no changes to highlight acceptance or clip boundaries.

## 0.16.1 (V16.0.1)

- Preserve provisional keeper observations separately from confirmed ByteTrack identity.
- Feed provisional tracks into event detection only after repeated evidence and close ball proximity.
- Do not count provisional observations as re-identifications or mutate stable keeper identity.
- Experimental: requires real-game comparison; false positives remain possible.

## 0.16.0 (V16.0.0)

- Fix: new ByteTrack identities are not exposed as keeper observations until confirmation frames have elapsed.
- Reject ambiguous new-track matches and appearance mismatches; keep established keeper tracks stable.
- Configurable re-identification margin and reference similarity; four regression tests.
- Conservative identity-only first pass; no event, acceptance or clip-boundary heuristics changed.
- Requires validation against new match videos; does not guarantee recovery of previously rejected events.

## 0.15.4 (V15.0.4)

- Longer stationary keeper-control tails, including across contiguous source-file boundaries.
- +2 s for the remaining strong-release and merged catch/control tail cases.
- Production trigger/action fallbacks for broad diagnostic recovery/clearance merges when child candidates were already absorbed.
- V15.0.3 restart-control and motion-only recovery rejection behavior remains unchanged.

## 0.15.3 (V15.0.3)

- Stabilizes clip boundaries from the V15.0.2 validation run without changing the established accepted/rejected decisions outside the targeted recovery false positive.
- Keeps unreleased keeper-control distributions visible longer and preserves that tail across contiguous camera files.
- Extends strong controlled-release and merged catch/control tails where the visible keeper action was still being cut short.
- Prevents restart-control compaction from ending before a long observed keeper action, including stoppages before a goal kick.
- Focuses broad diagnostic recovery/clearance merges on the strongest concrete child action instead of exporting the full diagnostic envelope.
- Tightens keeper-dynamics-only recovery rescue so motion requires corroborating contact, possession, or close ball proximity.

## 0.15.2 (V15.0.2)

- Fix: Der spezifische `recovery_sustained_pressure_rescue`-Marker bleibt bei der finalen Interaktionsvalidierung gemergter Recovery-Kandidaten erhalten.
- Dadurch greift das in V15.0.1 eingeführte Active-Window-Trimming für den validierten Clip-26-Fall tatsächlich und entfernt den langen inaktiven Lead-in.
- Keine Änderungen an Detection-Thresholds, Acceptance-Regeln oder den übrigen V15/V15.0.1-Fixes.
- Regressionstest reproduziert den echten Fehlerpfad ohne vorab gesetzten Sustained-Pressure-Marker.

## 0.15.1 (V15.0.1)

- Bootstrap-Recovery am Videoanfang erhält einen eng begrenzten Evidenz-Rescue; spätere schwache Recovery-Kandidaten bleiben davon unberührt.
- Akzeptierte Distributionen behalten ihren konfigurierten Mindest-Tail auch über eine exakt zusammenhängende Kamera-Dateigrenze, ohne Cross-Source-Clips global freizuschalten.
- Sustained-Pressure-Recovery wird nach erfolgreichem Rescue auf ein aktives 22-Sekunden-Fenster zugeschnitten, um lange inaktive Lead-ins zu entfernen.
- Regressionstests für die drei V15-Validierungsfälle ergänzt.

## 0.15.0 (V15)

- Recovers keeper actions that happen during the automatic goalkeeper bootstrap window by reusing already stored detections; no second YOLO pass is required.
- Adds a recovery override guard so optimistic recovery geometry cannot promote a scene when final keeper-interaction evidence is absent.
- Adds conservative distribution-control rescue paths for catch/control followed by distribution, including low-motion controls with strong contact/ball/identity evidence.
- Adds two independent recovery rescue paths: strong keeper dynamics and sustained close-pressure evidence. This keeps no-contact set-piece pressure recoverable without globally lowering interaction thresholds.
- Ensures accepted distribution clips retain at least 2.5 seconds after the observed action end (subject to source/max-duration bounds).
- Keeps V14 complete-video separator/rebuild behavior unchanged.

## 0.14.0 (V14)
- Finalized release on top of the validated 0.13 detection/analysis baseline, with no intended behavior changes to detection, tracking, candidate scoring, boundary thresholds, recovery logic, or accepted/rejected decisions.
- Added separator/title cards only between clips in the combined `goalkeeper_highlights.mp4`; no separator before the first highlight and none after the last highlight.
- Separator title text uses human-readable event category names together with the highlight number (for example `Highlight 2 - Catch / Control`).
- Official default separator duration is now `highlights_complete.separator.duration_seconds: 1.0` (authoritative defaults synchronized in `config/default.yaml` and `src/goalkeeper_highlights/default.yaml`).
- Windows separator rendering uses explicitly resolved font files for FFmpeg `drawtext` robustness.
- Complete-video rebuild path normalizes video/audio stream timestamps to avoid frozen video with running audio, A/V desynchronization, accelerated catch-up playback, and increasing inter-clip delay drift.
- `analyze --rebuild-highlights-only` rebuilds only `goalkeeper_highlights.mp4` from already generated highlight clips and does not rerun source analysis, YOLO/tracking, event detection, Qwen/VLM routing, classification, or clip extraction.

## 0.13.33
- Follow-up-Stabilisierungsrelease auf Basis der Root-Patches `v13.1` bis `v13.7.3` mit Fokus auf robuster Szenenabgrenzung bei unveränderter Event-/Candidate-/Recovery-/Threshold-Grundlogik.
- Neue konfigurierbare Catch/Control→Distribution-Phasentrennung (`internal_phase_gap_split`) mit dedizierten Split-Parametern (`*_min_action_gap_seconds`, `*_first_tail_seconds`, `*_pre_roll_seconds`, `*_post_roll_seconds`) für präzisere Clip-1/Clip-2-Grenzen statt pauschaler Fenster.
- Split-Logik wurde gegen Regressionen gehärtet: kein Split für Forward-Leading-Context in direkt folgende starke Keeper-Aktionen, spätere Split-Entscheidungen erzwingen sofort die dedizierten Split-Boundaries, und Phase-Merge-Rescues respektieren einen expliziten Split-Guard.
- Backward-Compatibility: Split-Verhalten ist effektiv opt-in (aktiv nur bei vorhandener Split-Konfiguration); ohne diese Settings bleibt das etablierte Merging-Verhalten erhalten.
- Catch/Control-Merge-Boundaries verfeinert: aktionszentrierter Core-Zuschnitt nur für kompakte Merge-Gruppen mit genau zwei Folgekandidaten; größere Merge-Gruppen behalten den stabilen Legacy-Start und werden konservativ nur über die maximale Core-Dauer gekappt.
- Interaktionsvalidierung erweitert um gezielte False-Positive-Guards: `weak_distribution_without_release`, `weak_merged_control_without_release` und `implausible_long_static_control_track` werden konsistent rejected.
- V13.7.3 ergänzt kontextuelle Rescue-Marker (`weak_distribution_phase_context_rescue`, `weak_merged_control_phase_context_rescue`), damit in kohärente Same-Keeper-Catch-Phasen eingebettete schwache Übergangssignale nicht fälschlich von den neuen Guards verworfen werden.
- Boundary-Feintuning für Distributionen: restart-/recovery-inflationierte Merges werden auf einen frühen kompakten Core begrenzt (`restart_recovery_compact_core`), während starke kontrollierte Releases einen kurzen zusätzlichen Tail erhalten (`distribution_strong_release_tail`), ohne durch nachgelagerte Kompaktregeln wieder abgeschnitten zu werden.
- Defaults in `config/default.yaml` und `src/goalkeeper_highlights/default.yaml` für die neuen Split-Parameter synchronisiert; zusätzliche Regressionstests in `tests/test_action_aware_clips.py` und Fixture-Korrekturen (`v13.7.2`) sichern reproduzierbare Assertions ab.
- Debug-Archivname für diesen Stand: `goalkeeper_highlights_debug_v0.13.33.zip`.

## 0.13.32
- Qualitäts-/Boundary-Stabilisierungsrelease mit real verifiziertem Referenzstand für die ersten 20 chronologischen Clips/Candidates; vollständige Testsuite: **209 passed, 0 failed**.
- Preparation-Pre-Roll für kompakte Distribution-/Clearance-Cores korrigiert: die Referenzfälle 8/10 behalten nach dem finalen Core-Zuschnitt rund 2 Sekunden Vorbereitungskontext, ohne alte lange Vorläufe wiederherzustellen.
- Recovery-Diagnostik um zeitlichen Kontext zu benachbarten akzeptierten Keeper-Candidates erweitert und daraus einen konservativen Neighbor-Context-Rescue abgeleitet; der verifizierte Recovery-Fall wird akzeptiert und auf ein kompaktes **11-Sekunden-Fenster** begrenzt.
- Regression-Schutz bestätigt: `diagnostic-recovery-0004` und `diagnostic-recovery-0005` bleiben rejected; bereits freigegebene Clips bleiben stabil.
- Lange, stark gemergte `catch_or_control`-Final-Overlap-Phasen verwenden konsistent einen **24-Sekunden-Core-Limit**-Pfad; der Referenzfall Clip 20 liegt bei 24 Sekunden.
- Keine Candidate-ID-, Clipnummer-, Dateinamen- oder Timestamp-Hardcodings; Regeln bleiben generalisierbar.
- Performance-Basis unverändert: PyTorch FP32, OpenCV-Prefetch und Packed-Result-Conversion bleiben Produktionspfad; weitere Mikrooptimierungen sind gegenüber breiter Qualitätsvalidierung nachrangig.
- Nächster Schritt: Clips ab 21 prüfen und anschließend mehrere unabhängige Videos validieren. Fachliche Nutzerpräferenzen sollen künftig bevorzugt über konfigurierbare Policy-/Boundary-Regeln statt über neue Code-Sonderfälle abgebildet werden.
- Debug-Archivname: `goalkeeper_highlights_debug_v0.13.32.zip`.

## 0.13.31
- Credit-effizienter Logik-/Boundary-Release ohne Realvideo-Läufe durch Junie (`MAX_REAL_VIDEO_RUNS=0`): Fokus ausschließlich auf Clip-Klassen 12/15/17/20 bei unveränderter Performance-Basis (FP32, Prefetch, Packed, bestehender Trackpfad).
- Restart-Relevance-Guard verfeinert: `irrelevant_outside_box_restart` wird für stark verifizierte Distribution-Phasen konservativ überstimmt (Kontakt/Possession/Interaction/Ball-Confidence plus Release-Signal), während schwache isolierte Restarts weiterhin rejected bleiben.
- Kontextuelle Recovery-Rescue ergänzt: kompakte, lokal belegte `recovery_uncovered_activity`-Kandidaten können trotz striktem Recovery-Interaction-Threshold akzeptiert werden; kontextlose/zu breite Recovery-Fenster bleiben rejected.
- Boundary-Core-Regeln erweitert: kleine zusätzliche Tail-Erhaltung für restart-gerettete Distributionen, kompakter Core-Zuschnitt für lange Multi-Distribution-Phasen sowie kompakteres Rescue-Fenster für akzeptierte kontextuelle Recovery-Kandidaten.
- Catch/Control-Langphasen erhalten zusätzlich eine konservative `final_overlap`-Core-Kappung für sehr lange, stark gemergte Phasen statt reinem Max-Duration-Clamp.
- Neue gezielte Regressionstests für Restart-Rescue, Recovery-Rescue und Boundary-Core-Verhalten ergänzt; Default-Konfiguration in `config/default.yaml` und `src/goalkeeper_highlights/default.yaml` synchronisiert; Debug-Archivname via Version jetzt `goalkeeper_highlights_debug_v0.13.31.zip`.

## 0.13.30
- Credit-effizienter Boundary-Release nur für den ersten chronologischen Block 1–7 mit unveränderter Event-/Threshold-/Recovery-Logik.
- `raw-0005` (`catch_or_control`) erhält für kompakte isolierte Cores eine asymmetrische Context-Verschiebung (ca. `+2s` Start, `+2s` Ende), ohne Action-Cut und ohne globale Category-Defaults zu ändern.
- `raw-0020` (`keeper_clearance`) wird bei kurzer, isolierter Aktion ohne echte Continuation auf konservativen Safety-Tail begrenzt (ca. 3–4s nach `action_end`).
- Bereits korrekte Regressionen bleiben stabil (`raw-0001`, `raw-0004` rejected, `raw-0006`, `raw-0012`, `raw-0015`); keine Candidate-ID-/Timestamp-Hardcodings, keine neuen Merges.
- Neue/aktualisierte Boundary-Regressionstests für Catch-Rebalance, isolierte Clearance-Tail-Kappung, Continuation-Ausnahme und Rejected-Stabilität.
- Boundary-Defaults in `config/default.yaml` und `src/goalkeeper_highlights/default.yaml` synchron erweitert; Debug-Archivname auf `goalkeeper_highlights_debug_v0.13.30.zip` angehoben.

## 0.13.29
- Credit-effiziente Boundary-Korrektur nur für den ersten chronologischen Block (finale Clips 1–7 inkl. rejected) mit unveränderter Event-/Threshold-/Recovery-Grundlogik.
- Neuer allgemeiner Core-Ansatz in der finalen Clip-Planung: schwache akzeptierte Folgephasen können absorbiert werden, ohne den starken Action-Core unnötig auf volle 45s aufzublähen.
- Catch/Control-Boundaries verfeinert: isolierte Dynamic-Idle-Fälle werden auf einen kurzen Activity-Tail begrenzt; lange gemergte Dynamic-Idle-Phasen erhalten eine konservative Core-Kappung.
- Für lange gemergte `catch_or_control`-Phasen mit `controlled_release` wird ein trailing-core Zuschnitt verwendet, damit relevanter später Aktionsanteil erhalten bleibt und irrelevanter früher Kontext reduziert wird.
- `analyze` unterstützt jetzt optional `--duration`, um kurze reale Validierungsläufe (z.B. 0–625s) ohne Änderung des Default-Verhaltens (volle Analyse) auszuführen.
- Default-Konfiguration in `config/default.yaml` und `src/goalkeeper_highlights/default.yaml` synchron um die neuen Boundary-Core-Parameter erweitert.
- Relevante Regressionen ergänzt/aktualisiert (Boundary-Phase-Merge + Analyze-CLI-Duration); Debug-Archivname angehoben auf `goalkeeper_highlights_debug_v0.13.29.zip`.

## 0.13.28
- Benchmark-Reproduzierbarkeit verbessert: Benchmark-Läufe erzwingen nun standardmäßig eine nicht-interaktive Keeper-Auswahl (`runtime.benchmark_force_noninteractive_keeper_selection=true`), damit manuelle Klick-Wartezeit Performance-Messungen nicht verfälscht.
- Analyse-Timing bereinigt: Interaktive Keeper-Wartezeit wird separat erfasst (`interactive_wait_seconds`) und aus `analysis_seconds`/`realtime_factor` herausgerechnet.
- Kompakte Benchmark-Metadaten erweitert um `keeper_selection_mode` und `keeper_selection_timed` für reproduzierbare A/B-Dokumentation.
- Isoliertes 60s-Screening auf Produktionspfad durchgeführt (`start=0`, `duration=60`, `frame_stride=2`, OpenCV+Prefetch, FP32, Packed, bestehende `image_size`): `analysis_seconds=43.879`, `processed_fps=17.115`.
- Hotspot-Befund: dominanter verbleibender Block bleibt `model_track_wall_ms`; Input-Handling-nahe Anteile (`boxes_from_result_ms`, `yolo_preprocess_ms`) liefern in diesem Stand keinen einfachen, lokal umsetzbaren >=5%-End-to-End-Hebel.
- Entscheidung 0.13.28: keine zusätzliche Performance-Optimierung als neuer Default; fachliche Logik (Thresholds/Tracking/Event/Candidate/Boundary/Recovery) unverändert.

## 0.13.27
- Low-Hanging-Fruit Performance Sweep auf dem bestehenden Produktionspfad (PyTorch FP32 + Packed + OpenCV-Prefetch + optimierter Track-Pfad), ohne Änderungen an Event-/Candidate-/Boundary-/Recovery-/Threshold-Logik.
- Neue schlanke Benchmark-Schalter für gezielte A/B-Läufe: `--tf32/--no-tf32`, `--cudnn-benchmark/--no-cudnn-benchmark`, `--imgsz`.
- 60s-Screening (`start=0`, `duration=60`, `frame_stride=2`): `tf32` `+7.40%`, `cudnn_benchmark` `-7.92%` (verworfen), `imgsz=576` `+34.91%`, `imgsz=512` `+38.48%`.
- 120s-Bestätigung (`start=0`, `duration=120`): Baseline `68.55s`/`21.90 FPS`; `tf32` `66.28s`/`22.64 FPS` (`+3.31%`, unter Default-Schwelle); `imgsz=576` und `imgsz=512` liefern Candidate-Abweichungen und wurden trotz Speedup verworfen.
- Teil22-Fachvalidierung (`FCWittlinen-SFETeil22-Tonasync.mp4`, `start=540`, `duration=220`) für `tf32`: Baseline `4/3/1`, `tf32` `4/3/1` (candidates/accepted/rejected), Keeper `Keeper #1` identisch.
- Entscheidung 0.13.27: Kein neuer Default. PyTorch-FP32-Produktionspfad und bestehende `image_size` bleiben unverändert; TF32 bleibt optionaler Benchmark-/Runtime-Schalter.

## 0.13.26
- Isolierter Backend-Research-Release für YOLO-Inference (`yolo.backend`: `pytorch|tensorrt|onnx`) bei unveränderter Event-/Candidate-/Boundary-/Recovery-/Threshold-Logik.
- Neue Backend-Diagnostik in Benchmark/Reports: `requested_backend`, `effective_backend`, `backend_fallback_reason`, `model_format`, `engine_cached`, `engine_build_seconds`, `backend_load_seconds`, `backend_warmup_seconds`.
- Optionaler TensorRT-Pfad über offiziellen Ultralytics-Export (`format="engine"`) mit Engine-Cache und sauberem PyTorch-Fallback bei Nichtverfügbarkeit.
- Optionale Installation auf Referenzsystem (ohne Kern-Dependency-Wechsel): `tensorrt-cu12==10.13.3.9`, `tensorrt_cu12_bindings==10.13.3.9`, `tensorrt_cu12_libs==10.13.3.9`, transitive Runtime `nvidia-cuda-runtime-cu12==12.9.79`.
- Reale A/B-Serie (120s, `frame_stride=2`, OpenCV+Prefetch, FP32): PyTorch `run1=75.688s`/`run2=69.549s`; TensorRT (effektiv) `run1=215.567s` (mit Engine-Build), `run2=69.135s` (Cache-Reuse).
- Gemessener Fachstatus im Referenzausschnitt: identische Kernwerte `processed_frames=1501`, `candidates=2`, `accepted=1`, `rejected=1`, Keeper `Keeper #1`; jedoch Abweichung bei `merged` (`PyTorch=0`, `TensorRT=1`) im gemessenen Stand.
- Entscheidung für 0.13.26: Kein Backend-Default-Wechsel; PyTorch bleibt Standard, TensorRT bleibt optionaler Research-Pfad mit explizitem Fallback.

## 0.13.25
- Isolierter Performance-Release mit Fokus auf den in 0.13.24 identifizierten Ultralytics-Hotspot `track_callback_ms` (insbesondere `track_predictor_pre_ms`) bei unveränderter Fachlogik.
- Profiling erweitert um feingranulare Callback-/Preparation-Unterstufen: `track_callback_dispatch_ms`, `track_callback_predict_start_ms`, `track_callback_batch_start_ms`, `track_callback_postprocess_end_ms`, `track_callback_batch_end_ms`, `track_callback_predict_end_ms`, `track_callback_other_ms`, `track_pre_source_setup_ms`, `track_pre_batch_prepare_ms`, `track_pre_other_ms`.
- Reales 4x-A/B auf `C:\videorohdaten\158_0726\FCWittlinge-SFETeil1.MP4` (`start=0`, `duration=120`, `frame_stride=2`, `decoder=opencv`, `decoder_execution_mode=prefetch`, `precision=FP32`, `boxes_from_result_mode=packed`, `track_path=legacy|optimized`).
- Medianvergleich: Legacy `analysis_seconds=92.075`, `FPS=16.3025`, `model_track_wall_ms=52.53`, `track_overhead_ms=22.338`; Optimized `analysis_seconds=90.4295`, `FPS=16.599`, `model_track_wall_ms=51.384`, `track_overhead_ms=21.6965`.
- Ergebnis: kleiner, reproduzierbarer Gewinn für Optimized (`analysis_seconds +1.79%`, `model_track_wall_ms +2.18%`, `track_overhead_ms +2.87%`) bei fachlicher Äquivalenz (`processed_frames=1501`, `candidates=2`, `accepted=1`, `rejected=1`, `merged=0`, `keeper=Keeper #1`).
- Root-Cause-Befund: `track_predictor_pre_ms` dominiert den Callback-Block weiterhin, vor allem über `track_callback_predict_start_ms`; keine Änderungen an Event-/Candidate-/Recovery-/Boundary-Logik oder fachlichen Thresholds.
- FP32 bleibt Standard, FP16 bleibt verworfen, Decoder-Prefetch bleibt Default, Packed-Result-Conversion bleibt aktiv.

## 0.13.24
- Isolierter Performance-Release zur tieferen Quantifizierung des Ultralytics/`model.track()`-Framework-Overheads bei unveränderter Fachlogik.
- Track-Overhead-Profiling um feinere Substages erweitert: `track_callback_ms`, `track_predictor_pre_ms`, `track_predictor_post_ms`, `track_tracker_update_ms`, `track_result_build_ms`, `track_result_wrap_ms`, `track_ultralytics_misc_ms` plus Restfeld `track_framework_other_ms`.
- Reales 4x-A/B auf `C:\videorohdaten\158_0726\FCWittlinge-SFETeil1.MP4` (`start=0`, `duration=120`, `frame_stride=2`, `decoder=opencv`, `decoder_execution_mode=prefetch`, `precision=FP32`, `boxes_from_result_mode=packed`, `track_path=legacy|optimized`).
- Medianvergleich: Legacy `analysis_seconds=96.6955`, `FPS=15.5535`, `model_track_wall_ms=54.0835`; Optimized `analysis_seconds=90.011`, `FPS=16.703`, `model_track_wall_ms=51.0025`.
- Ergebnis: messbare Verbesserungen zugunsten Optimized (`analysis_seconds` `+6.91%`, `model_track_wall_ms` `+5.70%`, `track_overhead_ms` `+7.94%`) bei fachlicher Äquivalenz der Benchmark-Kernresultate.
- Primärer Framework-Teilblock bleibt `track_callback_ms` (insbesondere `track_predictor_pre_ms`); `track_tracker_update_ms` und `track_result_*` waren in den gemessenen Läufen nicht separat >0 messbar.
- Decoder-Prefetch aus 0.13.23 bleibt Default, FP32 bleibt Standard, FP16 bleibt verworfen; keine Änderungen an Event-/Candidate-/Recovery-/Boundary-Logik oder fachlichen Thresholds.

## 0.13.23
- Isolierter Performance-Release für asynchronen OpenCV-Decoder-Prefetch (FP32-only, keine Änderung an Event-/Candidate-/Boundary-/Recovery-Logik).
- Neuer Decoder-Modus `runtime.decoder_execution_mode` mit `legacy`/`prefetch` und bounded Queue (`runtime.decoder_prefetch_queue_size`, Default `4`).
- Klare Prefetch-Semantik für Source-Ende, Global-Ende und Decoder-Exceptions; kontrollierte Fehlerpropagation und sauberer Thread-/Decoder-Shutdown.
- Profiling um Decoder-Prefetch-Metriken erweitert: `decoder_read_ms`, `decoder_queue_wait_ms`, `consumer_queue_wait_ms`, `decoder_prefetch_frames`, `decoder_queue_max_depth`.
- Reales 4x-A/B auf `C:\videorohdaten\158_0726\FCWittlinge-SFETeil1.MP4` (`start=0`, `duration=120`, `frame_stride=2`, `decoder=opencv`, `precision=FP32`, `packed`): Median Legacy `analysis_seconds=106.6535`, `FPS=14.0745`; Median Prefetch `analysis_seconds=95.1685`, `FPS=15.772`.
- Ergebnis: fachlich äquivalent im Benchmarkvergleich (identische Frame-/Candidate-/Keeper-Kernwerte), mit messbarem End-to-End-Gewinn; OpenCV-Prefetch wird als Runtime-Default aktiviert.
- FP32 bleibt Standardpräzision; FP16 bleibt gemäß 0.13.21 verworfen; persistenter Predictor-Pfad aus 0.13.22 bleibt nicht Performance-Default.

## 0.13.22
- Fokus-Release zur Untersuchung und Optimierung des `model.track()`-Framework-Overheads (FP32-only, kein FP16-Einsatz in diesem Release).
- Neuer umschaltbarer Trackpfad für reproduzierbare A/B-Messungen: `runtime.track_execution_mode` bzw. CLI `benchmark --track-path {legacy,optimized}`.
- Track-Overhead-Profiling um Unterstufen erweitert: `track_predictor_setup_ms`, `track_tracker_update_ms`, `track_result_build_ms`, `track_callbacks_ms`, `track_framework_other_ms`.
- Persistenter Predictor-/Tracker-Aufrufpfad für wiederholte Frame-Inferenz eingeführt und gegen den Legacy-Pfad A/B-validiert, bei Beibehaltung der Multi-Source-Reset-Semantik.
- Ergebnis der 0.13.22-A/B-Messung: kein belastbarer Performancegewinn gegenüber Legacy, daher keine Umstellung auf einen neuen Performance-Default.
- Benchmark-/Regressionstests für Trackpfad-Auswahl und Runtime-Konfiguration ergänzt; vollständige Testsuite bleibt grün.
- Keine Änderungen an Event-/Candidate-/Boundary-Logik oder fachlichen Thresholds.

## 0.13.21
- Gezielter FP32-vs-FP16 A/B-Release für YOLO-Inference auf CUDA ohne zusätzliche Pipeline-Optimierungen.
- FP16 nur noch als kontrollierter Runtime-Zustand mit CUDA-Guard (`requested_fp16`, `effective_fp16`, `fp16_fallback_reason`) ausgewiesen.
- `model.track(..., half=...)` wird ausschließlich bei effektiv aktivem FP16 gesetzt; CPU-/CUDA-Fallback bleibt crashfrei.
- Benchmark-/Profiling-Metadaten um Precision-Diagnostik und erweiterte Vergleichskennzahlen ergänzt.
- Default-Konfiguration (`config/default.yaml` und `src/goalkeeper_highlights/default.yaml`) um explizites `yolo.half: false` synchronisiert.
- Keine Änderungen an Event-/Candidate-/Boundary-Logik oder zugehörigen Thresholds.

## 0.13.20
- Performance-Release mit detailliertem Stage-Profiling im Analyse-Loop erweitert.
- Separate Decode-Wall-Time (`decoder_next_ms`) ergänzt, um Decoder-Kosten klar von YOLO/Tracking zu trennen.
- `model.track` Wall-Time und abgeleiteter Track/Framework-Overhead (`track_overhead_ms`) als eigene Messgrößen ergänzt.
- Box-Konvertierung aus Ultralytics-Results auf kompakteren GPU→CPU-Transfer umgestellt, um Synchronisationspunkte zu reduzieren.
- Per-Source-Performance-Statistiken inkl. Loop-Percentiles und Decode-/Track-/Inference-Mittelwerten ergänzt.
- Neue Profiling-Tests für Aggregation, Decode-Trennung, Track-Overhead, Source-Stats und Non-Negative-Timings hinzugefügt.
- Keine fachliche Änderung an Event-/Candidate-/Boundary-Logik.

## 0.13.19
- Behebt einen reproduzierbaren Multi-Source-Lifecycle-Fehler, bei dem spätere Quellen trotz gültiger Szenen keine Raw-Candidates erzeugen konnten.
- Source-Transition explizit stabilisiert: transiente Tracking-/Interaktionszustände werden an Quellenwechseln sauber zurückgesetzt, die semantische Keeper-Identität bleibt erhalten.
- Zeitachsen-Semantik präzisiert: globale Timeline bleibt führend, source-lokale Zeit wird explizit mitgeführt und für Source-Diagnostik verfügbar gemacht.
- Source-Diagnostik um per-Source-Zähler und Reset-Flags erweitert, inkl. Candidate-/Keeper-/Ball-bezogener Kennzahlen.
- Neue Regressionstests für Multi-Source-State-Isolation ergänzt.
- Keine fachlichen Änderungen an Event-/Boundary-/Threshold-Logik aus 0.13.18.
- Debug-Paketversion auf `goalkeeper_highlights_debug_v0.13.19.zip` angehoben.

## 0.13.18
- Feintuning des adaptiven `catch_or_control`-Idle-Tails ohne Änderung der Klassifizierungslogik.
- `catch_control_idle_tail_medium_seconds` von 5.0 auf 6.0 erhöht.
- `catch_control_idle_tail_high_seconds` von 6.0 auf 7.0 erhöht.
- `catch_control_idle_tail_low_seconds` bleibt unverändert bei 3.0.
- Keine Änderungen an Boundary-Prioritäten, Recovery-Continuation-Validation oder anderen bestehenden Mechanismen.
- Bestehende Regressionen der Boundary-Mechanismen bleiben geschützt.

## 0.13.17
- Adaptiver `catch_or_control`-Idle-Tail ersetzt den festen 3s-Tail durch LOW/MEDIUM/HIGH-Klassifizierung auf Basis mehrerer Signale.
- Einstufung kombiniert u.a. `contact_frames`, `possession_duration` und ergänzend `interaction_score`; Keeper-Motion allein bleibt schwache Evidenz (LOW).
- Boundary-Prioritäten bleiben unverändert: `controlled_release` → `recovery_distribution_continuation` → `recovery_window_tail` → `dynamic_idle_tail` → `timeout`.
- Dynamisches Clipende bleibt konservativ begrenzt über `catch_control_max_post_roll_seconds`, globale Dauergrenzen und ursprüngliches geplantes Clipende.
- Neue numerische Diagnostikfelder für Idle-Level, Schwellentreffer und gewählten Tail (`catch_control_idle_level`, `catch_control_*_match`, `catch_control_selected_idle_tail` etc.).
- Default-Konfiguration um adaptive Catch/Control-Schwellen und Tail-Stufen erweitert (synchron in beiden Default-YAMLs).
- Synthetische Regressionstests für LOW/MEDIUM/HIGH, Clip-9-ähnlichen MEDIUM-Fall, Motion-ohne-Ball sowie Prioritäts-/Clamp-Schutz ergänzt.

## 0.13.16
- Strengere Recovery-Continuation-Validierung: schwache Recovery-Kandidaten werden nur noch bei belastbarer Keeper-/Ball-Evidenz absorbiert.
- Keeper-Motion allein verlängert Clips nicht mehr; `interaction_score` und Ball-Dynamik fließen in die Continuation-Entscheidung ein.
- Dynamischer Post-Roll für `catch_or_control`: 11 Sekunden bleiben Maximalwert, bei ausbleibender Folgeaktivität wird früher beendet.
- Priorisierung bleibt erhalten: `controlled_release` → `recovery_distribution_continuation` → `recovery_window_tail` → dynamic idle tail → `timeout`.
- Numerische Diagnostikfelder für Recovery-Continuation und Catch/Control-Idle-Tail ergänzt.
- Neue synthetische Regressionstests für schwache/starke Recovery-Continuation und dynamische Catch/Control-Tails ergänzt.

## 0.13.15
- Konservatives Context-Trimming im finalen Overlap-Dedup ergänzt, wenn die Union nur wegen äußerem Kontext über dem Dauerlimit liegt.
- Action-Fenster bleiben beim finalen Merge vollständig erhalten; nur überschüssiger Pre-/Post-Roll wird reduziert.
- Keine Erhöhung der globalen Clipdauergrenzen; bestehende `max_dynamic_clip_seconds` und Toleranz bleiben maßgeblich.
- Merge-/Recovery-/Boundary-Metadaten bleiben beim finalen Overlap-Merge erhalten.
- Numerische Diagnostik für Original-/effektiven Kontext und getrimmte Dauer (`final_overlap_*`) erweitert.
- Regressionstests für Trimming- und Sicherheitsfälle im finalen Overlap-Dedup ergänzt.

## 0.13.14
- Finaler Overlap-Dedup-Pass nach allen Clip-Boundary-Erweiterungen eingeführt.
- Stark überlappende finale Highlights desselben Keepers werden zu einem Clipfenster konsolidiert.
- Merge-Schutzregeln für Keeper-Identität, Restart-Kontext und maximale Clipdauer ergänzt.
- Merge-/Recovery-/Boundary-Metadaten bleiben beim finalen Zusammenführen erhalten und nachvollziehbar.
- Absorbierte Kandidaten werden nicht doppelt exportiert, bleiben aber diagnostisch sichtbar.
- Neue numerische Diagnostikfelder für finalen Overlap-Check (`final_overlap_*`) ergänzt.
- Synthetische Regressionstests für finales Overlap-Dedup und Sicherheitsfälle ergänzt.

## 0.13.13
- Implementierung eines kontrollierten `recovery_window_tail`-Fallbacks für akzeptierte Recovery-Aktionen mit zu kurzem Timeout-Ende.
- Prioritätskette für Clip-Enden explizit: `controlled_release` → `recovery_distribution_continuation` → `recovery_window_tail` → `timeout`.
- Nutzung vorhandener Recovery-Boundary-Evidenz (`recovery_window_start`/`recovery_window_end`) statt weiterer Candidate-Absorptionslogik als Hauptlösung.
- Begrenzte Verlängerung über `recovery_window_tail_max_extension_seconds` (konservativ, mit Clamping/Blockierung).
- `action_end` bleibt diagnostisch getrennt vom erweiterten `clip_end`; neues `clip_end_reason` ist `recovery_window_tail`.
- Erweiterte numerische Diagnostik (`recovery_tail_*`) und zusätzliche Nachvollziehbarkeit im Candidate-Lifecycle/Debug-Paket.
- Neue synthetische Regressionstests für Recovery-Tail-Fallback; bestehende Regressionen aus 0.13.10/0.13.11/0.13.12 bleiben unverändert erfolgreich.
- Debug-Paketversion auf `goalkeeper_highlights_debug_v0.13.13.zip` angehoben.

## 0.13.12
- Implementierung der Candidate-basierten Recovery-Distribution-Fortsetzung zur Behebung zu kurzer Clips (z.B. Clip 5).
- Ermöglicht die Clip-Verlängerung auch bei unzuverlässig erkannter `possession_duration`, sofern ein nachfolgendes Distribution-Event vorliegt.
- Unterstützung für die Absorption von rejected Distribution-Kandidaten als reine Boundary-Evidenz.
- Neue Konfigurationsparameter (`recovery_distribution_continuation_enabled`, `recovery_distribution_search_seconds` etc.).
- Erweiterte Diagnostik im `score_breakdown` für die Recovery-Distribution-Entscheidung.
- Debug-Paket in `goalkeeper_highlights_debug_v0.13.12.zip` umbenannt.

## 0.13.11
- Verbesserte Erkennung kontrollierter Ballfreigaben (Abschlag aus der Hand, Abwurf, Pass) nach Ballbesitz.
- Clips werden nun bis zum tatsächlichen Release-Zeitpunkt plus Safety-Tail verlängert, um abgeschnittene Highlights zu vermeiden.
- Neue Konfigurationsparameter für die Release-Erkennung (`controlled_release_enabled`, `controlled_release_safety_tail_seconds` etc.).
- Erweiterte Diagnostik im `score_breakdown` für die Release-Entscheidung.
- Sicherstellung der Phase-Merge-Logik und Context-Trimming aus v0.13.10.
- Debug-Paket in `goalkeeper_highlights_debug_v0.13.11.zip` umbenannt.

## 0.13.10
- Improved phase merge logic (v0.13.10): implemented intelligent context trimming (pre-roll/post-roll) to fit combined clips within the duration limit (max 45s + 8% tolerance).
- Added `phase_merge_min_pre_roll_seconds` and `phase_merge_min_post_roll_seconds` configuration parameters (default 2.0s).
- Action windows are always preserved during trimming; only context margins are reduced.
- Extended phase merge diagnostics with numeric values for original/effective rolls, action duration, and trimmed duration.
- Extended merge logic (v0.13.10): automatic merging of events within 2.5s gap or with ball possession continuity.
- Dynamic Clip End: clips now extend until a kick or throw is detected after ball control, reducing abrupt ends.
- Interaction Validator V2: significantly reduced false positives by requiring genuine interaction dynamics (direction change, approach speed, motion) instead of mere proximity.
- Expanded Debug Package: added `interaction_score`, `clip_end_reason`, and detailed merge history (`merged_from`, `merged_reason`) to every candidate.
- Updated HTML Report: now displays merge information, interaction scores, and the reason for each clip end.
- Added regression tests for 0.13.10 merge and interaction logic.
- Debug archive renamed to `goalkeeper_highlights_debug_v0.13.10.zip`.

## 0.13.9

- Reworked goalkeeper bootstrap into deferred, whole-observation evidence collection.
- Recordings that start after a break with an advanced goalkeeper no longer receive the full field-excursion penalty.
- Added restart-context detection, return-to-goal evidence and longer logical-identity gaps.
- Automatic selection can remain pending for up to 240 seconds before interactive fallback.
- Keeper diagnostics now report `start_context`, `initial_keeper_position`, `automatic_selection_deferred` and `selection_confirmed_at`.
- Debug archive/version metadata updated to 0.13.10.
- Restored the `source_selection` API used by `--only-last-source`.

## 0.13.8

- Reworked automatic goalkeeper selection around multi-stage behavioural evidence instead of a single-track startup score.
- Aggregates fragmented ByteTrack IDs into logical keeper candidates using shirt appearance and temporal continuity.
- Added central goal-axis, isolation, depth-stability and horizontal-patrol signals plus a field-excursion penalty.
- Extended the bootstrap observation window to 60 seconds and records the complete ranking history and explicit fallback reason.
- Added stable candidate ancestry and `candidate_pipeline_trace.json` for raw, recovery, validation, merge, routing and final decisions.
- Added `extended_recovery_analysis.json` to show whether each suspicious uncovered window became a recovery candidate.
- Forces `OPENCV_FFMPEG_READ_ATTEMPTS=65536` before OpenCV import; `GOALKEEPER_OPENCV_READ_ATTEMPTS` can override it.
- Debug archive is now `goalkeeper_highlights_debug_v0.13.8.zip` and still contains no video files.

## 0.13.7

- Reworked goalkeeper bootstrap with an adaptive 15-45 second observation window, repeated ranking, top-candidate output and minimum winner margin.
- Stabilized logical goalkeeper identity across ByteTrack ID changes.
- Added recovery candidates from strong uncovered diagnostic activity windows.
- Added full candidate lifecycle, keeper identity timeline, re-identification events and ball detection gaps to the video-free debug package.
- Heuristic HIGH/MEDIUM/LOW routing is now recorded even when Qwen is disabled.
- Debug archive renamed to `goalkeeper_highlights_debug_v0.13.7.zip`.

# Changelog

## 0.13.6 - Missed-save diagnostics

- Focuses the next optimization cycle on goalkeeper saves that were not detected.
- Creates `goalkeeper_highlights_debug_v0.13.6.zip` automatically after every completed analysis.
- The debug archive contains all candidate decisions, effective configuration, performance data, raw SQLite analysis data and uncovered suspicious timeline windows, but no video files.
- Adds a complete per-candidate decision path including routing, Qwen passes, recovery status, scores and rejection reasons.
- Adds a diagnostic scan for ball/keeper activity that was not covered by any final candidate.
- Sets `OPENCV_FFMPEG_READ_ATTEMPTS=65536` before OpenCV initialization.

# 0.13.5

Verified audit and stabilization release.

- Audited the implemented 0.13.0-0.13.3 feature set against code and regression tests.
- Confirmed action-aware boundaries, source clamping, interaction validation, generic recovery, OpenCV decoder recovery, HIGH/MEDIUM/LOW routing, and the controlled second Qwen pass.
- Added `--only-last-source` for targeted analysis of the naturally sorted final file in a directory.
- Added a separate default output directory for last-source analyses to protect full-match results.
- Added CLI and source-selection regression tests.
- Added `FEATURE_AUDIT_0.13.5.md` with the verification matrix and remaining runtime-validation risks.

# 0.13.4

Maintenance and quality release based on the reviewed 0.13.3 routing implementation.

- Corrected routing statistics so first-pass Qwen calls count only actual model invocations.
- Added separate counters for directly accepted HIGH candidates and early-rejected LOW candidates.
- Added measured runtimes for heuristic scoring, first-pass Qwen, and second-pass Qwen processing.
- Added explicit counters for second-pass calls and highlights rescued by the second pass.
- Added per-candidate diagnostics for first-pass calls, second-pass calls, rescue status, confidence, and runtime.
- Refactored the retry decision into a separate, testable path with loop prevention.
- Extended automated test coverage for routing, uncertain responses, malformed Qwen output, recovery candidates, and performance counters.
- Updated version metadata and documentation to distinguish this maintenance release from the original 0.13.3 implementation.
- Kept the detection pipeline, clip-boundary logic, recovery algorithms, and HIGH/MEDIUM/LOW score thresholds unchanged.
- Kept directory analysis unchanged; selecting only the final source file is not part of this release.

# 0.13.3

- Corrected routing statistics so first-pass calls count only actual Qwen invocations.
- Added separate counters for direct HIGH acceptance, early LOW rejection, second-pass calls, and second-pass rescues.
- Added measured heuristic, first-pass Qwen, and second-pass Qwen runtimes.
- Added explicit retry decision handling for uncertain, recovery, short-action, and malformed-response cases with loop prevention.
- Kept directory analysis unchanged; source-file selection is not part of the 0.13.3 routing release.
- Added heuristic candidate pre-filtering with HIGH, MEDIUM, and LOW routing categories to optimize analysis speed.
- HIGH-scoring candidates with strong dynamic features are directly accepted without Qwen analysis.
- LOW-scoring candidates with weak or static features are early-rejected, saving Qwen processing time.
- Implemented a second Qwen pass for MEDIUM or uncertain candidates, using expanded temporal context and more representative frames.
- Added detailed performance statistics for routing decisions, saved Qwen calls, and retry effectiveness.
- All routing thresholds and retry parameters are fully configurable in `default.yaml`.
- Preserved all existing clip boundary and event engine logic from 0.13.2.

# 0.13.2

- Added a constrained rescue rule for classic goalkeeper actions that narrowly miss the category threshold despite reliable dynamic keeper/ball contact.
- Reworked the missed-action recovery pass to require visible ball, approach, or goalkeeper motion, reducing false positives from static overlaps.
- Added a high-confidence single-frame recovery path for very fast saves that appear in only one analyzed frame.
- Recovery masking now ignores rejected candidates so a false rejected event cannot hide a genuine nearby save.
- Increased context before catch-to-distribution scenes so clips no longer begin only at the end of the catch.
- Extended distribution and goal-kick tails to retain the actual execution and immediate continuation.
- Prevented unrelated distributions and clearances from being chained into one clip solely because they occur close together.
- Added regression tests for classic-action rescue, static-overlap rejection, and isolated goal-kick boundaries.

# 0.13.1

- Added a generic, full-timeline recovery pass for missed goalkeeper actions; no filenames or fixed timestamps are hard-coded.
- Extended catch/save clips so the approach and the completed action remain visible.
- Shortened the lead-in for isolated distributions while retaining a longer completion tail.
- Strengthened false-positive rejection for static long contacts and irrelevant restarts in the central field.
- Increased OpenCV/FFmpeg packet-read attempts to 65536 and added automatic decoder reopen/retry.
- Suppressed OpenCV warning noise in the normal progress display and summarize decoder recoveries at the end.

# 0.13.0

- Replaces fixed trigger-centred clip windows with action-aware boundaries from the temporal event engine.
- Stores the observed action start and action end for every candidate and includes the boundary reason in JSON/CSV reports.
- Adds category-specific context margins: saves and catches keep more useful lead-in and tail, while distributions start later and end sooner.
- Chains a later goalkeeper interaction only when it belongs to the same phase of play, preserving sequences such as distribution, turnover, shot and catch.
- Treats source-file changes as hard clip boundaries by default, preventing footage from the next half leaking into the preceding clip. Set `clips.allow_cross_source_clips: true` only for genuinely seamless camera segments.
- Adds interaction validation that rejects implausibly long static ball/keeper overlaps, targeting false positives caused by a bad ball track.
- Adds a conservative single-frame save recovery path for fast shots that are visible for only one sampled frame.
- Keeps rejected review clips enabled by default and preserves the virtual multi-file timeline introduced in 0.12.
- Updates README, AGENTS, roadmap and regression tests.

# 0.13.0

- Fixed directory ordering when one camera filename has a slightly different or misspelled text prefix.
- Recording sequence is now determined primarily by the final numeric filename block.
- Added a regression test for the exact `Teil1`, `Teil21`, `Teil22-Tonasync` case with inconsistent prefixes.
- Kept the virtual timeline and visible source-order check from 0.12.x.

# 0.12.1

- Fixed directory source ordering defensively before probing and decoding.
- Print the exact source order before analysis in normal and verbose modes.
- Added regression tests for the real FCWittlingen filenames and mixed-case extensions.
- No temporary concatenated source video is created.

# 0.12.0

- Replaced the temporary concatenated source MP4 with a virtual multi-file timeline.
- Fixed deterministic natural sorting for numbered camera files and mixed-case extensions.
- Added global-to-local timestamp mapping for detection, Qwen frame extraction and clip generation.
- Added frame-accurate clips that can cross file boundaries.
- Added source/timeline progress phases in quiet console mode.
- Kept source order and offsets in `source_manifest.json`.

# Changelog

## 0.10.4

- Expanded the final terminal summary into clearly separated Video, Result, Goalkeeper, Performance, FFmpeg, Created and Output sections.
- Added raw candidate, accepted, rejected and merged-candidate counts.
- Added stabilized goalkeeper confidence and re-identification count.
- Added effective realtime factor based on source duration and analysis time.
- Added the source video name to the summary.
- Kept the quiet single-line progress UI and `--verbose` developer output unchanged.

## 0.10.3

- Replaced the raw tqdm display with a clean single-line terminal progress UI.
- Removed cryptic counters such as `29/1000`, per-mille units and percentage-per-second output.
- The default display now shows phase, percentage, processed video minutes, ETA, candidate count and realtime factor.
- Added dedicated phases for analysis, candidate selection, clip creation and final video concatenation.
- Added a structured final summary with timings, encoder, clip mode, parallel jobs and created artifacts.
- Detailed detector, profiler, ByteTrack and FFmpeg output remains available only with `--verbose`.

## 0.10.2

- Category-specific clip windows: catches start earlier, distributions end sooner.
- Quiet console mode is now the default with a single progress bar and final summary.
- Added `--verbose` for detailed detector, profiler and FFmpeg output.
- FFmpeg output is captured in quiet mode so warnings no longer disrupt progress display.

## 0.9.3 - 2026-07-28

- Increased the accepted-highlight safety tail from four to eight seconds.
- Increased the final tail after chained goalkeeper actions from four to eight seconds.
- Raised the dynamic clip safety cap from 35 to 40 seconds.
- Keeps the goalkeeper's pass after a catch and several seconds of the resulting play in the highlight.
- Rejected diagnostic clips remain unchanged.

## 0.9.2

- Added dynamic clip endings for accepted highlights.
- Adds a four-second safety tail so a clip does not end exactly on a catch or follow-up action.
- Chains accepted goalkeeper events from the same phase of play when they occur within 15 seconds.
- Keeps at least four seconds after a chained final goalkeeper action.
- Caps dynamically extended clips at 35 seconds.
- Added tests for extension, chaining and maximum-duration protection.

## 0.9.1 - 2026-07-28

- Fixed category-specific acceptance being overwritten by the global event threshold after candidate merging.
- Distribution and keeper-clearance events now remain accepted when their event score meets their own category threshold.
- Candidate merging now preserves acceptance status, threshold, rejection reason and score breakdown of the stronger event.

## 0.9.0 - 2026-07-27

### Added
- Confirmed keeper-contact safety rule for calm distributions and clearances.
- New `keeper_clearance` event category.
- Automatic rejected clip and JSON export by default.
- `--no-export-rejected` opt-out.
- `--clip-mode accurate|fast`, `--encoder`, and `--parallel-jobs`.
- Automatic NVENC detection with `libx264` fallback.
- Parallel FFmpeg clip generation.
- FFmpeg performance data in the HTML report and `analysis/performance.json`.
- Playback of rejected clips directly in the HTML report.

### Changed
- Moved `-ss` before `-i` for fast input seeking.
- Final clip concatenation uses stream copy with a re-encode fallback.
- Reduced thresholds for `distribution` and `keeper_clearance`.
- Rejected filenames include their event score.

### Fixed
- Genuine goalkeeper actions with multiple confirmed contact frames are no longer rejected solely because approach, departure, or movement scores are weak.
- The two false-negative interactions observed at approximately 24:38 and 37:38 are covered by the new strong-contact logic.

## 0.8.0 - 2026-07-27

- Category-specific event thresholds.
- Possession-duration bonuses.
- Explainable score breakdowns.
- Smarter cooldown handling.
- Analysis reports and stable keeper labels.

## 0.10.0

### Automatic Goalkeeper Detection

- Added an automatic multi-frame goalkeeper bootstrap stage for behind-goal videos.
- The first configurable seconds are scored using shirt-colour uniqueness, apparent camera proximity, goal-area occupancy, movement pattern, ball contacts, and track persistence.
- Interactive selection is now a fallback only when the automatic result is inconclusive.
- Separated the stable domain identity `Keeper #1` from temporary ByteTrack IDs.
- Re-identification messages and reports consistently use `Keeper #1` while retaining ByteTrack IDs for diagnostics.
- Added `analysis/goalkeeper_detection.html` and `analysis/goalkeeper_detection.json` explaining why a track was selected.
- Added goalkeeper-detection details to the main HTML report.
- Kept the 0.9.3 dynamic clip ending unchanged; the validated 23-second Clip 9 behavior remains intact.

## 0.10.1

- Re-identification messages are quiet by default; the console now prints one stabilization message and a compact final summary.
- Keeper confidence is stabilized after 30 seconds using the median of recent tracking matches and written to the goalkeeper detection report.
- The goalkeeper detection report now shows weighted score contributions for shirt uniqueness, camera proximity, goal-area presence, movement pattern and ball contact.
- Single-action clips use a shorter four-second idle tail. Chained goalkeeper phases retain the longer eight-second final tail so complete sequences remain intact.

## 0.12.0

- `analyze` accepts either one video file or a directory containing sequential video files.
- Directory scans are deliberately non-recursive and support MP4, MOV, MKV, M4V and AVI.
- Video files use natural filename ordering (`MVI_2` before `MVI_10`).
- Sequential camera segments are joined losslessly into one internal timeline before detection.
- Keeper identity, event timestamps and cross-file situations remain continuous across file boundaries.
- Added `source_manifest.json` with source filenames, durations and global offsets.
- Directory results use `<directory>_goalkeeper_highlights` as the output folder.
- The final terminal summary shows the number of source files.

### v0.16.7 (diagnostic preparation)
- Add raw and qualified ball counts/confidence plus per-candidate ball distances to focused keeper-identity traces. This does not alter event acceptance or re-identification.

### v0.16.8 (bounded ball observation recovery)
- Recover at most one missing ball frame from two recent, unambiguous, real detections.
- Never use recovered balls to authorize provisional keeper identities or as future interpolation anchors.
- Reset recovery history across source boundaries and report recovered frames.
- No global keeper Re-ID threshold changes; existing diving-save guard retained.

### v0.16.9 (synthetic ball isolation)
- Prevent recovered ball observations from triggering or extending event-engine contacts and candidate merges.
- Restrict provisional identity confirmation and keeper bootstrap to genuine ball detections.
- Preserve bounded recovery for visualization and diagnostic traces only; report this provenance explicitly.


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

## 0.16.42 — P0: football-first diagnostic quality matrix

- Add nine selectable comparison variants with native video, dense source-local sampling, higher spatial resolution, keeper detail plus full field, evidence-focused prompt/validation, combined inputs and strict same-checkpoint BF16.
- Report actual input grids, visual tokens, source frame timing, paired hashes, per-selection counts, GPU-memory peaks and explicit partial/load/inference failures. Release model resources between precisions.
- Preserve the baseline and read-only review contract; no detection, accepted/rejected decisions, clips or production model changes. Real CUDA/video recognition quality still requires validation.

## 0.16.43 — P0: mathematical goalkeeper action review

- Add independent offline `math-review`: frozen original heuristic acceptance/category, original short-gap trajectory baseline, improved motion-continuity/actor-aware control and release hypotheses, and matching previous football-review Qwen proposals in one report.
- Link short missing-detection fragments by two-sided velocity, size and competing-hypothesis checks; preserve actual observed evidence and gap duration. Require observed approach/controlled motion/release instead of proximity alone. Keep separate field-player direction changes and distinguish abstention from reliable distant-ball evidence.
- Optional full cached timeline scan and selected-window high-resolution ball redetection, without Qwen, full YOLO person retracking or clip exports. Source boundaries and unchanged production settings remain mandatory. No-contact goals and corners are not evaluated by the new math review.

## 0.16.44 – Global ball trajectory diagnostics

- Add Viterbi-style decoding with two Kalman motion modes, background
  translation compensation, shoe/static rejection and ambiguity checks.
- Track possible control through short occlusions and expose original-only
  proposals, phase history and Qwen comparisons separately.
- Cache complete native measurements by source, model and frame schedule.
  Add optional annotated MP4 diagnostics and explicit cache refresh.

## 0.16.45 – Four football categories

- Establish A/B/C/D as permanent product requirements in AGENTS.md.
- Add per-source interactive pitch calibration, full cached source scans,
  background, player-lock and perspective filters with separate restart evidence.
- Add multi-label action proposals, category-specific context, heuristic
  preservation, optional FFmpeg review clips, diagnostic overlays and
  comparisons across the entire original snapshot. Production export unchanged.

## 0.16.46 – Wide-angle calibration

- Fit curved goal and field boundaries from visible line samples. Share
  geometry between the tinted preview, diagnostics, depth and woodwork checks.
- Allow skipped side markers and retain support for 0.16.45 profiles.

## 0.16.47 – Calibration feedback

- Keep accepted areas visible during corrections. Show live line previews,
  distinguish the 5.5 m and 16.5 m lines and reject misplaced marks immediately.

## 0.16.48 – Calibration display

- Fit the image to the Windows work area and move prompts, errors and shortcuts
  onto a dark panel below the video. Preserve normalized calibration coordinates.

## 0.16.49 – Temporal football review

- Connect short direction-consistent fragments and detect reception, control
  and release. Separate lateral delivery, possible clearance and later catch.
- Reject partial torso locks in mixed tracks. Add per-category diagnostics
  for cached and enhanced windows without changing Qwen or production export.

## 0.16.50 – Optional action review

- Recheck heuristic picks and live play, assess keeper releases and set pieces,
  and infer possible corners from wide entries into crowded areas.
- Split unrelated actions, connect follow-up play and trim overlapping context.
  Keep uncertain clips separate and retain the original plan for comparison.

## 0.16.51 – Recall-first score review

- Add per-frame threat, keeper and situation scores, short-contact evidence,
  additional source-wide search windows, score-based cuts and video diagnostics.
- Remove corner prompts while retaining legacy profiles and comparison plans.

## 0.16.52 – Keeper continuity and actor-aware score review

- Reject abrupt handovers in live tracking and reconcile observed keeper tracks
  independently per source in read-only score review. Show original and effective
  IDs, confidence and reasons in the report and diagnostic videos.
- Protect short redirects and controlled stops without requiring continued play.
  Include observed releases in the score and distinguish field clearances and
  restart setup from independent threats. Keep demoted clips for inspection.

## 0.16.53 – Reactions before score selection

- Scan every source for keeper reactions in crowded areas. Recheck alternative
  measured paths, including high flights, and score a coherent delivery at 90
  independently of contact and historical proposals.
- Keep existing search windows reusable and compare action cores with the
  last compatible completed score review. Report new, missing, retained and
  demoted proposals per source.
