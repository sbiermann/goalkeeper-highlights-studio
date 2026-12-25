# AGENTS.md

## Project goal
Goalkeeper Highlights Studio analyzes football video from a fixed camera behind a goal and creates local goalkeeper highlight clips.

## Permanent selection principles — recall before classification

- Prioritize finding every relevant action by the selected goalkeeper. Accept
  extra review candidates when uncertain. Category confidence, a Qwen verdict
  and historical candidate membership must never be prerequisites for selection.
- Preserve sport-specific technique even after a whistle. An observed
  reception, save or immediate pass needs no subsequent live play. Merely
  checking a stationary ball does not establish a sporting action.
- Separate a field player's clearance from the later restart. A wall or a
  crowd entering the box alone is setup. Look for an executed delivery or
  independent threat. Retain doubtful exclusions in the review output.
- Protect an established keeper against abrupt changes in position and apparent
  size. Reconcile cached identities per source, using observed boxes only.
  Use the same assignment for measurements, scoring and diagnostics. Keep
  original IDs and reasons auditable and the analysis database read-only.
- Every supported touch matters anywhere on the pitch. Weight catching,
  picking up, receiving, clearing and passing highly even beyond the penalty
  area. A direct pass needs no minimum possession time. Keep approach, contact
  and follow-through. Distinguish genuine velocity changes from mere proximity.
- Evaluate keeper reactions across the entire source before applying the clip
  threshold. Crowd and movement can trigger a second search. Require coherent
  measured ball travel for the independent delivery score. Include high flights
  outside the ground polygon. Never infer a touch, whistle or specific restart
  from these cues. Preserve the selected trajectory when checking alternatives.
- Compare review selections using the same source and unpadded action times.
  Surface both missing and demoted proposals. Treat these as review changes,
  not verified misses or improvements in accuracy.
- Evaluate threat, keeper interaction and game situation independently across
  every source. Take the strongest evidence. Increase threat on approach to
  the penalty area, six-yard area and goal. Let threat fall as play moves away
  without cancelling a proven interaction or cutting off its outcome.
- Expect both corner flags off screen. Infer possible corners from the observed
  lateral flight, direction, player concentration and movement. Never require
  corner clicks. Preserve dangerous deliveries even when the restart is unclear.
- Review scores are evidence rankings, never calibrated probabilities. Inspect
  omitted play and extra clips as well as labels. Keep time-aligned diagnostics
  and reuse existing measurements for reproducible comparisons.

## Central product requirement — the four football highlight categories

Every change to detection, review, classification, clip planning and evaluation
must preserve the following four kinds of play at the selected keeper's goal.
They define what belongs in a match highlight video, independent of the model.

- **A – Torverteidigung**: Schüsse aufs Tor, Paraden, Gegentore (auch ohne
  Ballberührung), Pfosten- und Lattentreffer sowie Schüsse neben das Tor.
- **B – Raumverteidigung**: Flanken, Herauslaufen und Winkelverkürzen,
  Abfangen von Pässen und 1-gegen-1-Situationen.
- **C – Spielaufbau**: Abstöße, Abschläge, Abwürfe, Pässe,
  Rückpassverarbeitung und Dribblings. Keep the whole sequence from
  incoming pass through control and release with enough follow-through.
- **D – Standardsituationen**: gegnerische Eckbälle, gefährliche Freistöße
  und Elfmeter. Include setup and outcome, even without keeper contact.

Search all sources for each category independently of contact candidates.
Do not require a touch, proximity or a positive AI vote for an otherwise
supported event. Ordinary play far from the keeper alone is insufficient.
Retain all applicable labels in a connected sequence (e.g. D → B → A).
Do not conflate uncertain tracking with a negative decision, or projected
2D overlap with a proven goal, save or touch. Evaluate coverage and timing
per category on independent games. Never encode a specific game, scene
number, timestamp or reference label as a recognition rule.

## Supported environment
- Windows 11 is the primary platform.
- Python 3.12, NVIDIA CUDA when available, FFmpeg and FFprobe.
- The application must remain usable without cloud services.

## Pipeline
Video -> decoder -> YOLO11 -> ByteTrack -> automatic goalkeeper bootstrap -> keeper re-identification -> temporal event engine -> optional Qwen -> FFmpeg clips -> JSON/CSV/HTML/SQLite reports.

## Keeper identity
Version 0.10 first gathers multi-frame evidence during a configurable bootstrap window. Score candidates using shirt uniqueness, apparent camera proximity/box size, goal-region occupancy, low-movement pattern, ball contacts and track persistence. Do not fall back to a single-frame choice unless automatic confidence is insufficient and interactive selection is disabled.

Use a stable logical label (`Keeper #1`) instead of exposing ByteTrack IDs. Re-identification weights are: shirt-color contrast 45%, goal-region presence 30%, temporal continuity 15%, similarity to the initially selected shirt 10%. Never hardcode one goal side for an entire match. ByteTrack IDs are diagnostic implementation details and must not replace the stable domain identity. Keep `analysis/goalkeeper_detection.html` and JSON output explainable when selection logic changes.

## Event engine
Supported heuristic categories include catches, high claims/crosses, punch clearances, saves/deflections, diving saves, sweeping/one-on-one actions and distribution. Version 0.8 uses category-specific thresholds, possession bonuses and explainable score components.

## Development rules
- Keep Python type annotations and dataclasses.
- Use logging or existing progress output; avoid new ad-hoc print statements.
- Keep configuration defaults in both `config/default.yaml` and packaged `src/goalkeeper_highlights/default.yaml` synchronized.
- Add or update tests for scoring and serialization changes.
- Update README.md, AGENTS.md, ROADMAP.md and CHANGELOG.md for every release.
- Preserve backward compatibility for existing SQLite candidate payloads where practical.

## Console logging and clip tails (0.10.1)

Do not emit one console line per ByteTrack re-identification in normal mode. Aggregate re-identification counts and confidence statistics and expose detailed track switches only behind `keeper.reid_verbose_console`. Keep single-event clips concise with `activity_tail_seconds`; use `final_keeper_contact_tail_seconds` only for genuinely chained phases of play. Preserve the explainable goalkeeper report whenever confidence stabilization or score weights change.

## Console and clip-window rules (0.10.2)

- Default CLI output must stay quiet: one progress bar plus a final summary.
- New diagnostic output belongs behind `--verbose` / `runtime.verbose_console`.
- Never print FFmpeg commands or detector profiling in default mode.
- Clip windows are event-type specific. Preserve longer context before catches and keep standalone distributions short.
- Dynamic chaining may extend clips only when a later goalkeeper event belongs to the same phase of play.


## Terminal UI rules (0.10.4)

- Do not expose library-native progress counters, per-mille units, iteration rates or arbitrary totals such as `29/1000`.
- Normal mode must use one continuously refreshed line per active phase.
- User-facing analysis progress should prefer video time, percentage, ETA, candidate count and realtime factor.
- Start a new visible phase for selection, clip generation and concatenation instead of mixing phase details into one opaque status string.
- Print a structured final summary after the progress line is closed.
- Preserve detailed diagnostics exclusively behind `--verbose`.

## Multi-source timeline (0.12.0)

- `analyze` accepts a single supported video or a directory of sequential videos.
- Directory discovery must stay non-recursive unless a future explicit CLI flag enables recursion.
- Sort source files using natural filename ordering, never plain lexical ordering.
- Ignore generated videos containing `_goalkeeper_highlights` in the stem.
- Build one logical continuous timeline before detection so keeper identity and event timing do not reset per file.
- Keep `source_manifest.json` stable and backward-compatible; it is the mapping between local source timestamps and global match timestamps.
- Source concatenation is lossless stream-copy. Do not silently re-encode a full match; fail clearly when camera segments are incompatible.

## Virtual timeline rules

- Directory sources are ordered with `sources.natural_sort_key`; never rely on filesystem iteration order.
- Do not create a concatenated source video. Detection must use `VirtualTimelineDecoder`.
- Candidate timestamps are global; classification and clip extraction must map them through `SourceManifest.locate`.
- A clip may cross source boundaries and must be assembled from frame-accurate source segments.
- Keep `source_manifest.json` as the reproducibility contract.


## Source ordering invariant (0.13.0)
For multi-file camera input, the final numeric filename block is the primary recording sequence. Do not let spelling differences in filename prefixes override numeric segment order.

## Clip-boundary invariant (0.13.0)

Clip windows must be based on `Candidate.action_start` and `Candidate.action_end`, not only `trigger_time`. Category pre/post values are context margins around observed activity. Do not reintroduce one global fixed window. Source boundaries are hard by default and may only be crossed when `allow_cross_source_clips` is explicitly enabled. Interaction-validation rejections must preserve their reason for reports and rejected review clips.


## Recovery-pass invariant (0.13.1)

Missed-action recovery must operate on generic geometry over the complete virtual timeline. Never add recording-specific filenames or timestamps. Existing candidate windows are a negative mask to avoid duplicate highlights. Decoder recovery must remain transparent in normal mode and observable through summary statistics.

## Version 0.13.4

Maintenance release for corrected routing statistics, explicit Qwen pass accounting, retry diagnostics, and extended routing tests. Detection, clip planning, recovery logic, and routing thresholds remain unchanged from 0.13.3.


## Version 0.13.5
Verified audit/stabilization release with last-source analysis and an explicit feature verification matrix.

## Version 0.13.6 diagnostic contract

The primary optimization target is recall of missed goalkeeper saves. Every successful analysis must create a non-video debug ZIP containing candidate decisions, the SQLite analysis database, effective configuration, reports, profiling information, and uncovered suspicious timeline windows. Do not add hard-coded match timestamps or filenames.


## v0.13.7 invariants
- Keep the logical keeper identity independent from temporary ByteTrack IDs.
- Never hard-code match timestamps or filenames.
- Preserve all candidate lifecycle stages in the video-free debug package.

## Version 0.13.18

- Feintuning des adaptiven `catch_or_control`-Idle-Tails: LOW bleibt 3s, MEDIUM steigt auf 6s, HIGH auf 7s.
- LOW/MEDIUM/HIGH-Klassifizierungslogik bleibt unverändert; keine neuen Heuristiken.
- `catch_control_max_post_roll_seconds` bleibt unverändert bei 11s.
- Boundary-Priorität bleibt unverändert: `controlled_release` → `recovery_distribution_continuation` → `recovery_window_tail` → dynamic idle tail → `timeout`.
- Regressionen der bestehenden Boundary-Mechanismen bleiben geschützt.

## Version 0.13.19

- Multi-Source-State-Isolation ist verpflichtend: Beim Source-Wechsel müssen transiente Tracking-/Interaktionszustände sauber zurückgesetzt werden.
- Globale Timeline bleibt führend; source-lokale Zeit darf nur explizit und konsistent zusätzlich geführt werden.
- Semantische Keeper-Identität (`Keeper #1`) bleibt von source-lokalem Tracker-State getrennt.
- Source-Diagnostik muss pro Quelle Frames, Keeper-/Ball-Frames, Candidate-Zahlen und Reset-Status nachvollziehbar ausgeben.
- Event-/Boundary-/Threshold-Logik aus 0.13.18 bleibt fachlich unverändert.

## Version 0.13.21

- Fokus ist ein isolierter FP32-vs-FP16-A/B-Test für YOLO-Inference auf CUDA; keine weiteren Performance-Refactorings in derselben Version.
- FP16 darf nur effektiv aktiv werden, wenn CUDA verfügbar ist; sonst muss ein sauberer FP32-Fallback mit Diagnosefeldern (`requested_fp16`, `effective_fp16`, `fp16_fallback_reason`) erfolgen.
- `model.track(..., half=True)` nur bei effektivem FP16 setzen; FP32-Pfad unverändert lassen.
- Benchmark-Vergleiche müssen denselben Decoderpfad und denselben Box-Converter-Modus verwenden (Packed vs. Packed).
- Event-, Candidate-, Recovery- und Boundary-Logik inklusive Thresholds bleiben unverändert.

## Version 0.13.22

- Ziel ist die isolierte Untersuchung/Optimierung des innerhalb von `model.track()` gemessenen Track-/Framework-Overheads ohne fachliche Logikänderungen.
- Technische Untersuchung umfasst Legacy-vs-Optimized-Trackpfad, `_TrackRunner`, offiziellen persistenten Predictor-Pfad und `runtime.track_execution_mode` mit `legacy`/`optimized`.
- Zusätzliches Overhead-Profiling umfasst `track_predictor_setup_ms`, `track_tracker_update_ms`, `track_result_build_ms`, `track_callbacks_ms`, `track_framework_other_ms`.
- Reale A/B-Methodik: `C:\videorohdaten\158_0726\FCWittlinge-SFETeil1.MP4`, `start=0`, `duration=120`, `frame_stride=2`, `decoder=opencv`, `precision=FP32`, `boxes_from_result_mode=packed`; vier serielle Läufe (`legacy_run1`, `optimized_run1`, `legacy_run2`, `optimized_run2`).
- Finale Mediane: Legacy `analysis_seconds=133.4865`, `FPS=11.29`, `model_track_wall_ms=65.327`; Optimized `analysis_seconds=133.495`, `FPS=11.2665`, `model_track_wall_ms=66.9565`.
- Legacy→Optimized-Differenz: Analysezeit praktisch unverändert (~`-0.006%`), FPS ~`-0.208%`, `model_track_wall_ms` ~`-2.49%` (also langsamer).
- Fachliche Äquivalenz in den A/B-Läufen bestätigt: identische `candidates`, `accepted`, `rejected`, Keeper-Identität, Candidate-Timings sowie Detection-/Track-ID-Zählwerte.
- Entscheidung: persistenter Predictor-/Optimized-Pfad wird mangels belastbarem Performancevorteil nicht als Performance-Standard erklärt; die Setup-Overhead-Hypothese wurde geprüft, aber nicht als relevanter Hebel bestätigt.
- FP32 bleibt Standard; FP16 wurde bereits in 0.13.21 real getestet und wegen schlechterer Performance verworfen und ist kein 0.13.22-Optimierungsweg.
- Die Packed-Result-Conversion aus 0.13.20 bleibt unverändert bestehen.
- Finaler Teststand: `176 passed`, `0 failed`, `0 skipped`.

## Version 0.13.23

- Ziel ist die isolierte Untersuchung eines asynchronen OpenCV-Decoder-Prefetch ohne Änderungen an Event-/Candidate-/Boundary-/Recovery-/Threshold-Logik.
- Neuer Decoder-Ausführungsmodus `runtime.decoder_execution_mode` mit `legacy`/`prefetch`; konfigurierbare begrenzte Queue über `runtime.decoder_prefetch_queue_size` (Default `4`).
- Prefetch-Architektur: ein Decoder-Producer-Thread liest Frames in eine bounded Queue; Detection/Tracking (`model.track`) verbleibt strikt im Main-Thread (keine parallelen Track-Aufrufe).
- Explizite Decoder-Sentinel-Semantik für `source_end`, `global_end` und `exception`; Exceptions werden kontrolliert an den Main-Thread propagiert, inkl. sauberem Shutdown.
- Prefetch-Profiling ergänzt um `decoder_read_ms`, `decoder_queue_wait_ms`, `consumer_queue_wait_ms`, `decoder_prefetch_frames`, `decoder_queue_max_depth`.
- Reale A/B-Methodik: `C:\videorohdaten\158_0726\FCWittlinge-SFETeil1.MP4`, `start=0`, `duration=120`, `frame_stride=2`, `decoder=opencv`, `precision=FP32`, `boxes_from_result_mode=packed`; vier serielle Läufe (`legacy_run1`, `prefetch_run1`, `legacy_run2`, `prefetch_run2`).
- Mediane: Legacy `analysis_seconds=106.6535`, `FPS=14.0745`, `loop_ms=60.036`, `decoder_next_ms=9.2705`; Prefetch `analysis_seconds=95.1685`, `FPS=15.772`, `loop_ms=61.4725`, `decoder_next_ms=0.1025`.
- Legacy→Prefetch-Differenz: Analysezeit `+10.77%`, FPS `+12.06%`, wahrgenommene Decoder-Wartezeit (`decoder_next_ms`) `+98.89%` verbessert; `model_track_wall_ms` blieb fachlich unbeeinflusst, aber im Median leicht höher (`-2.44%` gegenüber Legacy).
- Fachliche Äquivalenz in den A/B-Läufen bestätigt: identische `processed_frames` (`1501`), `candidates` (`2`), `accepted` (`1`), `rejected` (`1`), `merged` (`0`), Keeper-Identität (`Keeper #1`) sowie keine Unterschiede in den exportierten Candidate-Timing-/Boundary-Feldern.
- FP32 bleibt Standardpräzision, FP16 bleibt gemäß 0.13.21 verworfen; der experimentelle persistente Predictor-Pfad aus 0.13.22 bleibt nicht Performance-Default.
- Ergebnis/Entscheidung: Prefetch wird für den OpenCV-Pfad als neuer Runtime-Default aktiviert (`decoder_execution_mode: prefetch`), da A/B-Medianvorteil klar über Messrauschen liegt und keine fachlichen Abweichungen nachgewiesen wurden.
- Finaler Teststand: `180 passed`, `0 failed`, `0 skipped`.

## Version 0.13.24

- Ziel ist die isolierte, feinere Untersuchung des verbleibenden Ultralytics/`model.track()`-Framework-Overheads bei unveränderter Fachlogik.
- Decoder-Prefetch aus 0.13.23 bleibt unverändert Default (`runtime.decoder_execution_mode: prefetch`), FP32 bleibt Standard, FP16 bleibt verworfen.
- Track-Framework-Profiling wurde auf folgende Unterstufen erweitert: `track_callback_ms`, `track_predictor_pre_ms`, `track_predictor_post_ms`, `track_tracker_update_ms`, `track_result_build_ms`, `track_result_wrap_ms`, `track_ultralytics_misc_ms` (plus Restfeld `track_framework_other_ms`).
- Reale 4x-A/B-Methodik: `C:\videorohdaten\158_0726\FCWittlinge-SFETeil1.MP4`, `start=0`, `duration=120`, `frame_stride=2`, `decoder=opencv`, `decoder_execution_mode=prefetch`, `precision=FP32`, `boxes_from_result_mode=packed`, `track_path=legacy|optimized`.
- Finale Mediane: Legacy `analysis_seconds=96.6955`, `FPS=15.5535`, `model_track_wall_ms=54.0835`; Optimized `analysis_seconds=90.011`, `FPS=16.703`, `model_track_wall_ms=51.0025`.
- Legacy→Optimized-Differenz: Analysezeit `+6.91%`, `model_track_wall_ms +5.70%`, `track_overhead_ms +7.94%`; damit messbarer End-to-End-Vorteil bei fachlicher Äquivalenz.
- Primärer Framework-Teilblock bleibt `track_callback_ms` (dominant innerhalb `track_overhead_ms`), insbesondere `track_predictor_pre_ms`; `track_tracker_update_ms`/`track_result_*` waren in den gemessenen Läufen nicht separat >0 messbar.
- Fachliche Äquivalenz in den A/B-Läufen bestätigt: identische `processed_frames` (`1501`), `candidates` (`2`), `accepted` (`1`), `rejected` (`1`), `merged` (`0`), Keeper-Identität (`Keeper #1`) sowie keine Candidate-Timing-/Boundary-Differenzen.
- Entscheidung: Der optimierte Track-Framework-Pfad kann als neuer Runtime-Default für `track_execution_mode` verwendet werden; Event-/Candidate-/Recovery-/Boundary-/Threshold-Logik bleibt unverändert.

## Version 0.13.25

- Ziel ist die isolierte Folgestufe auf Basis 0.13.24: verbleibenden Hotspot innerhalb `track_callback_ms` (insb. `track_predictor_pre_ms`) tiefer messbar machen, ohne fachliche Logikänderungen.
- Decoder-Prefetch aus 0.13.23 bleibt unverändert Default (`runtime.decoder_execution_mode: prefetch`), FP32 bleibt Standard, FP16 bleibt verworfen, Packed-Result-Conversion bleibt aktiv.
- Callback-/Pre-Profiling wurde verfeinert um: `track_callback_dispatch_ms`, `track_callback_predict_start_ms`, `track_callback_batch_start_ms`, `track_callback_postprocess_end_ms`, `track_callback_batch_end_ms`, `track_callback_predict_end_ms`, `track_callback_other_ms`, `track_pre_source_setup_ms`, `track_pre_batch_prepare_ms`, `track_pre_other_ms`.
- Reale 4x-A/B-Methodik: `C:\videorohdaten\158_0726\FCWittlinge-SFETeil1.MP4`, `start=0`, `duration=120`, `frame_stride=2`, `decoder=opencv`, `decoder_execution_mode=prefetch`, `precision=FP32`, `boxes_from_result_mode=packed`; vier serielle Läufe (`legacy_run1`, `optimized_run1`, `legacy_run2`, `optimized_run2`).
- Finale Mediane: Legacy `analysis_seconds=92.075`, `FPS=16.3025`, `model_track_wall_ms=52.53`, `track_overhead_ms=22.338`; Optimized `analysis_seconds=90.4295`, `FPS=16.599`, `model_track_wall_ms=51.384`, `track_overhead_ms=21.6965`.
- Legacy→Optimized-Differenz: Analysezeit `+1.79%`, `model_track_wall_ms +2.18%`, `track_overhead_ms +2.87%` (kleiner, aber stabiler Gewinn über zwei serielle Paare).
- Hotspot-Befund: dominanter Anteil bleibt `track_predictor_pre_ms`, nahezu vollständig in `track_callback_predict_start_ms` (`~17.1 ms/frame`); `track_callback_batch_start_ms` ist vernachlässigbar (`~0.001 ms/frame`).
- Fachliche Äquivalenz in den A/B-Läufen bestätigt: identische `processed_frames` (`1501`), `candidates` (`2`), `accepted` (`1`), `rejected` (`1`), `merged` (`0`), Keeper-Identität (`Keeper #1`) sowie keine Candidate-Timing-/Boundary-Differenzen in den Exporten.
- Entscheidungsstand: kein riskanter semantischer Eingriff in Tracker-/Event-Pfade; 0.13.25 liefert primär tiefere Hotspot-Transparenz plus kleinen reproduzierbaren Performancegewinn innerhalb des etablierten FP32/Prefetch/Packed-Pfads.
- Finaler Teststand: `181 passed`, `0 failed`, `0 skipped`.

## Version 0.13.26

- Ziel war ein isolierter YOLO-Inference-Backend-Vergleich (PyTorch FP32 vs. TensorRT FP32) ohne Änderungen an Event-/Candidate-/Boundary-/Recovery-/Threshold-Logik.
- Basis-Konfiguration für die A/B-Läufe: `decoder=opencv`, `runtime.decoder_execution_mode=prefetch`, `precision=FP32`, `runtime.track_execution_mode=optimized`, `frame_stride=2`.
- Neuer expliziter Backend-Schalter: `yolo.backend` mit `pytorch|tensorrt|onnx`, plus Diagnosefelder `requested_backend`, `effective_backend`, `backend_fallback_reason`.
- TensorRT blieb optional: installiert wurden `tensorrt-cu12==10.13.3.9`, `tensorrt_cu12_bindings==10.13.3.9`, `tensorrt_cu12_libs==10.13.3.9`, transitive Runtime `nvidia-cuda-runtime-cu12==12.9.79`.
- Verifizierte Umgebung: Python `3.12.10`, PyTorch `2.13.0+cu126`, CUDA Runtime `12.6`, cuDNN `91002`, Ultralytics `8.4.109`, OpenCV `5.0.0`, GPU `NVIDIA GeForce RTX 3060 Ti`, Treiber `610.62`.
- TensorRT-Engine-Cache ist aktiv (`models/cache/...engine`) mit Build/Load-Trennung: `engine_build_seconds` und `backend_load_seconds` werden separat erfasst.
- Frühe TensorRT-Tests vor Installation liefen kontrolliert als Fallback (`requested_backend=tensorrt`, `effective_backend=pytorch`), keine falsche TensorRT-Klassifikation.
- Echte TensorRT-FP32-Läufe nach Installation:
  - `tmp_bench_01326_tensorrt_run1`: `analysis_seconds=215.567`, `processed_fps=6.963`, `effective_backend=tensorrt`, `engine_cached=false`, `engine_build_seconds=146.362984`.
  - `tmp_bench_01326_tensorrt_run2`: `analysis_seconds=69.135`, `processed_fps=21.711`, `effective_backend=tensorrt`, `engine_cached=true`, `engine_build_seconds=0.0`.
- PyTorch-FP32-Referenzläufe:
  - `tmp_bench_01326_pytorch_run1`: `analysis_seconds=75.688`, `processed_fps=19.831`.
  - `tmp_bench_01326_pytorch_run2`: `analysis_seconds=69.549`, `processed_fps=21.582`.
- Median auf den vier seriellen Läufen (inkl. TensorRT-Initialbuild in Run1) zeigt keinen belastbaren TensorRT-Gesamtvorteil; ohne Build-Effekt (`run2` gegen `run2`) liegt TensorRT nur nahe am PyTorch-Niveau.
- Fachlicher Hinweis aus den gemessenen Läufen: High-Level-Zähler (`candidates=2`, `accepted=1`, `rejected=1`, Keeper `Keeper #1`) bleiben gleich, aber `merged` weicht in den TensorRT-Läufen (`1`) gegenüber PyTorch (`0`) ab und verhindert aktuell eine vollständige Äquivalenzfreigabe.
- ONNX wurde nicht als Primärpfad bewertet; ONNX-Runtime wurde nur als Ultralytics-Exportabhängigkeit im TensorRT-Exportpfad nachinstalliert.
- Entscheidung 0.13.26: PyTorch bleibt sicherer Default. TensorRT bleibt optionaler Research-Pfad mit Fallback auf PyTorch.

## Version 0.13.29

- Ziel war ein credit-effizienter Boundary-Release ausschließlich für die ersten sieben chronologischen Final-Candidates (inklusive rejected) des v0.13.28-Referenzlaufs.
- Fachfokus: Clip-1/3/4/5-Boundaries korrigieren, Clip 2 explizit rejected belassen, Clip 6/7 als Regression stabil halten.
- Implementierte allgemeine Core-Regel: schwache akzeptierte Folgephasen können in den Vorgänger absorbiert werden, ohne das Clipfenster unnötig bis zum Maximal-Tail aufzublähen.
- Catch/Control-Boundary-Feintuning ergänzt um: isolierten Dynamic-Idle-Core-Tail, konservative Kappung langer gemergter Dynamic-Idle-Phasen sowie trailing-core Zuschnitt für lange gemergte Controlled-Release-Phasen.
- `analyze` akzeptiert optional `--duration` für kurze reale Validierungsläufe; ohne Parameter bleibt das bisherige Default-Verhalten (Vollanalyse) unverändert.
- Neue Boundary-Core-Defaults in `config/default.yaml` und `src/goalkeeper_highlights/default.yaml` synchronisiert; Event-/Candidate-/Recovery-/Threshold-Logik blieb unverändert.
- Debug-Paketname angehoben auf `goalkeeper_highlights_debug_v0.13.29.zip`.

## Version 0.13.30

- Credit-effizienter Boundary-Abschluss nur für den ersten chronologischen Block 1–7 bei unveränderter Event-/Candidate-/Recovery-/Threshold-Logik.
- `catch_or_control` erlaubt für kompakte isolierte Cores eine asymmetrische Context-Verschiebung (weniger Pre-Roll, mehr Post-Roll), ohne Action-Fenster abzuschneiden und ohne globale Category-Before/After-Änderung.
- Kurze isolierte `keeper_clearance`-/Distribution-artige Aktionen werden ohne echte Folgephase auf konservativen Safety-Tail begrenzt; mit Continuation bleibt längerer Kontext erlaubt.
- Stabilitätsinvariante für den Block 1–7: `raw-0001`, `raw-0004` (rejected), `raw-0006`, `raw-0012`, `raw-0015` bleiben unverändert; nur `raw-0005` und `raw-0020` erhalten Boundary-Anpassung.
- Neue Boundary-Defaults in `config/default.yaml` und `src/goalkeeper_highlights/default.yaml` synchronisiert; keine Candidate-ID-/Timestamp-Hardcodings.
- Debug-Paketname angehoben auf `goalkeeper_highlights_debug_v0.13.30.zip`.


## Version 0.13.32

- 0.13.32 ist der verifizierte Qualitäts-Baseline-Stand für die ersten 20 chronologischen Clips/Candidates des Referenzmaterials; vollständige Testsuite: **209 passed, 0 failed**.
- Preparation-Pre-Roll für kompakte Distribution-/Clearance-Cores muss nach allen start-verändernden Core-/Boundary-Schritten erhalten bleiben. Kein Rückfall auf alte lange Vorläufe.
- Recovery-Rescue darf schwache globale Thresholds nicht pauschal lockern. Neighbor-Context darf nur konservativ als zusätzliche Evidenz dienen; die bekannten Gegenbeispiele `diagnostic-recovery-0004` und `diagnostic-recovery-0005` müssen rejected bleiben.
- Der verifizierte Neighbor-Context-Recovery-Fall verwendet ein kompaktes 11-Sekunden-Fenster; der lange `catch_or_control`-Final-Overlap-Referenzfall bleibt auf 24 Sekunden begrenzt.
- Never hardcode candidate ids, clip numbers, filenames or match timestamps in production logic. Reale Candidate-Werte dürfen nur in Tests/Fixtures zur Regression-Nachbildung verwendet werden.
- PyTorch FP32 + OpenCV-Prefetch + Packed-Result-Conversion bleiben Produktionsbasis. Performancearbeit nur wieder priorisieren, wenn ein Kandidat realistisch einen klaren End-to-End-Hebel (Richtwert >=5%) verspricht und fachliche Äquivalenz gesichert ist.
- Nächster Fokus ist breite Qualitätsvalidierung: zuerst Clips 21+, danach zusätzliche Videos/Kameraläufe. Nicht weiter auf das eine Referenzmatch überoptimieren.
- Fachliche Anpassungen sollen künftig bevorzugt über konfigurierbare Policy-/Boundary-Parameter bzw. Profile erfolgen; neue Code-Sonderfälle nur, wenn eine generalisierbare Regel nachweisbar nötig ist.

## Version 0.13.31

- Credit-effizienter Korrektur-Release nur für die Zielklassen um Clip 12/15/17/20; keine Realvideo-Läufe durch Junie (`MAX_REAL_VIDEO_RUNS=0`) und keine Performancearbeit.
- Restart-Relevance-Guard bleibt aktiv, akzeptiert aber starke verifizierte Distribution-/Release-Phasen als konservative Ausnahme statt pauschalem `irrelevant_outside_box_restart`.
- Kontextuelle Recovery-Rescue ergänzt: kompakte, evidenzgestützte `recovery_uncovered_activity`-Fenster können trotz strengem Recovery-Interaction-Threshold akzeptiert werden; kontextlose Fälle bleiben rejected.
- Boundary-Core-Auswahl erweitert: kleine Tail-Erhaltung für restart-gerettete Distributionen, kompakter Core für lange Multi-Distribution-Phasen und kompakteres Fenster für akzeptierte Recovery-Rescues.
- Lange stark gemergte `catch_or_control`-Final-Overlap-Phasen werden konservativ auf einen relevanten Core begrenzt statt nur auf technisches Max-Limit geklemmt.
- Neue gezielte Regressionstests für Restart-/Recovery-/Boundary-Regeln ergänzt; Debug-Paketname via Version auf `goalkeeper_highlights_debug_v0.13.31.zip` angehoben.

## Version 0.13.27

- Ziel war ein credit-effizienter Low-Hanging-Fruit-Sweep auf dem bestehenden Produktionspfad (PyTorch FP32, Packed Conversion, OpenCV-Prefetch, optimierter Track-Pfad) ohne fachliche Logikänderungen.
- Untersuchte Kandidaten: `TF32`, `torch.backends.cudnn.benchmark`, `imgsz=576`, `imgsz=512`.
- Implementiert wurden nur kleine Benchmark-/Runtime-Schalter: `--tf32`, `--cudnn-benchmark`, `--imgsz`.
- 60s-Screening (`FCWittlinge-SFETeil1.MP4`, `start=0`, `duration=60`, `frame_stride=2`):
  - Baseline `42.07s`, `17.85 FPS`
  - `TF32`: `38.96s`, `19.28 FPS` (`+7.40%`)
  - `cuDNN benchmark`: `45.40s`, `16.54 FPS` (`-7.92%`, verworfen)
  - `imgsz=576`: `27.39s`, `27.42 FPS` (`+34.91%`)
  - `imgsz=512`: `25.88s`, `29.02 FPS` (`+38.48%`)
- 120s-Bestätigung (`start=0`, `duration=120`): Baseline `68.55s`, `21.90 FPS`; `TF32` `66.28s`, `22.64 FPS` (`+3.31%`), `imgsz=576` (`1/1/0`) und `imgsz=512` (`0/0/0`) mit Candidate-Abweichungen gegenüber Baseline (`2/1/1`) verworfen.
- Teil22-Fachvalidierung für verbleibenden Kandidaten `TF32` (`FCWittlinen-SFETeil22-Tonasync.mp4`, `start=540`, `duration=220`): Baseline und `TF32` beide `candidates=4`, `accepted=3`, `rejected=1`, Keeper `Keeper #1`.
- Entscheidung 0.13.27: kein Default-Wechsel, da einzig fachlich stabiler Kandidat (`TF32`) auf 120s unter der Übernahmeschwelle blieb; Baseline-`image_size` und sonstiger Produktionspfad bleiben unverändert.
- Fachliche Invarianten bestätigt: keine Änderungen an Detection-Thresholds, Tracking-Parametern, Event-/Candidate-/Boundary-/Recovery-Logik.

## Version 0.13.28

- Ziel war ein credit-effizienter Release für Benchmark-Reproduzierbarkeit plus genau ein kurzer Hotspot-Screening-Lauf ohne fachliche Logikänderungen.
- Benchmark-Läufe erzwingen standardmäßig nicht-interaktive Keeper-Auswahl über `runtime.benchmark_force_noninteractive_keeper_selection=true`, damit manuelle Klick-Wartezeit A/B-Messungen nicht verfälscht.
- Interaktive Keeper-Wartezeit wird separat erfasst (`interactive_wait_seconds`) und aus `analysis_seconds`/`realtime_factor` herausgerechnet.
- Benchmark-Metadaten wurden kompakt erweitert um `keeper_selection_mode` und `keeper_selection_timed`.
- 60s-Screening auf Produktionspfad (`FCWittlinge-SFETeil1.MP4`, `start=0`, `duration=60`, `frame_stride=2`, `decoder=opencv`, `decoder_execution_mode=prefetch`, `precision=FP32`, `boxes_from_result_mode=packed`, bestehende `image_size`) ergab `analysis_seconds=43.879` und `processed_fps=17.115`.
- Hotspot-Ranking bestätigt weiterhin `model.track`/Framework als dominanten Block; Input-Handling-nahe Blöcke (`yolo_preprocess_ms`, `boxes_from_result_ms`) zeigen in diesem Stand keinen einfachen lokal umsetzbaren >=5%-Hebel.
- Entscheidung 0.13.28: kein neuer Performance-Default; Thresholds, Tracking-Semantik sowie Event-/Candidate-/Boundary-/Recovery-Logik bleiben unverändert.

## v0.13.8 invariants

- Keeper bootstrap ranks logical identities, not isolated ByteTrack IDs.
- Automatic fallback reasons and ranking history must remain in the debug package.
- Every candidate must keep a stable id and merge ancestry.
- Debug archives must never contain video files.
- OpenCV read-attempt configuration must be applied before importing cv2.

## v0.13.10 invariants

- Merge related candidates within 2.5s or with continuous possession flow to prevent fragmented clips.
- Clips must only end after a detected restart (kick/throw) if ball control was established.
- Interaction validation must use dynamic trajectory features (interaction_score) to reduce false positives.
- Every candidate must record its clip_end_reason and merge ancestry.
- HTML reports must display interaction scores and merge reasons.


## Version 0.13.12

- Robuste Fortsetzungs-Absorption für Recovery-Kandidaten basierend auf nachfolgenden Distribution-Events.
- Behebt das Problem zu kurzer Clips bei unzuverlässiger `possession_duration` (z.B. Clip 5).
- Optionale Absorption von `rejected` Distribution-Candidates als Boundary-Evidenz.
- Zusätzliche Diagnostik für die Recovery-Distribution-Fortsetzung.
- Alle Invarianten aus v0.13.11 und v0.13.10 bleiben erhalten.

## Version 0.13.13

- Kontrollierter `recovery_window_tail`-Fallback für akzeptierte Recovery-Aktionen mit unvollständigem Timeout-Ende.
- Reihenfolge der Clip-End-Entscheidung: `controlled_release` → `recovery_distribution_continuation` → `recovery_window_tail` → `timeout`.
- Fallback nutzt vorhandene Recovery-Boundary-Evidenz und verlängert nicht pauschal alle Recovery-Clips.
- Zusätzlicher Tail bleibt konservativ begrenzt (`recovery_window_tail_max_extension_seconds`) und respektiert weiterhin die maximale dynamische Clipdauer.
- `action_end` bleibt das Ende der erkannten Aktion; nur `clip_end` darf über Recovery-Boundary-Evidenz verlängert werden.
- Erweiterte numerische Diagnostik (`recovery_tail_*`) und merge-stabile Recovery-Window-Metadaten für das videofreie Debug-Paket.

## Version 0.13.17

- Adaptiver `catch_or_control`-Idle-Tail mit LOW/MEDIUM/HIGH-Stufen ersetzt den festen 3s-Tail.
- Einstufung basiert auf kombinierter Keeper-/Ball-Evidenz (`contact_frames`, `possession_duration`, ergänzend `interaction_score`) statt auf einem Einzelwert.
- Keeper-Motion allein bleibt unzureichend für MEDIUM/HIGH.
- Boundary-Priorität bleibt unverändert: `controlled_release` → `recovery_distribution_continuation` → `recovery_window_tail` → dynamic idle tail → `timeout`.
- Diagnostik erweitert um numerische Idle-Level- und Schwellen-Match-Felder.

## Version 0.13.16

- Strengere Continuation-Absorption für schwache Recovery-Kandidaten: Keeper-Motion allein genügt nicht.
- Recovery-Continuation erfordert belastbare Keeper-/Ball-Evidenz (Kontakt/Ball-Dynamik/Ballkontrolle/Distribution-Signal) und nutzt den `interaction_score`.
- `catch_or_control`-Post-Roll ist dynamisch: 11s bleiben Maximalwert, bei Inaktivität wird konservativ früher beendet.
- Priorität bleibt erhalten: `controlled_release` → `recovery_distribution_continuation` → `recovery_window_tail` → dynamic idle tail → `timeout`.
- Erweiterte numerische Diagnostik für Recovery-Continuation und dynamischen Idle-Tail.

## Version 0.13.15

- Finaler Overlap-Dedup erweitert um konservatives Context-Trimming bei zu langer Union durch äußeren Kontext.
- Vollständiges Action-Fenster bleibt erhalten; reduziert werden nur überschüssige Pre-/Post-Roll-Anteile.
- Keine pauschale Erhöhung globaler Dauergrenzen; bestehende `max_dynamic_clip_seconds` und Toleranz bleiben gültig.
- Merge-/Recovery-/Boundary-Metadaten bleiben beim finalen Merge erhalten und diagnostisch nachvollziehbar.

## Version 0.13.14

- Finaler Overlap-Dedup-Pass nach allen Clip-Boundary-Erweiterungen zur Konsolidierung nahezu identischer Highlights derselben Keeper-Phase.
- Merge nur bei kompatibler Keeper-Identität, starker Überlappung oder sehr kleiner Lücke und ohne unabhängigen Restart.
- Union-Clip respektiert weiterhin `max_dynamic_clip_seconds` inklusive vorhandener Toleranz; kein aggressives Re-Trimming.
- Merge-Ancestors (`merged_from`, `parent_candidate_ids`) und Recovery-/Boundary-Diagnostik bleiben erhalten.
- Absorbierte Kandidaten werden nicht als separater Highlight-Export ausgegeben, bleiben aber diagnostisch nachvollziehbar.

## Version 0.13.11

- Verbesserte Erkennung kontrollierter Ballfreigaben (Abschläge, Abwürfe, Pässe) nach Ballbesitz.
- Verlängerung der Clip-Fenster für kontrollierte Freigaben mit konfigurierbarem Safety-Tail.
- Zusätzliche Diagnostik für die Freigabe-Erkennung im `score_breakdown`.
- Alle Invarianten aus v0.13.10 (Phase-Merge, Interaction Validation) bleiben erhalten.

## v0.13.9 invariants

- Never hardcode match timestamps, filenames, track IDs or clip numbers.
- A source may begin after a break with the goalkeeper near midfield. Do not require goal proximity during the initial frames.
- Keep automatic selection pending while evidence is ambiguous; only use the interactive fallback after the configured deferred horizon.
- Preserve restart-context and return-to-goal evidence in the debug package.

## v0.13.10 invariants

- Merge related candidates within 2.5s or with continuous possession flow to prevent fragmented clips.
- Clips must only end after a detected restart (kick/throw) if ball control was established.
- Interaction validation must use dynamic trajectory features (interaction_score) to reduce false positives.
- Every candidate must record its clip_end_reason and merge ancestry.
- HTML reports must display interaction scores and merge reasons.


## Version 0.16.27

- Tracking must use the public persistent YOLO track API for warmup and normal frames. Never monkey-patch Ultralytics callback identity or tracker update methods for profiling; repeated registration can corrupt tracking. Source boundaries reset tracker state without changing semantic keeper identity.
- Retain wall-time and reported YOLO timings; internal timing is unavailable, not measured zero. Both legacy and optimized requests run the public API.
- Manual clothing profiles retain an immutable anchor and bounded coherent runtime outfit references learned only from verified complete, continuous observations. Grace is bounded to an existing track; missing visibility is different from visible mismatch. Never learn from grace or provisional tracks, and require complete clothing evidence for new confirmation.
- Export detection coverage independently of keeper/event gates per source and globally. Post-tracking counts are not raw inference counts. Warn on catastrophic gaps; do not treat a zero-highlight result as validated when coverage is poor.
- Keep both YAML defaults identical, declare ByteTrack's lap dependency, and prefer the supported precision API. Real-video and real-GPU validation remains separate from synthetic tests.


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

## v0.16.42 — P0 controlled football review inputs

- Keep v0.16.41 baseline reproducible. Explicit `--football-variants all` or named subset exercises native video, dense 4/2-second overlapping windows (~6.25/12.5 FPS at 25 FPS native), 1536-token spatial budget, native keeper detail alongside the full field, stricter visible action evidence and a combined trial. Report realized frame indices, FPS, spatial/temporal grids, hashes and memory, not requested settings alone.
- Same Qwen3-VL-8B checkpoint in NF4 and strict BF16 (separate serial loads; no automatic precision/CPU fallback, no lower-quality retry on OOM). Mark failed/unverified input unknown; never treat errors or short single-frame evidence as ordinary play. Distinguish paired versus changed temporal windows.
- Preserve the original cached detection, candidates, clips, production model and both YAML defaults. No hand-coded match-specific recognition, reference JSON or full-timeline rescanning. Report selection and variant status, raw responses and observable evidence; no quality winner without independent actual-video review.

## v0.16.43 — P0 mathematical action comparison

- Independent read-only `math-review ANALYSIS_DIR` compares the frozen preclassification heuristic snapshot with source-local ball trajectories; optionally attach a matching existing football-review report. No Qwen invocation, labels, recording-specific rules, model training, clip export or production threshold changes.
- Keep all ball hypotheses; reject shoe/static ambiguity, competing actors/balls and discontinuities. Stitch only mutually unique, short, two-sided velocity-consistent fragments without intervening supported alternatives. Never generate ball observations or count unobserved gaps as control. Separate arrival, relative control and release from field-player changes; velocity is image-space, not metric. No contact claim or football outcome from proximity alone.
- Missing observations/keeper/competing hypotheses remain unknown; sustained reliable distant observations are negative *contact* evidence only. Corners, conceded goals and other no-contact context remain explicitly unevaluated, never rejected by the math path.
- Optional `--full-timeline` searches the entire cached timeline independently of candidate selection, restarting at every source. Optional `--source VIDEO` scans only selected candidate windows with native full-frame/overlapping tiles and reports cached vs enhanced geometry separately. Require exact cached source manifest; match actual decoded frames, never rewrite the database. `--ball-model` may select alternate local weights; no new model required. Report at `debug/math_review/run_*/report.json`.

## 0.16.44 – Global math review

Keep the global path experimental and source-local. Preserve both 0.16.43
comparators and original-only proposals. Never turn extrapolated states into
observations or overlapping Qwen proposals into accuracy. Invalidate the
measurement cache when changing detector, alignment or camera settings.
Only reuse complete scans and rejoin current keeper data on replay.

## 0.16.45 – Calibrated mathematical review

Keep the central A/B/C/D requirements above independent of version notes.
The optional review scans the entire source cache even with zero initial
candidates. Treat all geometric subtypes as hypotheses. Check resting balls
before background suppression. Preserve existing exports and place proposed
clips in the run-specific review folder.

## 0.16.46 – Wide-angle calibration

Use the same measured curves for A/B/C/D review and diagnostics. Keep legacy
profiles readable and treat inferred side boundaries as approximate. Preserve
original tracking coordinates when changing calibration.

## 0.16.47 – Calibration feedback

Keep accepted contours visible when a mark is rejected. Preview points must
never enter saved profiles without a valid click.

## 0.16.48 – Calibration display

Keep the calibration instructions outside the video. Normalize clicks against
the displayed video alone and ignore the instruction panel.

## 0.16.49 – Temporal evidence

Keep measured observations separate from inferred links. Never infer keeper
contact inside gaps or from a clearance. Explain A/B/C/D proposals and missing
evidence separately for cached and enhanced windows. Do not tune by scene ID.

## 0.16.50 – Action review

Keep --action-review opt-in. Preserve raw evidence, the legacy comparison and
uncertain candidates. Plan from observed action cores before padding. Never
infer a whistle or a certain corner from player positions alone.
