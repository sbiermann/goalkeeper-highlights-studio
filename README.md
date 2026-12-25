# Goalkeeper Highlights Studio

**Version 0.16.53 – Entwicklungsstand**

### Torwartauswahl

`keeper.selection_mode: manual_first` öffnet die Auswahl beim ersten Frame mit Personendetektionen. Jede neue Vollanalyse (auch mit `--overwrite`) verlangt eine manuelle Bestätigung. Das bestätigte Farbprofil (Trikot, Hose, Stutzen) wird in `.keeper_profiles` neben dem Ausgabeordner gespeichert; nur `--retrack-only` darf es bei eindeutiger Übereinstimmung wiederverwenden. `keeper.force_manual_reselection: true` erzwingt auch beim Retracking eine neue Auswahl. `--reclassify-only` oder die Wiederaufnahme einer bereits abgeschlossenen Detektion verwenden die vorhandene Identität. Alternativen: `automatic` und `automatic_with_fallback`. Nichtinteraktive Benchmarks behalten den automatischen Modus.

Kurzzeitige Farbabweichungen einzelner Kleidungsstücke oder verdeckte Regionen dürfen einen bereits bestätigten, räumlich kontinuierlichen Track nur begrenzt erhalten (0,75 s bzw. 0,5 s). Neue Tracks benötigen weiterhin ein vollständiges plausibles Outfit und wiederholte Bestätigung. Während der Aufnahme werden bis zu sechs zusammengehörige Referenzen aus bestätigten Beobachtungen gehalten; das gespeicherte manuelle Profil bleibt unverändert.

### Tracking und Diagnose

V16.0.27 verwendet ausschließlich `model.track(..., persist=True)` einschließlich Warmup, ohne Änderungen an Ultralytics-Callbacks oder Tracker-Methoden. `runtime.track_execution_mode: optimized` bleibt ein Kompatibilitätsalias für `legacy`. Die internen Timing-Felder sind nicht mehr separat instrumentiert; Wall-Time und YOLO-Zeiten bleiben verfügbar. `debug/detection_health.json` enthält Personen-/Ball-Zahlen nach dem Tracker, Abdeckung, Anzahl der Objekte mit Track-ID und Warnungen pro Quelle. Für einen Vergleich nach dem Fix bitte mit `--overwrite` neu analysieren, nicht `--retrack-only` oder `--reclassify-only` verwenden.

Die synthetischen Regressionstests decken reale ByteTrack-Callbacks ab; die erneute Validierung mit realen Spielaufnahmen steht aus. Die vollständige Versionshistorie steht im [CHANGELOG](CHANGELOG.md).

Lokale CLI-Anwendung zur automatischen Erkennung und Erstellung von Torwart-Highlights aus Fußballvideos. Die Pipeline kombiniert YOLO11 (Ultralytics), ByteTrack, eine zeitbasierte Ereignislogik, SQLite, FFmpeg und optional Qwen-Vision-Modelle.

## Hauptfunktionen

- **Objekterkennung & Tracking**: Nutzt YOLO11 (Standard: `yolo11s.pt`) und ByteTrack für Personen- und Ball-Tracking.
- **Automatische Torwart-Erkennung**: Logische Torwart-Identität über wechselnde Track-IDs hinweg, basierend auf Evidenz (Trikot, Position, Bewegung, Ballkontakte).
- **Ereignis-Engine**: Erkennt automatisch Paraden, Abfangen von Flanken, Faustabwehr, Klärungsaktionen und Spielaufbau.
- **Intelligentes Merging (v0.13.10)**: Verhindert fragmentierte Clips durch Zusammenführung zusammengehöriger Aktionen (2,5s Fenster oder Ballbesitz-Flow).
- **Dynamisches Clipende (v0.13.10)**: Verlängert Clips nach Ballbesitz automatisch bis zum Abschlag oder Abwurf.
- **Kandidaten-Routing**: Effiziente Vorfilterung (HIGH/MEDIUM/LOW) zur Optimierung der (optionalen) KI-Bewertung.
- **Recovery-Pass**: Zusätzlicher Durchlauf zur Erkennung möglicherweise übersehener Aktionen.
- **Clip-Erstellung**: Automatischer Schnitt und Zusammenbau der Highlights mit FFmpeg.
- **Umfangreiche Berichte**: HTML-Reports mit eingebetteten Videos (HTML5-Player), SQLite-Datenbank und JSON/CSV-Exporte.
- **Diagnose**: Getrennte Debug-Archive für Diagnosedaten, Tracking-Datenbank und Qwen-Bilder.

## Aktueller Entwicklungsstand V16

- **Torwartidentität:** Getrennte Erscheinungsprofile für Trikot und Hose, geschütztes langfristiges Referenzprofil, segmentierte Bootstrap-Beobachtungen und konservative Wiedererkennung nach Sichtverlust. Provisorische Identitäten sind keine bestätigten Ereignisbeobachtungen.
- **Tracking:** Persistente Tracker-Callbacks mit explizitem Reset an Quellgrenzen. Optional lassen sich Personen-IDs aus gespeicherten Boxen und Originalframes neu zuordnen.
- **Ereignisse:** Beobachtete Ballkontinuität, strengere Release-Evidenz, dynamische Aktionsfenster und experimentelle Vorschläge für defensive Eckbälle mit visueller Bestätigung.
- **Qwen:** Aktionszentrierte, nummerierte Review-Frames, seitenverhältnistreue Torwart-Ausschnitte und Ballmarkierungen; konservative Auswertung visueller Evidenz.
- **Schnelle Iterationen:** Cache-basierte Neuklassifizierung, erneutes Tracking und separater Debug-Export.
- **Diagnose:** Identitätsstatus, Konfidenz, Entscheidungsgründe und logische IDs in SQLite; detaillierte Bewertungsprotokolle und Warnungen bei geringer Identitätsabdeckung.

Alle Regeln sind allgemein ausgelegt, ohne eingebaute Clipnummern-, Dateinamen- oder Zeitstempel-Overrides. Die praktische Erkennungsqualität dieser Änderungen ist noch zu validieren.

## V14: Highlight-Separatoren im Gesamtvideo

V14 ergänzt das finale kombinierte Highlight-Video (`goalkeeper_highlights.mp4`) um Trennkarten zwischen einzelnen Highlights.

- Einzelclips in `clips/` bleiben unverändert.
- Separatoren werden nur im kombinierten Gesamtvideo eingefügt.
- Kein Separator vor dem ersten Highlight und keiner nach dem letzten Highlight.
- Separatoren nutzen schwarzen Hintergrund mit zentriertem weißen Text.
- Die Anzeige verwendet Highlight-Nummer und menschenlesbare Kategorie, z. B. `Highlight 2 - Catch / Control` oder `Highlight 3 - Diving Save`.
- Interne Kategorienamen werden automatisch in lesbare Titel umgewandelt.
- Der Standard ist in V14 `highlights_complete.separator.duration_seconds: 1.0`.
- Die Wiederverwendung bestehender Einzelclips bleibt erhalten; neu erstellt wird nur das finale `goalkeeper_highlights.mp4`.

Konfigurationsbeispiel:

```yaml
highlights_complete:
  separator:
    enabled: true
    duration_seconds: 1.0
    show_clip_number: true
    show_category: true
    font_size: 72
```

### Rebuild nur des Gesamtvideos

Mit `--rebuild-highlights-only` wird ausschließlich `goalkeeper_highlights.mp4` aus bereits vorhandenen Clips neu erstellt:

```powershell
goalkeeper-highlights analyze "C:\video\spiel_segment_01.mp4" --rebuild-highlights-only
```

Dabei werden **nicht** erneut ausgeführt: Videoanalyse, YOLO/Tracking, Event-Detection, Klassifikation, Qwen/VLM und Clip-Extraktion. Die Option ist für schnelle Iterationen am finalen Gesamtvideo ohne erneute Langzeitanalyse gedacht.

*Hinweis: Dies ist ein experimentelles Projekt. Die Ergebnisse sollten stets manuell überprüft werden.*

## Funktionsweise der Pipeline

1. **Quellenprüfung**: Einlesen einzelner Videos oder ganzer Verzeichnisse (natürliche Sortierung).
2. **Virtuelle Timeline**: Erstellung einer konsistenten globalen Timeline über alle Quelldateien hinweg.
3. **Detektion & Tracking**: Lokalisierung von Spielern, Torhütern und dem Ball.
4. **Torwart-Identifikation**: Sammeln von Evidenz zur stabilen Identifizierung des Torwarts (`Keeper #1`).
5. **Ereigniserkennung**: Analyse von Trajektorien und Interaktionen zur Identifizierung potenzieller Highlights (Kandidaten).
6. **Kandidaten-Validierung & Merging**: Filtern von Rauschen und Zusammenführen zeitlich zusammenhängender Aktionen.
7. **Recovery**: Suche nach missed actions in verdächtigen Zeitfenstern.
8. **Routing & KI-Bewertung**: Heuristisches Scoring und optionale Bewertung durch Vision-Modelle (z. B. Qwen).
9. **Clip-Export**: Erstellung der Einzelclips und des finalen Highlight-Videos.

## Voraussetzungen

- **Windows 11** (primäre Plattform)
- **Python 3.11 oder 3.12** (gemäß `pyproject.toml`)
- **FFmpeg & FFprobe**: Müssen im System-Pfad erreichbar sein.
- **NVIDIA GPU (optional)**: Für beschleunigte Detektion (CUDA) und Encoding (NVENC).
- **Internetzugang (optional)**: Nur für den Erst-Download der Modelle; die Analyse läuft lokal.

## Installation

```powershell
# Repository klonen oder in das Verzeichnis wechseln
cd C:\goalkeeper-highlights-studio

# Virtuelle Umgebung erstellen
python -m venv .venv

# Umgebung aktivieren
.\.venv\Scripts\Activate.ps1

# Pip aktualisieren und Projekt im Editable-Modus installieren
python -m pip install --upgrade pip
pip install -e .
```

## Schnellstart

Starten Sie eine Analyse für ein einzelnes Video oder ein Verzeichnis mit mehreren Segmenten:

```powershell
goalkeeper-highlights analyze "C:\video\spiel_segment_01.mp4" --overwrite
```

Oder für ein ganzes Verzeichnis:

```powershell
goalkeeper-highlights analyze "C:\videorohdaten\match_2026" --decoder opencv --frame-stride 2 --overwrite
```

## Analysemodi und Wiederverwendung

| Modus | YOLO | Personen-IDs | Torwartidentität / Ereignisse | Klassifizierung / Clips |
| --- | --- | --- | --- | --- |
| Vollanalyse | Neu | Neu | Neu | Neu |
| `--retrack-only` | Cache | Cache | Neu | Neu |
| `--retrack-only --reassociate-persons` | Cache | Neu | Neu | Neu |
| `--reclassify-only` | Cache | Cache | Cache | Neu |
| `--retrack-only` | Wiederholt Identitäts- und Ereigniserkennung ohne YOLO-Inferenz. |
| `--reassociate-persons` | Berechnet Personen-IDs neu; erfordert `--retrack-only`. |
| `--reclassify-only` | Verwendet gespeicherte Kandidaten für Klassifizierung und Clip-Export. |
| `--rebuild-highlights-only` | – | – | – | Nur Gesamtvideo |

Qwen wird nur bei aktivierter visueller Bewertung ausgeführt.

```powershell
# Torwartidentität und Ereignisse aus gespeicherten Detektionen neu berechnen
goalkeeper-highlights analyze "C:\videorohdaten\match_2026" --retrack-only --decoder opencv --frame-stride 2 --qwen

# Zusätzlich Personen-IDs unabhängig von den alten Tracker-IDs neu zuordnen
goalkeeper-highlights analyze "C:\videorohdaten\match_2026" --retrack-only --reassociate-persons --decoder opencv --frame-stride 2 --qwen

# Nur Klassifizierung und Clip-Export wiederholen
goalkeeper-highlights analyze "C:\videorohdaten\match_2026" --reclassify-only --qwen
```

Die Cache-Modi benötigen eine vollständige vorhandene Analyse und passende Originalquellen. Beim Retracking werden Originalframes erneut gelesen, aber keine YOLO-Inferenz ausgeführt. Die optionale Personenzuordnung verwendet einen eigenen konservativen Algorithmus, nicht ByteTrack. Retracking aktualisiert die Analyse-Datenbank und legt eine Sicherung `analysis.before-retrack.sqlite3` an. Wichtige Vergleichsstände sollten separat gesichert werden. Cache-Modi nicht mit `--overwrite` oder einer begrenzten Analysedauer kombinieren. Änderungen am YOLO-Modell oder am ursprünglichen ByteTrack-Verfahren erfordern eine Vollanalyse.

## CLI-Optionen (Auszug)

| Option | Beschreibung |
| :--- | :--- |
| `video` | Pfad zu einer Videodatei oder einem Verzeichnis. |
| `--output` | Zielverzeichnis für die Ergebnisse. |
| `--config` | Pfad zu einer benutzerdefinierten `config.yaml`. |
| `--decoder` | `opencv` (Standard) oder `pyav`. |
| `--frame-stride` | Analysiert nur jedes N-te Frame (Standard: 2). |
| `--overwrite` | Überschreibt vorhandene Ergebnisse im Ausgabeordner. |
| `--qwen` / `--no-qwen` | Aktiviert/Deaktiviert die optionale Qwen-Vision-Bewertung. |
| `--qwen-precision auto\|4bit\|fp16\|bf16` | Auto wie bisher; explizite CUDA-Modi ohne stillen Präzisionswechsel. |
| `--qwen-compare --reclassify-only` | Drei Präzisionsläufe auf vorhandener Detektion; keine Clip-Exporte. |
| `--qwen-structured-output` / `--no-qwen-structured-output` | Lokale JSON-Grammatik ein-/ausschalten. |
| `--only-last-source` | Analysiert nur die letzte Datei eines Verzeichnisses. |
| `--verbose` | Detaillierte Konsolenausgabe für Diagnosezwecke. |
| `--clip-mode` | `accurate` (bildgenau, Re-Encoding) oder `fast` (Keyframe-Schnitt). |
| `--parallel-jobs` | Anzahl paralleler FFmpeg-Prozesse für den Clip-Export. |
| `--rebuild-highlights-only` | Baut nur `goalkeeper_highlights.mp4` aus vorhandenen Clips neu auf; keine erneute Analyse/Detektion/Klassifikation. |
| `--encoder` | Video-Encoder (z. B. `h264_nvenc`, `libx264`). |
| `--ffmpeg` | Pfad zur FFmpeg-Executable. |
| `--ffprobe` | Pfad zur FFprobe-Executable. |

## Automatische Torwart-Erkennung

Der Torwart wird über eine konfigurierbare Evidenzphase identifiziert:

- **Logische Identität**: Wechselnde Tracking-IDs werden zu einer stabilen Person (`Keeper #1`) zusammengeführt.
- **Kein früher Ausschluss**: Eine Position weit vor dem Tor (z. B. bei Spielunterbrechungen) führt nicht mehr zum sofortigen Ausschluss.
- **Deferred Selection**: Die Entscheidung wird so lange wie möglich offen gehalten, bis genügend Evidenz vorliegt.
- **Manueller Fallback**: Sollte die automatische Erkennung nach dem Evidenz-Horizont nicht eindeutig sein, öffnet sich (bei aktivierter Option) ein Fenster zur manuellen Markierung.

## Ausgaben und Reports

Die Ergebnisse werden im Ordner `<video>_goalkeeper_highlights/` gespeichert:

- **goalkeeper_highlights.mp4**: Das fertige Highlight-Video.
- **report.html**: Interaktiver Bericht mit allen Szenen und Begründungen.
- **clips/**: Die einzelnen Highlight-Szenen als MP4.
- **rejected/**: Ausgefilterte Szenen (sofern nicht mit `--no-export-rejected` deaktiviert).
- **analysis.sqlite3**: Die vollständige Analyse-Datenbank.
- **events.json / events.csv**: Maschinenlesbare Liste der Ereignisse.
- **source_manifest.json**: Mapping der lokalen Video-Zeitstempel zur globalen Match-Timeline.
- **analysis/**: Unterordner mit detaillierten Web-Ansichten (`goalkeeper_detection.html`, `timeline.html`, `score_histogram.html`) und Diagnosedaten (`performance.json`, `goalkeeper_detection.json`).

## Debug-Archive

Bei aktivierter Diagnose werden getrennte ZIP-Archive erzeugt:

- `goalkeeper_highlights_debug_v0.16.20_diagnostics.zip`: Kandidatenhistorie, Konfiguration, Laufzeiten, Identitätsentscheidungen und Qualitätsstatistik.
- `goalkeeper_highlights_debug_v0.16.20_tracking.zip`: SQLite-Datenbank und zugehörige Tracking-Daten.
- `goalkeeper_highlights_debug_v0.16.20_qwen_images_001.zip` usw.: unabhängig entpackbare Bildarchive, Zielgröße 20 MB je Teil, sofern Qwen-Bilder vorhanden sind.

Videodateien und verschachtelte ZIP-Archive werden ausgeschlossen. JPEG-Diagnosekopien verändern die Qwen-Inferenzbilder nicht. Vorhandene Ergebnisse können ohne erneute Analyse verpackt werden:

```powershell
goalkeeper-highlights debug-export "C:\videorohdaten\match_2026" --compact
```

Wichtige Diagnosedateien sind `candidate_pipeline_trace.json`, `candidate_lifecycle.csv`, `effective_config.json`, `pipeline_summary.json`, `keeper_reid_events.json`, `keeper_identity_timeline.csv`, `keeper_identity_decision_trace.csv` / `.json` und `keeper_identity_health.json`.

```yaml
diagnostics:
  keeper_identity_trace_all_frames: true
  keeper_identity_trace_centers: []
  minimum_confirmed_keeper_fraction: 0.05
```

Die vollständige Frame-Protokollierung erhöht Speicherbedarf und Archivgröße. Bei kritischer Identitätsabdeckung wird gewarnt, die Analyse jedoch nicht allein deshalb abgebrochen. Die Warnschwelle ist kein Nachweis korrekter Torwartidentifikation.

## Optionale Qwen-Bewertung

Zur Steigerung der Genauigkeit kann ein Vision-Modell (Qwen) zugeschaltet werden (`--qwen`).
- **Routing**: Kandidaten werden in HIGH (direkt akzeptiert), MEDIUM (KI-Prüfung) und LOW (direkt verworfen) eingeteilt.
- **Retry**: Bei unsicheren KI-Ergebnissen erfolgt automatisch ein zweiter Durchlauf mit mehr Kontextframes.
- **Lokal**: Das Modell wird auf der lokalen GPU ausgeführt (empfohlen wird eine NVIDIA GPU mit ausreichend VRAM, z. B. 12GB+ für flüssige Verarbeitung).

## OpenCV und FFmpeg Leseversuche

Bei einigen Kamerasystemen kann es zu Lesefehlern in der Stream-Struktur kommen. Über eine Umgebungsvariable können die Leseversuche gesteuert werden:

```powershell
# Beispiel zur Erhöhung der Leseversuche in der PowerShell
$env:GOALKEEPER_OPENCV_READ_ATTEMPTS = "131072"
```
*Standardwert: 65536.*

## Bekannte Einschränkungen

- **Perspektive**: Eine Kameraposition direkt hinter dem Tor (leicht erhöht) wird vorausgesetzt.
- **Ball-Tracking**: Bei sehr kleinen, schnellen oder verdeckten Bällen kann die Erkennung lückenhaft sein.
- **Spielfortsetzung**: Clips enden manchmal kurz nach der Torwartaktion, bevor das Spiel vollständig fortgesetzt wurde.
- **Rechenlast**: Die Analyse (insbesondere mit Qwen) ist sehr rechenintensiv.
- **Fehlalarme**: Trotz Filterung können Szenen enthalten sein, die keine echten Highlights darstellen.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Erfolgreiche Unit-Tests ersetzen keine Validierung anhand realer Spielaufnahmen.

## Roadmap

Geplante Verbesserungen umfassen unter anderem:
- Unterstützung für seitliche Kameraperspektiven.
- Verbesserte Erkennung von 1-gegen-1 Situationen.
- Webbasiertes Interface zur manuellen Nachbearbeitung.

---
*Weitere Informationen finden Sie in den Dateien `AGENTS.md` (Entwicklerrichtlinien) und `CHANGELOG.md`.*



Bei manuellem Referenzprofil müssen Trikot, Hose und Stutzen jeweils den Mindestwert `clothing_min_part_similarity` erreichen. Bei geometrisch unsicherer Sichtbarkeit wird kein neuer Track bestätigt; bestehende Tracks erhalten höchstens `clothing_unknown_grace_seconds` Nachsicht. Die Sichtbarkeitsprüfung ist geometrisch, keine Pose-Segmentierung.


### Aktionskern, visuelle Prüfung und Export (P0.3/P0.4)

Qwen verwendet `review_start`/`review_end`, die den erkannten Aktionskern und Trigger innerhalb der Quelldatei einschließen. Der Export verwendet weiterhin `start`/`end`. Nach sämtlichen Clip-Verfeinerungen wird der Trigger im Exportfenster garantiert; Korrekturen werden in `score_breakdown` dokumentiert. Retracking und Reclassification erzeugen Clips neu.


### Evidenzbasierte Aktionsplanung (P1.1–P1.3)

`clips.action_localization` lokalisiert Recovery anhand naher dynamischer Ball-/Torwartbeobachtungen, plant akzeptierte Aktionsclips mit Vor-/Nachlauf und sucht zeitlich zusammenhängende Fortsetzungen. Unlokalisierte Recovery, Standards und Distribution behalten ihre bisherigen Exportregeln. Schwellenwerte sind konfigurierbar; keine festen Clip-IDs.


### Visuelle Prüfung (P1.4–P1.6)

Qwen priorisiert Aktionsgrenzen und Triggerumgebung. Ungültige JSON-Antworten, Bildreferenzen und widersprüchliche Evidenz werden als unbekannt behandelt; ein begrenzter Retry ist möglich. Grenzwertige Ablehnungen können bei Tracking-Evidenz visuell geprüft werden. Unbekannte Evidenz allein ändert keine Entscheidung.


### Performance und Diagnose (P2.1/P2.2)

SQLite-Recovery-Beobachtungen werden bis zur nächsten Datenbankänderung zwischengespeichert. Qwen bereinigt den Allocator periodisch (`qwen.cleanup_interval: 8`) und nach Abschluss. `debug/action_review_audit.json` enthält Aktions-, Review- und Exportfenster, Warnungen und normalisierte visuelle Evidenz beider Durchläufe. Performance-Metriken erfassen Frame-Extraktion, Cleanup, Clip-Planung und Cache-Treffer. Die Erkennungsschwellen bleiben unverändert.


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

### Qwen-Präzisionsvergleich ohne erneute Detektion

Nach dem Update `python -m pip install -e .` ausführen (neue Abhängigkeit: lm-format-enforcer).
Die drei CUDA-Modi nacheinander auf bestehender Analyse vergleichen:

```powershell
goalkeeper-highlights analyze "C:\videorohdaten\match" --output "C:\videoanalyse\existing" --reclassify-only --qwen-compare
```

Der Vergleich verändert keine Kandidaten, Einzelclips oder das Gesamtvideo. Bei VRAM-/Ladefehlern wird der jeweilige Modus als fehlgeschlagen dokumentiert.
Danach mit ausgewählter Präzision anhand desselben Detektions-Caches neu klassifizieren, z.B. `--reclassify-only --qwen --qwen-precision fp16`.
Dieser zweite Befehl erzeugt die Clips neu. Formale Gültigkeit und eindeutige Evidenz sind nicht gleichbedeutend mit fachlicher Korrektheit.

## 0.16.31 — Qwen input audit

Auto precision prefers BF16, then 4-bit, then FP16 on CUDA. Explicit precision remains strict. Lossless input/original PNG pairs and frames.json record timestamps, boxes and crop bounds; comparison exports per precision. Processor grid is recorded in generation metadata. Isolated human-labelled review: `analyze VIDEO --output EXISTING --qwen-confirmed-actions labels.json`. Labels are a JSON list of objects with start, contact, end (global seconds) and expected (visible_contact, visible_corner or visible_no_contact). No cached decisions or clips are changed. Real visual verification remains pending.

## 0.16.32 — P0 Qwen visual-input experiment

- Isolated cache-only audit: BF16 by default, one model load, seven controlled variants (production baseline, neutral prompt with JSON constraints, identical prompt without constraints, free description, unmarked composite, native keeper detail, contact-focused temporal sequence).
- Export lossless originals, marked/unmarked/detail inputs, crop and ball-coverage metadata, frame timestamps and decoder indices. Reconstruct the actual Qwen2-VL processor patches into RGB PNG previews; record exact tensor hashes, grid, resolution and visual tokens. Unsupported layouts are reported explicitly.
- Compare image and processor hashes for prompt-only trials; retain raw outputs, validation and optional human-label matches. No changes to routing, event thresholds, detection, candidate records or clips. The comparison uses a strictly read-only database and generates a separate video-free, lossless ZIP. Actual visual quality still needs verification on the target GPU.

```powershell
goalkeeper-highlights analyze "C:\videorohdaten\match" --output "C:\videoanalyse\existing" --reclassify-only --qwen-input-audit
```

By default, audit three chronological samples of the candidates eligible for visual review. To choose the exact 1-based preclassification indices from the precision comparison JSON, append `--qwen-audit-indices 1 4 7` (example only). Alternatively use `--qwen-confirmed-actions labels.json` with the audit flag for independently labeled action windows. No new detection, clip generation or precision comparison is required. Upload the resulting `debug/qwen_input_audit/run_*.zip` for visual evaluation. Free text must be reviewed by a human; an increase in decisive answers alone does not establish accuracy.

## 0.16.33 — P0 evidence audit

- New isolated `--qwen-evidence-audit`: select plausible ball hypotheses from all cached frame detections, keep discontinuities, competing hypotheses, insufficient support and ambiguous shoe/ball observations explainable. Never promote a tracking hypothesis to contact evidence by itself.
- Select an evidence-supported contact-time hypothesis (explicit unverified trigger fallback, or human-labeled contact), sample densely, and use one source-bounded native union crop encompassing the confirmed goalkeeper and supported ball boxes. Keep the ordinary baseline as a reference.
- Compare 384/768 requested image tokens on the same ROI sequence and prompt. Verify actual token grids and image hashes, report projected ball dimensions and CUDA peak allocated/reserved memory. Do not equate upsampling with recovered source detail; failed high-resolution runs are explicit.
- Two-stage free observations and independent structured visual verification on identical processor pixels; the experimental single-action enum derives evidence/category together, preventing contradictory pairs; require cited distinct frames with coherent supported tracking for a decisive diagnostic result. Unsupported or contradictory claims remain UNKNOWN, not a rejection of the candidate. Human labels, not decisiveness, determine accuracy.
- Content-addressed lossless processor previews (including deduplication of repeated temporal slices), report and split ZIPs (target 32 MiB). No duplicate raw source images or videos. Old input/precision audits and production pipeline remain available and unchanged in behavior. Real-video and real-GPU validation required before enabling experimental decisions in production.

```powershell
goalkeeper-highlights analyze "C:\videorohdaten\match" --output "C:\videoanalyse\existing" --reclassify-only --qwen-evidence-audit
```

By default uses the same three distributed review candidates as the V0.16.32 audit. Use `--qwen-audit-indices` to choose others, or `--qwen-confirmed-actions labels.json` for manually labeled test actions. No new detection, clip creation, or precision sweep. Upload the report and the numbered ZIP files under `debug/qwen_evidence_audit/` (all parts belong to the same run and share a report). No production gate or event threshold has been changed. A nonzero exit indicates an incomplete experiment, including an unsuccessful resolution comparison; report and available ZIPs are still useful.

## 0.16.34 — P0 evidence audit correction

- Explicit native ROI resize to patch/merge-aligned 384/768-token grids; disable processor auto-resize only for audit requests and restore it afterward. Validate every actual grid; the comparison requires identical native images, strictly larger processed areas and token counts, and different tensor hashes.
- Select a close, unambiguous moving-ball hypothesis, prioritize before/contact/after observations on the same trajectory, and record remaining uncertainty. Bounded native-resolution ball-only YOLO retry on CPU (max 25 frames, 960px inference, 0.06 confidence); revalidate the retry independently before replacing insufficient cached evidence.
- Keep free observations diagnostic-only. Independent verification receives images and a neutral prompt, never previous free-text claims. Confirm only corroborated matching evidence/category with shared supported frames on identical model-input pixels.
- Export a snapshot-bound reference-label template. Humans supply labels; report evidence/category matches, errors and abstentions separately. No production detection, routing, candidate, or clip changes. Real-video and real-GPU validation remains necessary.

Run the existing evidence audit command unchanged. For the same-candidate accuracy check, open the generated `reference_labels.json` in the audit run directory (also in the first ZIP). Review the indicated original video windows; fill `expected` with `visible_contact`, `visible_corner` or `visible_no_contact`, optionally `expected_category` with the matching action (e.g. `catch`, `save`, `corner_kick`, `none`). Leave uncertain entries null. Keep the snapshot hash and candidate indices unchanged. Repeat the command with `--qwen-reference-labels path\to\reference_labels.json` to audit the confirmed candidates without giving the model the labels or changing the contact anchor. An unlabeled run is not an accuracy measurement.

## 0.16.35 — P0 multi-episode evidence and native-resource audit

- Use the same timestamp association policy for planning, sampling, and decoded-frame validation. Re-evaluate the actual decoded temporal support before deciding on a local retry; search bounded later/earlier windows with larger native ROIs, retaining competing hypotheses and independent retry diagnostics. At most three 25-frame retries per candidate.
- Use velocity-aware links and conservative ambiguity/unsupported stationary-jump filtering. Read keeper and other person boxes from the same cached frame; distinguish keeper, other-player, away and ambiguous proximity. Tracking can corroborate, never prove physical contact.
- Review up to four distinct source-local action hypotheses across the review window, including acquisition/release and later keeper actions. The audit-only enum distinguishes receiving a pass, deliberate distribution, hands catches, and field-player contact; require a genuine consistent incoming/departing ball trajectory where applicable. Independent verification remains mandatory; unknown is not a rejection.
- Token ceiling adapts to native crop area, frame count and available GPU memory; release unused CUDA allocator blocks before and after each trial. Preserve actual processor-grid validation and report explicit native-budget skips. Upsampling cannot recover source detail.
- Reference labels may specify an ordered action sequence and category; report ordered matches, abstentions, and keeper false positives separately. Human-confirmed snapshots are evaluation fixtures, never recognition rules or prompt inputs. No production candidate, detection, routing or clip changes. Real-video and real-GPU validation remains required.

For human-confirmed scenes, use the exported `reference_labels.json` template locally. Replay with `--qwen-reference-labels path/to/reference_labels.json`. The file is bound to the exact snapshot SHA-256; a different detection snapshot is rejected. Optional `expected_actions` is an ordered list (e.g. `["receive","pass"]`, `["field_player_contact","catch"]`, or `[]` for no keeper action). Keep recording-specific reference annotations local. The label file does not supply the model with the expected action, actor or timing. Results include candidate-level episode summaries, not exact-contact-time accuracy unless manually annotated separately.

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

Example (all six model profiles; first run downloads model weights):

```powershell
goalkeeper-highlights analyze "C:\videorohdaten\match" --output "C:\videoanalyse\existing" --reclassify-only --vlm-compare
```

For a smaller first comparison, add `--vlm-models qwen25-3b qwen3-4b qwen3-8b`. If a high-quality trial exhausts GPU memory, explicitly rerun every selected model with the same `--vlm-frame-count 8`; no automatic quality reduction. To compare all models at the same candidate indices, use the existing `--qwen-audit-indices` option. Reference labels are optional and used only for evaluation. Model profiles download weights from their public model repositories but video frames are processed locally.

## 0.16.38 — P0 staged quality-first model comparison

- Diagnostic comparison only: preserve the cached analysis, production classification and clips. Normalize unambiguous lexical aliases (approaching/approach, held/controlled, hands/hand etc.) and retain the complete original description while adapting the legacy 160-character display field. Never invent missing fields, contact frames or actions. Report normalization and validation counts.
- Independently review ball/keeper visibility, actor/body-part and before/after motion, then classify. Only agree on independently cited contact frames and compatible motion; existing trajectory/pose gates remain mandatory. Missing or inconsistent evidence stays unknown. Raw responses from every stage are retained.
- Source-local overview plus 6.25, 12.5 and 25 FPS target windows around each phase (integer native frame stride; actual FPS reported; never duplicate frames). Scan the candidate review context at >=5 FPS with full-frame and overlapping native tiles, then native-frame scans around contact hypotheses. Deduplicate observations before trajectory validation. Use the existing YOLO model by default; optionally supply a locally trained football detector with `--vlm-ball-model path/to/weights.pt` (named ball class required). No new trained weights are supplied; actual ball recall requires real-video validation.
- InternVL video: explicitly letterbox each native input to the model's square patch-aligned vision size, disable further resize and check the actual tensor dimensions to avoid the rectangular pixel-shuffle failure. Native image inputs still use its tiling path; source hashes match, processor pixels can differ.
- Cosmos: request access at https://huggingface.co/nvidia/Cosmos-Reason2-8B and run `hf auth login` locally. Its profile uses the cached Hugging Face login, reports access-required separately, never saves a token in the repository or report. No permission bypass. GPU compatibility and checkpoint access must be verified by the operator.
- Recommended first comparison: `--vlm-compare --reclassify-only --vlm-models qwen3-8b qwen35-9b`. Additional models remain selectable; independent stages and dense windows increase runtime substantially. Report at `debug/vlm_model_comparison/run_*/report.json`. Real target GPU and independent recordings remain required before production promotion.

## 0.16.39 — Diagnostic YOLO precision warning fix

- The tiled ball detector reuses the established Ultralytics precision compatibility helper: explicit FP32 via `quantize=32` when supported, otherwise legacy `half=False`. Avoid deprecated arguments on every image tile; retain actual precision, tile sizes, confidence, tracking and classification. Do not globally suppress warnings. A running comparison can finish unchanged; the fix takes effect on the next launch.

## 0.16.40 — P0: torwartrelevante Spielsituationen ohne Ballkontakt

With `--qwen`, the application now uses two independent paths: existing goalkeeper contact/interaction detection and a complete source-wide visual game-context search. The latter discovers opponent corners, conceded goals, shots off target, dangerous crosses, active sweeping/angle closing and unsuccessful save attempts even if tracking found no ball near the keeper. Threatening free kicks can also be enabled in `qwen.game_context.categories`.

The new path uses the existing local Qwen3-VL-8B NF4 profile by default (not a change to the contact model). Overlapping 8-second full-field windows with 6-second stride are sampled at 16 frames; prospective events require a separately sampled confirming review, normally native video at 24 frames, compatible category and actual event time. The selected goalkeeper and defended goal must be attributable; missing or conflicting evidence stays unknown. Ordinary play is not an event; visual no-contact plus independently confirmed ordinary play covering an entire existing candidate can reject it. This is not a requirement for goalkeeper-ball contact. The two paths fuse overlapping action cores after contact-specific clip planning while preserving the longer event-specific context for corners and goals, the underlying labels, and source boundaries.

For an existing analysis, including previously uncovered time spans (no YOLO retracking or new reference JSON):

```powershell
goalkeeper-highlights analyze "C:\videorohdaten\match" --output "C:\videoanalyse\existing" --reclassify-only --qwen
```

Unlike `--vlm-compare`, this updates the actual clips and reports after successful classification. For fresh matches use the same command without `--reclassify-only` and a new output directory. Set `qwen.game_context.enabled: false` in a config override to disable only the additional scan. `--no-qwen` disables both visual paths. The detailed, compact report is `analysis/game_context.json`, with per-window status, source-frame mapping, raw responses, verification and processor metadata. It is included in diagnostic ZIPs. Full-timeline review can take substantially longer than the old candidate-only analysis; CUDA model loading and real recognition quality on independent matches remain to be verified.


## v0.16.41 — football-first diagnostic review

Use `analyze VIDEO --output EXISTING --reclassify-only --football-review --qwen-audit-indices 1 16 29` or repeat `--football-range START END` (global seconds). Qwen3-VL-8B reviews overlapping 12-second full-field windows with 24 frames, using cached keeper boxes as optional hints. Four categories: A goal defense, B space defense, C distribution, D set pieces. No contact gate, no new YOLO, no reference labels, no clip or database changes. Raw proposals and timestamps in `debug/football_review/run_*/report.json`; overlapping proposals are not deduplicated and are not verified ground truth. Production pipeline unchanged pending evaluation.

### v0.16.42 — P0: football-first quality comparison

Repeat the four-category review on the **existing** analysis (no tracking,
reclassification/export changes, new reference JSON or new match-wide scan).
Use the same candidate numbers as the preceding review, or your own numbers:

```powershell
goalkeeper-highlights analyze "C:\videorohdaten\162_0913" --output "C:\videoanalyse\162_0913_v0.16.29" --reclassify-only --football-review --qwen-audit-indices 1 16 29 --football-variants all
```

The example is a test selection, not a match-specific recognition rule.
Alternatively repeat `--football-range START END` in global seconds instead of
candidate numbers. With no variant option the original v0.16.41 baseline is
unchanged. Select any subset with `--football-variants baseline video highres evidence combined`.

| Variant | Input | Comparison |
| --- | --- | --- |
| baseline | 24 marked full-field images, 12 s / 9 s stride, 768 tokens/image, NF4 | v0.16.41 |
| video | Same source frames, native chronological video tensor | baseline |
| dense-6 | 24 frames, 4 s windows / 2 s stride, native video | video; ~6.25 FPS on 25 FPS sources |
| dense-12 | 24 frames, 2 s windows / 1 s stride, native video | dense-6; ~12.5 FPS on 25 FPS sources |
| highres | Native video, 1536 instead of 768 spatial tokens/frame budget | video |
| detail | Same high-resolution budget, full field plus native keeper crop in fixed side panel | highres |
| evidence | Same video, stricter observable evidence prompt and distinct frame interval | video |
| combined | Dense-6, high resolution, full field + keeper detail, evidence prompt | dense-6 |
| bf16 | Baseline frames with native BF16 weights for the same Qwen3-VL-8B checkpoint | baseline |

Dense windows overlap and cover each selected range, not just its trigger.
Their shorter context is a tradeoff; the actual rate comes from distinct native
frame indices, not interpolated frames. The whole-field pixels remain
available in detail mode; a missing cached keeper box produces an explicitly
unavailable panel, not a guessed crop. Upsampling cannot recover missing
native detail. The 8B BF16 attempt runs last, with the quantized model released;
it may exceed 16 GB VRAM even before inference. No automatic 4-bit/CPU fallback
or lowered input resolution. A failed trial is recorded, never a negative.

Read `debug/football_review/run_*/report.json`: raw proposals, sampled source
indices/timestamps, actual processor grids/visual tokens, paired input hashes,
load/errors, peak GPU allocation/reservation, and counts per variant and
selection. Counts are window proposals, **not** distinct highlights or
accuracy. The report remains a comparison, requiring visual inspection and
later testing with other recordings; no production model is chosen
automatically. Runtime increases with the dense windows.

## v0.16.43 — Mathematischer Vergleich (P0)

Die bestehende Analyse wird nicht verändert. Der neue Vergleich lädt ausschließlich den gespeicherten Vor-Qwen-Kandidatenstand und die Trackingdaten. Ohne Qwen, ohne neue Referenzdatei, ohne Clipschnitt:

```powershell
goalkeeper-highlights math-review "C:\videoanalyse\MEIN_SPIEL" --indices 1 16 29
```

Optional `--qwen-report PFAD_ZUR_REPORT_JSON` (bestehender `football-review`-Report derselben Analyse) ergänzt die visuellen Entscheidungen für exakt dieselben Szenen. Ohne `--indices` werden die Kandidaten aus dem angegebenen Qwen-Report übernommen, sonst alle gespeicherten Kandidaten. `--full-timeline` ergänzt eine kandidatenunabhängige Suche im gesamten Trackingcache. Es handelt sich nicht um eine Messung der tatsächlichen Erkennungsqualität ohne manuelle Sichtprüfung.

Für bessere Ballbeobachtungen zusätzlich `--source PFAD_ZU_DEN_ORIGINALVIDEOS` angeben. Dann werden in den ausgewählten Szenen die gespeicherten Frames mit Full-Frame- und überlappender Kachel-Ballerkennung erneut geprüft. Die ursprüngliche Ballspur und die ergänzte Spur werden separat ausgewertet; die Torwartidentität bleibt unverändert. `--ball-model PFAD_ZU_WEIGHTS` ist optional (Standard `yolo11s.pt`). Die Quelldateien müssen mit dem gespeicherten Manifest übereinstimmen. Rechenzeit kann deutlich steigen, aber es findet keine vollständige Neuanalyse statt.

Report: `debug/math_review/run_*/report.json`. `motion_supported` bezeichnet einen mathematisch gestützten Bewegungsvorschlag, keinen sicher nachgewiesenen Ballkontakt. `unknown` ist kein Negativurteil. `observed_no_contact` setzt durchgehende zuverlässige Ball-/Keeper-Sichtbarkeit und deutlichen Abstand voraus. Gegentore, Ecken und andere Situationen ohne Kontakt werden von diesem Vergleich nicht entschieden. Produktion und Qwen bleiben unverändert, bis die Qualität des Vergleichspfads am Video geprüft wurde.

## 0.16.44 – Globale Ballbahn und Diagnosevideo

Im Projektordner in PowerShell mit aktivierter virtueller Umgebung:

```powershell
$out = "C:\videoanalyse\MEIN_SPIEL"
$src = "C:\videorohdaten\MEIN_SPIEL"
goalkeeper-highlights math-review $out --indices 1 16 29 --source $src --diagnostic-video
```

Die Nummern sind Beispiele für die gespeicherten Kandidaten. Optional ergänzt
`--qwen-report "PFAD_ZUM_FOOTBALL_REVIEW_REPORT"` die früheren visuellen
Entscheidungen. Quelle, Kandidaten und Zeitbereiche müssen übereinstimmen.
Qwen wird dabei nicht gestartet. Ohne `--source` funktioniert der reine
Trackingvergleich weiterhin, dann ohne Kamerakorrektur und Video.

Beim ersten Lauf mit Quelle werden die Ballmessungen und die geschätzte
Kameraverschiebung je Fenster in `debug/math_ball_cache` gespeichert.
Der alte 0.16.43-Bericht enthält dafür zu wenig Rohdaten. Bei gleichem
Quellpfad, Dateigröße, Änderungszeit, Modell und Zeitfenster genügt danach
derselbe Aufruf. Der Cache spart die YOLO-Nachdetektion. Für die Videoausgabe
werden die Originalbilder erneut gelesen. Mit `--refresh-cache` wird neu
gemessen. Nur vollständige Scans werden wiederverwendet.

Unter `debug/math_review/run_*` liegen report.json und optional stumme
`trajectory_*.mp4`. Grün zeigt den gewählten Pfad, Rot die übrigen
Ballkandidaten, Blau die ausgewählte Torwartposition. Die Zeit bezieht sich
auf die gesamte Aufnahme. Die Linie endet bei größeren Lücken.
`global_cached` und `global_native` ergänzen die bisherigen Auswertungen
`math` und `math_native`. Der Pfad enthält Originalbildkoordinaten, die
Bewegungsanalyse nutzt verschiebungskorrigierte Bildkoordinaten.
`comparison` enthält auch die Qwen-Fensterzahlen, sofern angegeben.

`original_only` erhält bisherige Hinweise separat, wenn die Fusion sie
nicht bestätigt. Die Zustandsfolgen sind Hypothesen. Kurze Verdeckungen
werden gekennzeichnet und zählen nicht als beobachtete Kontrolle.
`unknown` lässt die Szene offen. Die Schätzung kompensiert Translation,
keinen Zoom oder Kameraschnitt. Es gibt keine automatische Änderung der
Produktionsclips oder Entscheidung über Ecken und Tore ohne Kontakt.

## 0.16.45 – Torverteidigung, Raumverteidigung, Spielaufbau und Standards

Der optionale Testlauf durchsucht den vollständigen Trackingcache jeder Quelle.
Die bisherigen Kandidaten begrenzen nur die zusätzliche hochauflösende
Ballsuche und die Diagnosevideos. Die vier Kategorien können sich überlappen.

```powershell
$out = "C:\videoanalyse\MEIN_SPIEL"
$src = "C:\videorohdaten\MEIN_SPIEL"
goalkeeper-highlights math-review $out --source $src --calibrate --indices 1 16 29 --diagnostic-video --review-clips
```

Die Nummern sind Beispiele. Ohne Auswahl (oder vorgegebenen Qwen-Bericht)
werden mit `--source` alle bisherigen Kandidaten nativ geprüft. Für einen
schnellen Vergleich mit früheren Ergebnissen ergänze
`--qwen-report "PFAD_ZU_FOOTBALL_REVIEW\report.json"`. Nur passende
Kandidatenfenster werden verglichen. Es wird kein Qwen-Modell geladen.

### Kamera einrichten

`--calibrate` startet die vier Kategorien und zeigt das erste Bild je Datei.
Unter Windows passt sich das Fenster der Arbeitsfläche des Hauptmonitors an.
Die Leiste unter dem Video zeigt den aktuellen Schritt, Hinweise und Tasten.
Klicks auf die Leiste setzen keine Punkte.

Für eine feste Weitwinkelkamera hinter dem Tor gilt folgende Reihenfolge.
Links und rechts beziehen sich auf das Bild.

1. **Tor (gelb)** – linken Pfostenfuß, Mitte der weißen Torlinie am Boden und
   rechten Pfostenfuß anklicken. Danach die Latte links, mittig und rechts
   markieren. Die Mittelpunkte auf den tatsächlich gebogenen Linien wählen.
2. **Strafraum (16-m-Raum, blau)** – die vom Tor entfernte Vorderlinie links, mittig und
   rechts markieren. Dann je einen Punkt auf der linken und rechten Seitenlinie
   in Richtung Kamera wählen. Unsichtbare Seiten einzeln mit S überspringen.
3. **5-m-Raum (grün)** – dieselben Schritte für den Fünfmeterraum wiederholen.
4. Den Elfmeterpunkt markieren und mit Enter bestätigen. Die Eckfahnen dürfen
   außerhalb des Bildes liegen. Vorhandene Profile bleiben gültig.

Die grüne Vorderlinie des Fünfmeterraums liegt zwischen Torlinie und
Elfmeterpunkt. Beim Bewegen der Maus erscheint eine Vorschau. Ein roter Ring
zeigt eine ungültige Position. Ein abgelehnter Klick zählt nicht und die
bisherigen Flächen bleiben sichtbar. Erneut klicken oder mit Z den letzten
angenommenen Punkt zurücknehmen. R beginnt neu, Enter bestätigt, Esc bricht ab.
Bei unveränderter Kameraposition und identischem Bildausschnitt übernimmt K
die Punkte der vorigen Datei. Vor dem Bestätigen die Vorschau prüfen.

Vorschau und Auswertung verwenden dieselben Kurven. Die Tiefenschätzung
berücksichtigt den lokalen Verlauf der Bodenlinien. Ausgelassene Seiten
werden zum Bildrand hin angenähert. Das Videobild bleibt unverändert.
Alte Vierpunktprofile bleiben lesbar. Für die Kurven einmal neu kalibrieren.

Die Kalibrierung liegt in `pitch_calibration.json` im Analyseordner.
Für spätere Durchläufe `--calibrate` durch `--four-categories` ersetzen.
Ein reiner Cache-Test aller Quellen ohne YOLO, Videoausgabe und Qwen läuft mit

```powershell
goalkeeper-highlights math-review $out --four-categories
```

### Ergebnis prüfen

In `debug/math_review/run_*/report.json` enthält `football.sources` die
Messungen und Vorschläge je Datei. `football.comparison` umfasst alle
bisherigen Kandidaten, fehlende Qwen-Werte sind null. `football.counts`
zählt Schnittvorschläge pro Kategorie, keine bestätigten Treffer.
Die bisherige Heuristik bleibt bei fehlenden Belegen als Rückfall erhalten.
`--review-clips` erzeugt eigene H.264-Clips in `review_clips` einschließlich
der noch unbestätigten Vorschläge. `--diagnostic-video` zeigt kalibrierte
Zonen, zeitliche Kategorien und Filtergründe. Beide Optionen benötigen
`--source`. Bestehende Produktionsclips und Entscheidungen bleiben erhalten.

- A sucht schnelle, zum Tor gerichtete Bahnen, mögliche Paraden, Fehlschüsse,
  Aluminiumtreffer und mögliche Torlinienüberquerungen. Die Projektion im
  Einzelkamerabild beweist kein Tor.
- B sucht seitliche Hereingaben, Vorstöße und Aktionen unter Gegnerdruck.
  Die Rollen anderer Spieler bleiben ohne Mannschaftszuordnung unsicher.
- C sucht Ballannahme, Ballführung und Abgabe. Die Unterscheidung zwischen
  Abwurf, Pass, Abschlag und Abstoß beruht auf Höhen- und Bewegungsindizien.
- D wertet ruhende Bälle vor dem Hintergrundfilter, Aufstellung und Ausführung
  aus. Fehlende Ballmessungen können Standards verdecken. Eine
  Torwartberührung ist keine Voraussetzung.

Die Geometrie ist eine Bildnäherung. Kamerabewegungen, unsichtbare Linien
und fehlende Ballspuren begrenzen die Aussagekraft. Die Position eines
ruhenden Balls oder einer Person allein reicht für keine Standardentscheidung.

### Bewegungsabläufe mit gespeicherter Kalibrierung prüfen (0.16.49)

Für einen Vergleich mit der ergänzenden Ballsuche denselben Analyseordner,
dieselben Quelldateien und dieselben Szenennummern wie beim letzten Lauf wählen.

```powershell
goalkeeper-highlights math-review $out --source $src --four-categories --indices 1 16 29 --diagnostic-video --review-clips
```

Der Lauf nutzt vorhandene Messungen aus `debug/math_ball_cache` bei passendem
Cache-Schlüssel. Fehlende Messungen werden für die ausgewählten Fenster ergänzt.
Ohne Quelle reicht `goalkeeper-highlights math-review $out --four-categories`
für die gespeicherten Standardspuren. Dabei können kurze Kontakte fehlen.

In `report.json` stehen unter `scenes[].football_cached` und bei ergänzender
Suche unter `scenes[].football_native` jeweils die folgenden Angaben.

- `decisions` enthält je Kategorie Vorschläge und bei fehlendem Vorschlag die
  Gründe. `phase_order_or_timing` bedeutet, dass die zeitliche Folge nicht passt.
- `bridges` enthält die Zeitpaare plausibel verbundener Spuren bis 0,45 Sekunden.
  In Lücken werden keine Ballpositionen oder Kontakte ergänzt.
- `phase_counts` zählt Indizien und Messfenster, keine eindeutigen Spielaktionen.
- `events` trennt Annahme mit Abgabe, Hereingabe, mögliche Klärung und Fangen.
  Spielerrollen und Ballkontakte bleiben visuell zu prüfen.

Die Gesamtübersicht kombiniert den quellweiten Scan und die ergänzenden
Suchfenster. `cached_decisions` je Quelle bezieht sich allein auf den Scan.

### Aktionsschnitt testen (0.16.50)

`--action-review` aktiviert die vier Kategorien mit neuer Auswahl und neuem
Schnitt. Voraussetzung sind die gespeicherte Kalibrierung, die vorhandene
Analysedatenbank und für den Clip-Export die unveränderten Quellen.

```powershell
goalkeeper-highlights math-review $out --source $src --action-review --review-clips
```

Ohne `--indices` werden alle Kandidaten berücksichtigt. Vorhandene passende
Ballmessungen werden wiederverwendet. `--diagnostic-video` ist optional.
Im neuen Lauf unter `debug/math_review` stehen die Vorschläge in `review_clips`
und bisherige Clips ohne bestätigte Aktion in `uncertain_clips`. Nummern ändern
sich beim Teilen und Zusammenführen. Zum Vergleich die Zeitbereiche und
`heuristic` in `football.sources[].proposals` verwenden. `baseline_proposals`
enthält die bisherige Planung, `held_events` zurückgestellte Einzelereignisse
mit Begründung und `uncertain` die separat exportierten Kontrollclips.

Der Schnitt orientiert sich an Ballannahme, Abgabe und Folgeaktion. Eine
längere Unterbrechung kann mehrere Clips ergeben. Überlappender Vor- und
Nachlauf wird zwischen unabhängigen Aktionen geteilt. Die zeitliche Nähe
allein belegt weder Ballbesitz noch einen ausgeführten Standard. Ohne
Eckmarkierung bleiben hohe seitliche Hereingaben in einen dicht besetzten
Strafraum mögliche Ecken. Pfiffe und unsichtbare Auslinien können aus
der Bildgeometrie nicht zuverlässig erkannt werden.

### Vollständigkeit mit --score-review prüfen (0.16.51)

Der optionale Modus ergänzt die Aktionsauswahl um eine durchgehende Bewertung
je Quelldatei. Er nutzt vorhandenes Tracking und die gespeicherte Kalibrierung.

```powershell
goalkeeper-highlights math-review $out --source $src --score-review --review-clips --diagnostic-video
```

Ohne Quelle funktioniert `goalkeeper-highlights math-review $out --score-review`
mit den normalen Trackingdaten. Für die dichtere Ballsuche im Cache, zusätzliche
Suchfenster und den Videoexport ist die Quelle erforderlich. Auch mit
`--indices` läuft die Suche außerhalb der ausgewählten Fenster über das Spiel.
Zusätzliche Messungen werden im Ballcache gespeichert. Ein erneuter Lauf mit
denselben Eingaben verwendet sie wieder.

In `report.json` enthält `football.sources[].score_timeline` pro gespeichertem
Frame Zeit in Sekunden, Torgefahr, Torwartinteraktion, Spielsituation und
deren Maximum. Die Werte von 0 bis 100 sind keine Prozentangaben. Null kann
auch fehlende Messungen bedeuten. 35 merkt eine Szene vor, 55 eröffnet einen
Vorschlag. Drei Sekunden unter 25 beenden die Phase. Fünf Sekunden Vorlauf
und vier Sekunden Nachlauf werden bei zusammenhängenden Aktionen erweitert
und bei unabhängigen Nachbarclips gekürzt.

`action_proposals` zeigt den Vergleichsstand. In `proposals` kennzeichnet
`score_only` zusätzliche Vorschläge, auch im Dateinamen durch `score`.
`search_windows` und `extra_searches` zeigen geplante und ausgeführte Zusatzsuchen.
Die Diagnosevideos `score_*.mp4` zeigen den Verlauf pro Vorschlag.
Unklare Kategorien verhindern keinen Clip. Nahe oder hoch fliegende Bälle
können in der Kameraprojektion täuschen. Auch bereits aussortierte Szenen
können wieder erscheinen.

### Torwartzuordnung und Spielkontext prüfen (0.16.52)

Für einen Vergleich mit vorhandenen Analysedaten denselben Ausgabeordner und
denselben Quellordner wie bei der ursprünglichen Analyse verwenden. Die
gespeicherte Kalibrierung bleibt gültig. Ein Aufruf verarbeitet alle Dateien
im Manifest in ihrer ursprünglichen Reihenfolge.

```powershell
goalkeeper-highlights math-review $out --source $src --score-review --review-clips --diagnostic-video
```

Der Lauf liest die SQLite-Datenbank unverändert ein. Er nutzt vorhandene
Ballmessungen erneut und sucht nur bei fehlendem oder ungültigem Cache im
jeweiligen Fenster nach Bällen. Es gibt keinen neuen vollständigen
Trackinglauf und keine Qwen-Auswertung. Ohne `--source` stehen die dichteren
Ballmessungen und der Videoexport nicht zur Verfügung.

- Die Torwartzuordnung wird in jeder Datei separat geprüft. Kurze Sprünge
  werden anhand der Position und der sichtbaren Körperhöhe bewertet. Längere
  Korrekturen erfordern eine durchgehend gemessene Person und wiederholte
  Bestätigungen davor und danach. Es werden keine Personen hinzuerfunden.
- Direkte Pässe und kontrollierte Ballannahmen zählen auch außerhalb des
  Strafraums und ohne anschließendes Weiterspielen. Die Anwendung wertet
  keinen Schiedsrichterpfiff aus.
- Eine Klärung durch einen Feldspieler ohne weitere Gefahr oder die Vorbereitung eines Standards
  kann trotz hohem Rohwert in `uncertain_clips` landen. Ausgeführte
  Hereingaben, Torgefahr und Torwartaktionen werden gesondert geprüft.
  Bei verdecktem Ball kann eine deutliche Torwartbewegung im besetzten
  Strafraum den Vorschlag erhalten.
- Jeder Lauf schreibt einen eigenen Ordner unter `debug/math_review`.
  `review_clips` enthält die Auswahl, `uncertain_clips` die Prüffälle.
  Für den Vergleich zwischen Läufen die Quelldatei und Zeit verwenden,
  da sich die laufenden Clipnummern ändern können.
- `football.sources[].identity_review` in `report.json` enthält die Anzahl
  geänderter Frames und die Zeitintervalle mit ursprünglicher und verwendeter
  Track-ID. Die Diagnosevideos zeigen beide IDs, Konfidenz und Entscheidungsgrund.
  Bei beidseitig gestützten Korrekturen wird der kleinere verfügbare
  Konfidenzwert der beiden Randbeobachtungen angezeigt. Ein Fragezeichen
  kennzeichnet einen unbekannten Wert. `selection_reason` erklärt die Auswahl,
  `score_timeline` bleibt zum Vergleich vor der Kontextprüfung erhalten.

### Torwartreaktionen und Vergleich mit dem letzten Lauf (0.16.53)

Der bisherige Aufruf mit `--score-review` genügt. Für den Vergleich mit einer
dichten Ballsuche erneut `--source` angeben und den bisherigen Ausgabeordner
beibehalten. Jede Quelldatei wird unabhängig über ihre gesamte Länge geprüft,
bevor die Auswahl der Clips erfolgt.

Bei mindestens fünf weiteren Personen im Strafraum (Median im Zeitfenster)
und einer Torwartbewegung um mindestens 0,75 sichtbare Körperhöhen innerhalb
einer Sekunde prüft das Programm die gewählte Ballbahn und alternative
Messungen. Ein bislang ungedecktes Zeitfenster kann eine zusätzliche
Ballsuche auslösen. Eine Ausführung benötigt mindestens drei zusammenhängende
Ballpositionen mit gerichteter Bewegung über mehr als 7,5 % der im Bild
gemessenen Torbreite in 0,1 bis 0,5 Sekunden. Hohe Flugbälle dürfen oberhalb
der Bodenmarkierungen verlaufen.

Treffen alle drei Hinweise zusammen, erhält die Spielsituation 90 Punkte.
`reactive_delivery_candidate` ist ein Vorschlag der Kategorie D, auch ohne
Torwartkontakt. Ob ein Freistoß, eine Ecke oder eine andere Hereingabe zu
sehen ist, bleibt offen. Im Report zeigt
`football.sources[].reaction_review.combined_events` die Messwerte und die
verwendete Bahn (`selected` oder `alternative`).

`football.previous_review` vergleicht den Lauf automatisch mit dem letzten
erfolgreichen Score-Review desselben Ausgabeverzeichnisses mit gleicher
Quellzeitleiste, demselben Messmodus und denselben Kandidatenindizes.
Die Zuordnung erfolgt nach Quelldatei und Aktionszeit mit 0,25 Sekunden
Toleranz, ohne Vor- und Nachlauf. `retained` ordnet alte und neue Clipnummern
einander zu, `added` enthält neue Vorschläge. Unter `lost` stehen entfallene
Vorschläge (`missing`) sowie in die Prüfliste verschobene Szenen (`demoted`
mit `uncertain_ids`). Zeiten unter `local_start` und `local_end` beziehen sich
auf die jeweilige Quelldatei. Ohne passenden Vorlauf erscheint
`no_comparable_run`. Eine Änderung der Auswahl allein sagt noch nichts über
die tatsächliche Qualität einer Szene aus.
