# Goalkeeper Highlights Studio

**Version 0.16.6 (V16.0.6)**

Lokale CLI-Anwendung zur automatischen Erkennung und Erstellung von Torwart-Highlights aus Fußballvideos. Die Pipeline kombiniert YOLO11 (Ultralytics), ByteTrack, eine zeitbasierte Ereignislogik, SQLite, FFmpeg und optional Qwen-Vision-Modelle.

## Hauptfunktionen

- **Objekterkennung & Tracking**: Nutzt YOLO11 (Standard: `yolo11s.pt`) und ByteTrack für präzises Personen- und Ball-Tracking.
- **Automatische Torwart-Erkennung**: Logische Torwart-Identität über wechselnde Track-IDs hinweg, basierend auf Evidenz (Trikot, Position, Bewegung, Ballkontakte).
- **Ereignis-Engine**: Erkennt automatisch Paraden, Abfangen von Flanken, Faustabwehr, Klärungsaktionen und Spielaufbau.
- **Intelligentes Merging (v0.13.10)**: Verhindert fragmentierte Clips durch Zusammenführung zusammengehöriger Aktionen (2,5s Fenster oder Ballbesitz-Flow).
- **Dynamisches Clipende (v0.13.10)**: Verlängert Clips nach Ballbesitz automatisch bis zum Abschlag oder Abwurf.
- **Kandidaten-Routing**: Effiziente Vorfilterung (HIGH/MEDIUM/LOW) zur Optimierung der (optionalen) KI-Bewertung.
- **Recovery-Pass**: Zusätzlicher Durchlauf zur Erkennung möglicherweise übersehener Aktionen.
- **Clip-Erstellung**: Automatischer Schnitt und Zusammenbau der Highlights mit FFmpeg.
- **Umfangreiche Berichte**: HTML-Reports mit eingebetteten Videos (HTML5-Player), SQLite-Datenbank und JSON/CSV-Exporte.
- **Diagnose**: Automatisches Debug-Paket (`goalkeeper_highlights_debug_v0.15.4.zip`) für detaillierte Fehleranalysen ohne Videodateien.

## V15.0.4: Boundary-Finishing und Diagnostic-Fallbacks

V15.0.4 stabilisiert die verbleibenden Grenzen aus dem V15.0.3-Realtest: stationäre Keeper-Control-Distributionen erhalten einen längeren sichtbaren Abschluss (auch über nahtlose Quelldateigrenzen), Strong-Release- und starke gemergte Catch/Control-Aktionen erhalten gezielte zusätzliche Tails. Breite Diagnostic-Recovery- und Diagnostic-Clearance-Merges besitzen nun produktionssichere Trigger-/Action-Fallbacks, wenn absorbierte Child-Kandidaten beim finalen Clip-Planning nicht mehr vorhanden sind. Bereits validierte Restart-Control- und Recovery-Reject-Entscheidungen bleiben unverändert.

## V15.0.3: Stabilisierung der Aktionsgrenzen

V15.0.3 stabilisiert die im vollständigen V15.0.2-Sichtungslauf auffälligen Clipgrenzen: unreleased Keeper-Control-Distributionen bleiben bis zum sichtbaren Ende der Aktion erhalten, Strong-Release- und Merge-Tails werden gezielt verlängert, lange Restart-Control-Aktionen werden nicht mehr vor ihrem beobachteten Aktionsende gekappt und breite Diagnostic-Recovery-Merges auf den stärksten konkreten Child-Event fokussiert. Zusätzlich benötigt der reine Keeper-Dynamics-Recovery-Rescue nun bestätigende Kontakt-, Ballbesitz- oder Distanz-Evidenz, um Motion-only False Positives zu verhindern.

## V15.0.2: Recovery-Trim-Fix

V15.0.2 korrigiert ausschließlich das Active-Window-Trimming für breit gemergte Sustained-Pressure-Recovery-Highlights. Der spezifische Sustained-Pressure-Rescue-Marker bleibt nun auch nach der erneuten Interaktionsvalidierung des gemergten Kandidaten erhalten, sodass der bereits in V15.0.1 vorhandene 22-Sekunden-Trim tatsächlich angewendet wird. Erkennung, Acceptance-Regeln und die übrigen V15/V15.0.1-Fixes bleiben unverändert.

## V15.0.1: gezielte Validierungsfixes

V15.0.1 behebt drei im V15-Validierungslauf verbliebene Randfälle: Bootstrap-Recovery am Videoanfang kann mit konservativer Evidenz akzeptiert werden, ein Distribution-Minimum-Tail darf bei nahtlos aufeinanderfolgenden Kamera-Dateien die Dateigrenze um den benötigten Rest überqueren, und breit gemergte Sustained-Pressure-Recovery-Clips werden auf das aktive 22-Sekunden-Fenster zugeschnitten.

## V15: Recovery- und Aktionsgrenzen

V15 baut auf der V14-Exportpipeline auf und verbessert gezielt die Erkennung aus dem Validierungsspiel: Aktionen während des Keeper-Bootstraps können aus bereits gespeicherten Detections nachträglich recovered werden, schwache Recovery-Overrides werden blockiert, Catch/Control→Distribution erhält einen konservativen Rescue-Pfad und akzeptierte Distributionen behalten mindestens 2,5 s sichtbaren Kontext nach dem erkannten Aktionsende. Die V14-Separatoren und `--rebuild-highlights-only` bleiben unverändert.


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

## Verifizierter 0.13.33-Follow-up-Stand

Version 0.13.33 dokumentiert die aufeinander aufbauenden Follow-up-Änderungen aus den Root-Patches `v13.1` bis `v13.7.3` mit Fokus auf robustere Szenenabgrenzung und weniger Fehlakzeptanzen bei unveränderter Event-/Threshold-/Recovery-Grundlogik.

- Catch/Control und klar später folgende Distributionen können gezielt in zwei Highlights getrennt werden (`internal_phase_gap_split`), inklusive dedizierter Boundary-Parameter statt pauschaler globaler Fenster.
- Der Split bleibt kontextsensitiv: kompakter Forward-Leading-Context für eine direkt folgende stärkere Keeper-Aktion wird nicht getrennt, sondern weiter in den Folgekandidaten absorbiert.
- Neue False-Positive-Guards in der Interaktionsvalidierung verwerfen schwache Distribution-/Merged-Control-Signaturen sowie unplausibel lange statische Kontrollphasen konsistenter.
- V13.7.3 ergänzt einen Phase-Context-Rescue, damit diese Guards valide, in kohärente Catch-Phasen eingebettete schwache Übergangssignale nicht fälschlich verwerfen.
- Restart-/Recovery-getriebene Distributionen erhalten kompaktere Core-Fenster; starke kontrollierte Releases können einen kleinen zusätzlichen Tail behalten, ohne dass nachfolgende Trimmregeln dies wieder überschreiben.
- Boundary-/Merge-Regeln wurden durch zusätzliche Regressionstests abgesichert; Test-Fixture-Korrekturen (`v13.7.2`) stellen reproduzierbare Assertions sicher.
- Debug-Paketname für diesen Stand: `goalkeeper_highlights_debug_v0.13.33.zip`.

## Verifizierter 0.13.32-Referenzstand

Version 0.13.32 schließt die aktuelle Qualitäts-Stabilisierungsrunde auf dem Referenzmaterial ab. Die ersten 20 chronologischen Clips/Candidates wurden manuell gegen das Video geprüft und bilden die neue fachliche Baseline.

- Distribution-/Clearance-Clips behalten bei kompakten Action-Cores einen kleinen Preparation-Pre-Roll; die korrigierten Fälle 8 und 10 starten rund 2 Sekunden vor der eigentlichen Ausführung.
- Ein konservativer Neighbor-Context-Recovery-Rescue kann einen plausiblen `recovery_uncovered_activity`-Candidate retten, ohne die Vergleichsfälle `diagnostic-recovery-0004` und `diagnostic-recovery-0005` zu akzeptieren. Der verifizierte Recovery-Clip endet als kompaktes 11-Sekunden-Fenster.
- Sehr lange, stark gemergte `catch_or_control`-Final-Overlap-Phasen werden auf einen relevanten Core begrenzt; der verifizierte Referenzfall liegt bei 24 Sekunden.
- Die Regeln bleiben generalisierbar: keine Candidate-ID-, Clipnummer-, Dateinamen- oder Timestamp-Hardcodings.
- Vollständiger Regressionsteststand: **209 passed, 0 failed**.
- Produktionsbasis bleibt PyTorch FP32 mit OpenCV-Decoder-Prefetch und Packed-Result-Conversion; weitere Mikro-Performancearbeit ist vorerst nachrangig.

Nächster Qualitätsfokus ist die Prüfung der weiteren Clips ab 21 und danach die Validierung mit zusätzlichen, unabhängigen Videos. Künftige fachliche Präferenzen sollen nach Möglichkeit über konfigurierbare Policy-/Boundary-Regeln statt über neue Code-Sonderfälle steuerbar werden.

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
| `--only-last-source` | Analysiert nur die letzte Datei eines Verzeichnisses. |
| `--verbose` | Detaillierte Konsolenausgabe für Diagnosezwecke. |
| `--clip-mode` | `accurate` (bildgenau, Re-Encoding) oder `fast` (Keyframe-Schnitt). |
| `--parallel-jobs` | Anzahl paralleler FFmpeg-Prozesse für den Clip-Export. |
| `--rebuild-highlights-only` | Baut nur `goalkeeper_highlights.mp4` aus vorhandenen Clips neu auf; keine erneute Analyse/Detektion/Klassifikation. |
| `--encoder` | Video-Encoder (z. B. `h264_nvenc`, `libx264`). |
| `--ffmpeg` | Pfad zur FFmpeg-Executable. |
| `--ffprobe` | Pfad zur FFprobe-Executable. |

## Automatische Torwart-Erkennung

In Version 0.13.10 wird der Torwart über eine längere Evidenzphase (bis zu 240 Sekunden) stabil identifiziert:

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

## Debug-Paket

Nach jedem erfolgreichen Lauf wird automatisch ein Debug-Paket erstellt:
`goalkeeper_highlights_debug_v0.15.4.zip`

Dieses Paket enthält **keine Videodateien**, sondern wichtige Diagnosedaten:
- `candidate_pipeline_trace.json`: Komplette Historie aller Kandidaten.
- `candidate_lifecycle.csv`: Tabellarischer Lebenslauf jeder Szene.
- `suspicious_windows.json`: Unversorgte Zeitfenster mit hoher Ball/Torwart-Aktivität.
- `effective_config.json`: Die tatsächlich verwendete Konfiguration.
- `pipeline_summary.json`: Laufzeiten und Statistiken.
- `keeper_reid_events.json`: Protokoll der Torwart-Identitätswechsel.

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

## Roadmap

Geplante Verbesserungen umfassen unter anderem:
- Unterstützung für seitliche Kameraperspektiven.
- Verbesserte Erkennung von 1-gegen-1 Situationen.
- Webbasiertes Interface zur manuellen Nachbearbeitung.

---
*Weitere Informationen finden Sie in den Dateien `AGENTS.md` (Entwicklerrichtlinien) und `CHANGELOG.md`.*

### V16.0.2 keeper identity diagnostics

The debug package contains `debug/keeper_identity_decision_trace.csv` and `.json`.
The `diagnostics.keeper_identity_trace_centers` setting targets match 162_0913;
set it to `[]` after investigation to avoid unnecessary tracing on other matches.

### V16.0.3 safeguards

Pending re-ID hysteresis requires appearance and spatial continuity; it does not bypass confirmation. The weak recovery merge span guard applies only to non-possession recovery chains. Both are configurable.
