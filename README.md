# n100-yoloism

Personen-, Posen- und Objekterkennung mit USB-Webcam auf einem **Intel N100 mit Ubuntu**. Die Ergebnisse gehen per Websocket an andere Rechner (z. B. vMix-PCs). Ein Raspberry Pi (3B/3B+, 64-bit) wird weiterhin unterstützt.

**Stand:** Schritt 1 (Erkennung und Websocket) und Schritt 2 (Analyse-Webseite). Danach folgen das Mikrofon-Modell und die Glow-Ausgabe über HDMI.

## Wie es funktioniert

```
USB-Webcam ──MJPEG──▶ Grabber-Thread ──neuestes Bild──▶ YOLO11n-pose (OpenVINO oder NCNN) ──▶ Tracker + Glättung ──▶ Websocket /ws
```

- **Immer das neueste Bild:** Ein Thread holt ständig Bilder von der Kamera, dekodiert aber nur das, was die Erkennung gerade braucht. So entsteht keine Warteschlange mit alten Bildern und keine verschwendete CPU-Zeit.
- **Zwei Backends:**
  - **OpenVINO** für Intel. Läuft auf der iGPU (`--device GPU`, Standard) oder der CPU (`--device CPU`). Auf der iGPU bleibt die CPU frei für Kamera-Dekodierung und später den Glow. Farbumwandlung und Normierung laufen im Modell selbst.
  - **NCNN** für den Raspberry Pi (ARM). Es läuft auch auf x86, ist dort aber langsamer.
- **16:9-Eingabe:** Die Modelle sind rechteckig exportiert statt quadratisch, so wird keine Rechenzeit für schwarze Balken verschwendet.
  - OpenVINO: 416x256, 640x384 (Standard) und 960x544.
  - NCNN: 320x192 (Standard auf dem Pi), 416x256 und 640x384.
- **Tracker:** Jede Person behält ihre `id` über mehrere Bilder. Ein One-Euro-Filter glättet das Zittern der Boxen und Gelenkpunkte, ohne bei schnellen Bewegungen nachzuhängen. Die Erkennung selbst bleibt davon unberührt, und mit `--no-smooth` werden die Rohwerte gesendet.

## Installation auf dem N100 (Ubuntu)

```bash
sudo apt-get install -y git
git clone https://github.com/chmee-phreekz/n100-yoloism.git
cd n100-yoloism
bash scripts/install_ubuntu.sh
```

Danach einmal ab- und wieder anmelden, damit die Gruppen `video` (Webcam) und `render` (iGPU) greifen. Am Ende zeigt das Skript die OpenVINO-Geräte an. Dort sollte `GPU` auftauchen. Fehlt es, fehlt der Intel-Compute-Treiber: `clinfo` zeigt dann keine Intel-Plattform.

Der erste Start auf der iGPU dauert einige Sekunden, weil die Kernels kompiliert werden. Danach liegen sie in `~/.cache/yoloism-ov`, und spätere Starts sind schnell.

## Installation auf dem Raspberry Pi

Image: **Raspberry Pi OS Lite (64-bit)**. Dann wie oben klonen und `bash scripts/install_pi.sh` ausführen. Auf dem Pi wird automatisch NCNN mit 320x192 verwendet.

## Benchmark: Welche Modellgröße?

Stell dich vor die Kamera und starte:

```bash
.venv/bin/python scripts/benchmark.py --source 0 --seconds 15
```

Der Benchmark testet alle Modelle, bei OpenVINO jeweils auf iGPU und CPU (`--device GPU` oder `--device CPU` schränkt das ein). Ausgegeben werden pro Modell die Erkennungen pro Sekunde, die Rechenzeit sowie der Anteil der Bilder, in denen eine Person gefunden wurde, mit mittlerer Konfidenz. Kleinere Modelle sind schneller. Wenn Trefferquote oder Konfidenz deutlich sinken, ist die Größe zu klein für eure Bühne (z. B. Personen weit hinten). Mit `--threads 4 --threads 3` lassen sich auch Thread-Zahlen vergleichen.

Hinweis: Die Kamera liefert meist 30 fps, mehr Erkennungen pro Sekunde sind dann nicht möglich. Für 60 fps `--fps 60` setzen, sofern die Webcam das in der gewählten Auflösung kann (`v4l2-ctl --list-formats-ext`).

Auf dem Pi zeigt die letzte Zeile zusätzlich `throttled`. Alles außer `0x0` heißt Unterspannung oder Überhitzung, die Werte sind dann zu schlecht.

## Starten

```bash
.venv/bin/python -m yoloism --source 0
# oder gezielt:
.venv/bin/python -m yoloism --source 0 --model models/openvino/yolo11n-pose_960x544 --device GPU --fps 60
```

| Adresse | Inhalt |
|---|---|
| `ws://<pi>:8765/ws` | Erkennungsstrom (JSON) |
| `http://<pi>:8765/stats` | aktuelle Werte (fps, Latenz) |
| `http://<pi>:8765/` | Analyse-Webseite |

### Objekterkennung statt Pose

```bash
.venv/bin/python -m yoloism --source 0 --task detect
.venv/bin/python -m yoloism --source 0 --task detect --classes "person,cell phone,bottle"
```

`--task detect` nutzt YOLO11n mit den 80 COCO-Klassen (Person, Handy, Flasche, Stuhl, Laptop usw.). Dann werden keine Gelenkpunkte gesendet, aber jedes Objekt hat seine Klasse in `cls`. Mit `--classes` sendest du nur die genannten Klassen. Die gültigen Namen stehen im `hello` unter `classes` oder in `models/openvino/yolo11n_640x384/metadata.yaml`. Ein Mikrofon ist in COCO nicht enthalten, dafür kommt später das eigene Modell.

Modelle stehen in denselben Größen bereit wie bei der Pose: `models/openvino/yolo11n_*` und `models/ncnn/yolo11n_*`.

Wichtige Optionen: `--device` (GPU, CPU, AUTO), `--width/--height/--fps` für das Kameraformat (Standard 1280x720 bei 30 fps; FullHD bringt der Erkennung nichts und kostet Dekodierzeit), `--conf` für die Mindest-Konfidenz, `--threads` und `--port`. Alle Optionen zeigt `--help`.

Zum Testen ohne Kamera geht auch eine Videodatei oder ein Bild: `--source test.mp4`.

## Analyse-Webseite

Im Browser eines beliebigen Rechners im Netz `http://<pi>:8765/` öffnen. Die Seite verbindet sich automatisch mit dem Pi, die Adresse lässt sich oben ändern (z. B. für einen anderen Pi).

- **Virtuelle 16:9-Fläche** mit Boxen, Tracking-ID, Skelett, Gelenkpunkten (Deckkraft = Konfidenz) und optionaler Spur des Mittelpunkts.
- **Leistung:** Erkennungs-fps, Kamera-fps, Inferenzzeit, Latenz, übersprungene Kamerabilder und eine Kurve über die letzten 60 Sekunden.
- **Objekttabelle**, und ein Klick auf eine Zeile oder Box zeigt alle 17 Gelenkpunkte mit Konfidenz.
- **Kamerabild** legt das Webcam-Bild unter Boxen und Skelett, mit wählbarer Auflösung (640 bis 1920 px Breite) und Helligkeit. Es ist genau das Bild, auf dem die Erkennung lief, also exakt synchron zu den Boxen. Der Server kodiert das JPEG nur, solange mindestens ein Browser es eingeschaltet hat, und zwar in einem eigenen Thread, damit die Erkennung nicht wartet. Andere Websocket-Empfänger (vMix usw.) bekommen weiterhin nur JSON.
- **Pause** friert die Anzeige ein. **Aufnahme** sammelt alle Nachrichten und lädt sie beim zweiten Klick als `.jsonl` herunter, zum späteren Auswerten.

Die Seite braucht kein Internet, alles ist in `web/index.html` enthalten.

## Websocket-Format

Alle Koordinaten sind auf **0..1** normiert (bezogen auf das Kamerabild), damit sie unabhängig von der Auflösung sind. Für FullHD einfach `cx * 1920`, `cy * 1080` usw. rechnen.

Nach dem Verbinden kommt einmal `hello`:

```json
{"type": "hello", "version": 1, "model": "yolo11n-pose_640x384 (openvino/GPU)",
 "task": "pose", "classes": ["person"],
 "source": {"w": 1280, "h": 720},
 "keypoints": ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
               "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
               "left_knee", "right_knee", "left_ankle", "right_ankle"],
 "skeleton": [[5, 6], [5, 7], ...]}
```

Danach kommt pro erkanntem Bild ein `frame`:

```json
{"type": "frame", "seq": 109, "ts": 1764614803.284,
 "stats": {"det_fps": 4.1, "cam_fps": 30.0, "infer_ms": 230.5, "total_ms": 236.0, "latency_ms": 240.2},
 "objects": [
   {"id": 1, "cls": "person", "conf": 0.858,
    "cx": 0.5216, "cy": 0.6358, "w": 0.7079, "h": 0.7117,
    "kpts": [[0.5542, 0.4903, 0.916], ...]}
 ]}
```

| Feld | Bedeutung |
|---|---|
| `seq` | Bildnummer der Kamera; Lücken zeigen übersprungene Bilder |
| `ts` | Unix-Zeit der Bildaufnahme in Sekunden |
| `id` | Tracking-ID, bleibt für dieselbe Person gleich |
| `cx, cy, w, h` | Mittelpunkt, Breite und Höhe der Box |
| `cls` | Klassenname, z. B. `person` oder `cell phone` |
| `kpts` | nur bei `task: pose`: 17 Gelenkpunkte `[x, y, Sichtbarkeit]` in der Reihenfolge von `keypoints` |
| `stats.latency_ms` | Zeit von der Aufnahme bis zum Senden |

Optional kann ein Client das Kamerabild anfordern: `{"type": "video", "enabled": true, "width": 960, "quality": 70}` senden. Dann kommt vor jedem `frame` eine Binärnachricht mit dem JPEG genau dieses Bildes. Mit `"enabled": false` wird es wieder abgeschaltet.

Ist kein Mensch im Bild, kommt trotzdem ein `frame` mit leerem `objects`, damit Empfänger wissen, dass der Strom läuft.

## Eigene Modelle exportieren (am PC)

```bash
pip install ultralytics
python scripts/export_models.py --weights best.pt --name mic --format openvino --sizes 640x384
python scripts/export_models.py --weights best.pt --name mic --format ncnn --sizes 320x192
```

## Lizenz-Hinweis

Die YOLO11-Gewichte und Ultralytics stehen unter AGPL-3.0. Für den eigenen Einsatz ist das unproblematisch. Wer die Software an Dritte weitergibt oder als Dienst anbietet, muss den Quellcode offenlegen oder eine Ultralytics-Lizenz erwerben.
