# rpi-yoloism

Personen- und Posen-Erkennung auf einem Raspberry Pi 3B mit USB-Webcam. Die Ergebnisse gehen per Websocket an andere Rechner (z. B. vMix-PCs).

**Stand:** Schritt 1 (Erkennung und Websocket) und Schritt 2 (Analyse-Webseite). Danach folgen das Mikrofon-Modell und die Glow-Ausgabe über HDMI.

## Wie es funktioniert

```
USB-Webcam ──MJPEG──▶ Grabber-Thread ──neuestes Bild──▶ YOLO11n-pose (NCNN) ──▶ Tracker + Glättung ──▶ Websocket /ws
```

- **Immer das neueste Bild:** Ein Thread holt ständig Bilder von der Kamera, dekodiert aber nur das, was die Erkennung gerade braucht. So entsteht keine Warteschlange mit alten Bildern und keine verschwendete CPU-Zeit.
- **NCNN statt PyTorch:** NCNN ist für ARM-CPUs optimiert und braucht auf dem 1-GB-Pi nur etwa 150 MB RAM.
- **16:9-Eingabe:** Die Modelle sind auf 320x192, 416x256 und 640x384 exportiert statt quadratisch. Dadurch wird keine Rechenzeit für schwarze Balken verschwendet.
- **Tracker:** Jede Person behält ihre `id` über mehrere Bilder. Ein One-Euro-Filter glättet das Zittern der Boxen und Gelenkpunkte, ohne bei schnellen Bewegungen nachzuhängen. Die Erkennung selbst bleibt davon unberührt, und mit `--no-smooth` werden die Rohwerte gesendet.

## Installation auf dem Pi

Image: **Raspberry Pi OS Lite (64-bit)**. Im Raspberry Pi Imager SSH, Benutzer und WLAN gleich mit einrichten.

```bash
sudo apt-get install -y git
git clone https://github.com/chmee-phreekz/rpi-yoloism.git
cd rpi-yoloism
bash scripts/install_pi.sh
```

Danach einmal ab- und wieder anmelden, damit die Gruppe `video` greift.

## Benchmark: Welche Modellgröße?

Stell dich vor die Kamera und starte:

```bash
.venv/bin/python scripts/benchmark.py --source 0 --seconds 15
```

Ausgegeben werden pro Modell die Erkennungen pro Sekunde, die Rechenzeit sowie der Anteil der Bilder, in denen eine Person gefunden wurde, mit mittlerer Konfidenz. Kleinere Modelle sind schneller. Wenn Trefferquote oder Konfidenz deutlich sinken, ist die Größe zu klein für eure Bühne (z. B. Personen weit hinten). Mit `--threads 4 --threads 3` lassen sich auch Thread-Zahlen vergleichen.

Wichtig: Die letzte Zeile zeigt `throttled`. Alles außer `0x0` heißt Unterspannung oder Überhitzung, die Werte sind dann zu schlecht. Der Pi 3B braucht ein 2,5-A-Netzteil und am besten einen Kühlkörper.

## Starten

```bash
.venv/bin/python -m yoloism --source 0 --model models/yolo11n-pose_320x192
```

| Adresse | Inhalt |
|---|---|
| `ws://<pi>:8765/ws` | Erkennungsstrom (JSON) |
| `http://<pi>:8765/stats` | aktuelle Werte (fps, Latenz) |
| `http://<pi>:8765/` | Analyse-Webseite |

Wichtige Optionen: `--width/--height/--fps` für das Kameraformat (Standard 1280x720 bei 30 fps; FullHD bringt der Erkennung nichts und kostet Dekodierzeit), `--conf` für die Mindest-Konfidenz, `--threads` und `--port`. Alle Optionen zeigt `--help`.

Zum Testen ohne Kamera geht auch eine Videodatei oder ein Bild: `--source test.mp4`.

## Analyse-Webseite

Im Browser eines beliebigen Rechners im Netz `http://<pi>:8765/` öffnen. Die Seite verbindet sich automatisch mit dem Pi, die Adresse lässt sich oben ändern (z. B. für einen anderen Pi).

- **Virtuelle 16:9-Fläche** mit Boxen, Tracking-ID, Skelett, Gelenkpunkten (Deckkraft = Konfidenz) und optionaler Spur des Mittelpunkts.
- **Leistung:** Erkennungs-fps, Kamera-fps, Inferenzzeit, Latenz, übersprungene Kamerabilder und eine Kurve über die letzten 60 Sekunden.
- **Objekttabelle**, und ein Klick auf eine Zeile oder Box zeigt alle 17 Gelenkpunkte mit Konfidenz.
- **Pause** friert die Anzeige ein. **Aufnahme** sammelt alle Nachrichten und lädt sie beim zweiten Klick als `.jsonl` herunter, zum späteren Auswerten.

Die Seite braucht kein Internet, alles ist in `web/index.html` enthalten.

## Websocket-Format

Alle Koordinaten sind auf **0..1** normiert (bezogen auf das Kamerabild), damit sie unabhängig von der Auflösung sind. Für FullHD einfach `cx * 1920`, `cy * 1080` usw. rechnen.

Nach dem Verbinden kommt einmal `hello`:

```json
{"type": "hello", "version": 1, "model": "yolo11n-pose_320x192",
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
| `kpts` | 17 Gelenkpunkte `[x, y, Sichtbarkeit]` in der Reihenfolge von `keypoints` |
| `stats.latency_ms` | Zeit von der Aufnahme bis zum Senden |

Ist kein Mensch im Bild, kommt trotzdem ein `frame` mit leerem `objects`, damit Empfänger wissen, dass der Strom läuft.

## Eigene Modelle exportieren (am PC)

```bash
pip install ultralytics
python scripts/export_models.py --weights best.pt --name mic --sizes 320x192 416x256
```

## Lizenz-Hinweis

Die YOLO11-Gewichte und Ultralytics stehen unter AGPL-3.0. Für den eigenen Einsatz ist das unproblematisch. Wer die Software an Dritte weitergibt oder als Dienst anbietet, muss den Quellcode offenlegen oder eine Ultralytics-Lizenz erwerben.
