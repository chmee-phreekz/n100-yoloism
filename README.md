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

## Eigenes Modell trainieren

Dieser Abschnitt beschreibt den kompletten Weg von eigenen Videos zu einem Modell, das hier im Projekt läuft. Beispiel ist die Klasse `microphone`, die es in den Standardmodellen nicht gibt. Alle Befehle gelten für Linux (Ubuntu oder Raspberry Pi OS).

### Überblick: Wo wird was gemacht?

| Schritt | NVIDIA-GPU | Intel-CPU (z. B. N100) | Raspberry Pi |
|---|---|---|---|
| Daten sammeln und labeln | ja | ja | nein (zu wenig RAM für Label-Tools) |
| **Training** | **empfohlen**, ca. 10–20 Minuten | möglich, ca. 5–17 Stunden | **nicht sinnvoll**, über eine Woche |
| Export nach OpenVINO/NCNN | ja | ja | nein |
| Erkennung im Betrieb | – | ja (OpenVINO) | ja (NCNN) |

Trainiert wird also am besten auf einem Rechner mit NVIDIA-Karte (z. B. einer der vMix-PCs mit RTX 5070 Ti). Danach wird das Modell für die Zielplattform exportiert und nur die exportierten Dateien kommen auf den N100 oder Pi.

### Vergleich der Trainingsdauer

Beispiel: Feintuning von `yolo11n.pt` mit **2.000 Bildern**, **100 Epochen**, `imgsz=640` (bei der CPU zusätzlich 416).

| Plattform | pro Epoche | 100 Epochen | relativ zur RTX 5070 Ti |
|---|---|---|---|
| NVIDIA RTX 5070 Ti | ca. 5–10 s | **ca. 10–20 min** | 1× |
| Intel N100, imgsz=640 | ca. 7–10 min | **ca. 12–17 h** | ca. 50–80× langsamer |
| Intel N100, imgsz=416 | ca. 3–4 min | **ca. 5–7 h** | ca. 20–30× langsamer |
| Raspberry Pi 3B+, imgsz=640 | ca. 2–3 h | **ca. 8–12 Tage** | ca. 700–1.000× langsamer |
| Raspberry Pi 2, imgsz=640 | ca. 4–6 h | **ca. 2–3 Wochen** | ca. 1.500× langsamer |

Ein Wert ist gemessen, der Rest ist davon abgeleitet und damit eine **Schätzung**. Gemessen wurde auf einer Cloud-CPU mit 4 Kernen (Xeon, 2,1 GHz): 0,20 s pro Bild bei 640 und 0,085 s pro Bild bei 416. Der N100 mit seinen 4 Kernen liegt erfahrungsgemäß in derselben Größenordnung, eher etwas langsamer. Die Werte für GPU und Pi sind aus typischen Leistungsverhältnissen hochgerechnet. Beim Pi kommt noch hinzu, dass 1 GB RAM zu Auslagerung auf die SD-Karte führt. Real ist es dort eher schlechter als in der Tabelle.

Die Dauer wächst ungefähr linear mit der Bildanzahl und quadratisch mit `imgsz`. Mit `patience` endet das Training oft schon nach 40 bis 70 Epochen. Der Export dauert auf allen PCs unter einer Minute pro Größe.

### 1. Daten sammeln

**Eigene Videos in Einzelbilder zerlegen.** Zwei Bilder pro Sekunde reichen. Aufeinanderfolgende Bilder sind sich sonst zu ähnlich und bringen dem Modell kaum etwas Neues.

```bash
sudo apt-get install -y ffmpeg
mkdir -p raw/konzert1
ffmpeg -i konzert1.mp4 -vf fps=2 -q:v 2 raw/konzert1/%05d.jpg
```

Ein eigener Ordner pro Video ist wichtig für die spätere Aufteilung in Training und Validierung (siehe Schritt 3).

**Fertige Daten aus Open Images ergänzen.** Der offene Datensatz enthält einige tausend Bilder mit gelabelten Mikrofonen. Am einfachsten lädt man sie mit FiftyOne:

```bash
pip install fiftyone
python - <<'PY'
import fiftyone as fo
import fiftyone.zoo as foz

for split in ("train", "validation"):
    ds = foz.load_zoo_dataset("open-images-v7", split=split, label_types=["detections"],
                              classes=["Microphone"], max_samples=3000)
    ds.export(export_dir="datasets/openimages-mic", dataset_type=fo.types.YOLOv5Dataset,
              label_field="ground_truth", classes=["Microphone"],
              split="val" if split == "validation" else "train")
PY
```

Das ergibt einen Ordner im YOLO-Format, den man mit den eigenen Bildern zusammenführen kann. Die Klasse heißt dort `Microphone` mit Index 0, genauso sollte sie auch im eigenen Datensatz heißen.

**Wie viele Bilder?** Als Faustregel funktionieren ab etwa 300 Bildern pro Klasse erste brauchbare Modelle. Ab etwa 1.500 Bildern wird es robust. Wichtiger als die Menge ist die Vielfalt: verschiedene Mikrofone, Hände, Abstände, Licht, Bühnenhintergründe und Personen. Dazu kommen 5 bis 10 % Bilder ganz ohne Mikrofon (leere Bühne, Publikum). Sie bringen dem Modell bei, was kein Mikrofon ist, und brauchen eine leere Label-Datei.

### 2. Labeln

Jedes Bild bekommt eine Textdatei mit gleichem Namen. Jede Zeile ist eine Box: `klasse cx cy w h`, normiert auf 0..1:

```
0 0.512 0.334 0.041 0.088
```

**Vorlabeln mit YOLO-World.** YOLO-World erkennt Objekte nach Textbeschreibung, ohne Training. Es ist nicht perfekt, aber Korrigieren geht viel schneller als alles von Hand zu zeichnen:

```bash
pip install ultralytics
python - <<'PY'
from pathlib import Path
from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(["microphone"])
for folder in Path("raw").iterdir():
    labels = Path("labels") / folder.name
    labels.mkdir(parents=True, exist_ok=True)
    for r in model.predict(str(folder), stream=True, conf=0.2, verbose=False):
        txt = labels / (Path(r.path).stem + ".txt")
        txt.write_text("")              # leere Datei = kein Mikrofon
        r.save_txt(str(txt))
PY
```

**Korrigieren mit CVAT.** CVAT (`https://app.cvat.ai` oder selbst gehostet per Docker) kann YOLO-Labels direkt importieren und exportieren. Vorgehen: Task anlegen, Bilder hochladen, unter *Upload annotations* das Format *YOLO 1.1* wählen und die vorgelabelten Dateien laden. Danach falsche Boxen löschen, fehlende ergänzen und am Ende wieder als *YOLO 1.1* exportieren. Label Studio geht ebenfalls, braucht für YOLO aber einen Konverter.

Tipps zum Labeln:
- Die Box eng um das Mikrofon ziehen, inklusive Korb, ohne Hand.
- Mikrofone im Ständer werden genauso gelabelt. Ob jemand es hält, entscheidet später die Kombination mit der Pose.
- Halb verdeckte Mikrofone trotzdem labeln, solange man sie als Mikrofon erkennt.

### 3. Datensatz aufteilen

Ordnerstruktur:

```
datasets/mic/
├── data.yaml
├── images/
│   ├── train/   *.jpg
│   └── val/     *.jpg
└── labels/
    ├── train/   *.txt
    └── val/     *.txt
```

`data.yaml`:

```yaml
path: /home/<user>/datasets/mic
train: images/train
val: images/val
names:
  0: Microphone
```

**Wichtig: Nach Videos aufteilen, nicht nach zufälligen Bildern.** Aus einem Video stammende Bilder sind fast identisch. Liegen sie teils im Training und teils in der Validierung, sieht das Ergebnis viel besser aus, als es ist. Lieber ganze Videos zurückhalten, z. B. 80 % der Videos für das Training und 20 % für die Validierung. Die Open-Images-Bilder behalten ihre eigene Aufteilung.

### 4a. Training auf einer NVIDIA-GPU (empfohlen)

**Treiber.** Unter Ubuntu installiert man den passenden Treiber mit:

```bash
sudo ubuntu-drivers install
sudo reboot
nvidia-smi        # muss die Karte und eine CUDA-Version anzeigen
```

**Python-Umgebung.** Für RTX-50-Karten (Blackwell, z. B. 5070 Ti) braucht PyTorch mindestens CUDA 12.8. Deshalb PyTorch aus dem passenden Index installieren:

```bash
sudo apt-get install -y python3-venv
python3 -m venv ~/yolo-train
source ~/yolo-train/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Die letzte Zeile muss `True` und den Kartennamen ausgeben.

**Training.** Man startet nicht bei null, sondern vom vortrainierten `yolo11n.pt` (Feintuning). Das spart Zeit und braucht viel weniger Daten:

```bash
yolo detect train model=yolo11n.pt data=datasets/mic/data.yaml \
     imgsz=640 epochs=100 batch=-1 device=0 patience=20 name=mic
```

- `batch=-1` wählt die Batchgröße automatisch passend zum Grafikspeicher.
- `patience=20` bricht ab, wenn sich 20 Epochen lang nichts verbessert.
- `imgsz=640` ist die Trainingsgröße. Exportiert werden kann später trotzdem rechteckig (640x384 usw.).
- Für bessere Genauigkeit auf Kosten der Geschwindigkeit geht auch `model=yolo11s.pt`. Auf dem N100 ist das etwa dreimal langsamer.

Dauer auf einer RTX 5070 Ti: geschätzt 10 bis 20 Minuten (siehe Vergleichstabelle oben).

**vMix-Rechner unter Windows.** Ultralytics läuft auch direkt unter Windows. Die Befehle sind dieselben, nur ohne `sudo`/`apt`, und der Treiber kommt von NVIDIA. Alternativ geht WSL2 mit Ubuntu, dann gilt diese Anleitung unverändert.

### 4b. Training auf einer Intel-CPU (z. B. N100)

Das funktioniert, ist aber langsam. Der N100 hat 4 sparsame Kerne. Rechne mit 3 bis 10 Minuten pro Epoche bei 2.000 Bildern, je nach `imgsz`, also mit einer Nacht für ein brauchbares Modell (siehe Vergleichstabelle oben). Die Intel-iGPU hilft beim Training nicht: OpenVINO kann nur Modelle ausführen, nicht trainieren.

```bash
python3 -m venv ~/yolo-train
source ~/yolo-train/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics

yolo detect train model=yolo11n.pt data=datasets/mic/data.yaml \
     imgsz=416 epochs=60 batch=8 workers=2 device=cpu patience=15 name=mic
```

So wird es auf der CPU erträglicher:
- `imgsz=416` statt 640 spart etwa 60 % Rechenzeit. Für Mikrofone nah an der Kamera reicht das, für weit entfernte nicht.
- Weniger Epochen; Feintuning vom vortrainierten Modell konvergiert schnell.
- Mit `fraction=0.25` erst mit einem Viertel der Daten testen, ob alles läuft, bevor der lange Lauf startet.
- Den Lauf mit `nohup ... &` oder in `tmux` starten, damit er weiterläuft, wenn die SSH-Verbindung abreißt. Ein abgebrochener Lauf lässt sich mit `yolo train resume model=runs/detect/mic/weights/last.pt` fortsetzen.
- Während des Trainings nicht gleichzeitig die Erkennung auf dem N100 laufen lassen.

Kostenlose Alternative ohne eigene NVIDIA-Karte: Google Colab mit GPU-Laufzeit. Dort die gleichen `pip`- und `yolo`-Befehle in einer Notebook-Zelle mit vorangestelltem `!` ausführen.

### 4c. Training auf dem Raspberry Pi: nicht sinnvoll

Ehrlich gesagt lohnt es sich nicht, und zwar aus mehreren Gründen:
- 1 GB RAM reicht kaum für PyTorch plus Datenlader. Der Pi swappt auf die SD-Karte, was extrem langsam ist und die Karte verschleißt.
- Eine Epoche mit 2.000 Bildern dauert geschätzt 2 bis 3 Stunden, ein ganzes Training über eine Woche (siehe Vergleichstabelle oben).
- Der Export nach NCNN braucht ebenfalls PyTorch und funktioniert auf dem Pi nur mühsam.

Wer es trotzdem als Machbarkeitstest ausprobieren will (64-bit-OS vorausgesetzt), nimmt winzige Werte:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics
yolo detect train model=yolo11n.pt data=datasets/mic/data.yaml \
     imgsz=160 epochs=3 batch=2 workers=0 device=cpu fraction=0.05
```

Für echte Modelle: am PC trainieren und exportieren, dann nur die fertigen Dateien auf den Pi kopieren.

### 5. Ergebnis prüfen

Nach dem Training liegt alles unter `runs/detect/mic/`:
- `weights/best.pt` ist das beste Modell.
- `results.png` zeigt die Lernkurven. Der Validierungs-Loss sollte sinken und dann flach werden. Steigt er wieder, lernt das Modell auswendig (Overfitting), dann helfen mehr Daten oder weniger Epochen.
- `confusion_matrix.png` und `val_batch*_pred.jpg` zeigen Beispiele für Treffer und Fehler.
- Die wichtigste Kennzahl ist **mAP50**, sie steht am Ende im Terminal. Über 0,7 ist gut, unter 0,5 braucht es mehr oder bessere Daten.

Am realistischsten ist ein Test auf einem Video, das nicht im Training war:

```bash
yolo detect predict model=runs/detect/mic/weights/best.pt source=testvideo.mp4 conf=0.4 save=True
```

Das Ergebnisvideo liegt unter `runs/detect/predict/`.

### 6. Exportieren für die Zielplattform

Der Export läuft auf dem Trainingsrechner, im Ordner dieses Repos. Es werden 16:9-Eingabegrößen erzeugt, genau wie bei den mitgelieferten Modellen.

```bash
source ~/yolo-train/bin/activate
cd n100-yoloism

# für den N100 (OpenVINO, iGPU oder CPU)
python scripts/export_models.py --weights runs/detect/mic/weights/best.pt --name mic \
       --format openvino --sizes 640x384 960x544

# für den Raspberry Pi (NCNN)
python scripts/export_models.py --weights runs/detect/mic/weights/best.pt --name mic \
       --format ncnn --sizes 320x192 416x256
```

Ergebnis: `models/openvino/mic_640x384/` usw. Diese Ordner auf das Zielgerät kopieren, entweder per Git (die Dateien sind je etwa 6 MB) oder direkt:

```bash
scp -r models/openvino/mic_640x384 user@n100:~/n100-yoloism/models/openvino/
```

### 7. Eigenes Modell starten

```bash
.venv/bin/python -m yoloism --source 0 --model models/openvino/mic_640x384
```

Aufgabe (`detect`) und Klassennamen liest der Server aus der `metadata.yaml` des Modells, `--task` ist dann nicht nötig. In der Analyse-Webseite erscheinen die Boxen mit `cls: "Microphone"`.

Wichtig ist der Unterschied der Eingabegrößen: Ein mit `imgsz=416` trainiertes Modell (CPU-Variante) sollte auch mit 416x256 exportiert werden. Größer exportieren funktioniert, bringt aber wenig.

Die Verknüpfung „Mikrofon nahe am Handgelenk = Person hält Mikrofon“ mit dem Pose-Modell ist der nächste Ausbauschritt im Projekt.

## Lizenz-Hinweis

Die YOLO11-Gewichte und Ultralytics stehen unter AGPL-3.0. Für den eigenen Einsatz ist das unproblematisch. Wer die Software an Dritte weitergibt oder als Dienst anbietet, muss den Quellcode offenlegen oder eine Ultralytics-Lizenz erwerben.
