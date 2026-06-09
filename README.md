# PTZ Camera Control & AI Inference System

A locally-hosted Flask web application for controlling an ONVIF-compliant PTZ IP camera with real-time AI inference. Runs entirely on-device with no cloud dependencies — built for the Arduino UNO Q (Qualcomm QRB2210, aarch64, 4GB RAM, Debian OS).

## Features

- Live MJPEG video feed streamed from camera RTSP to browser
- ONVIF camera discovery via WS-Discovery multicast scan
- Full PTZ control — click-and-hold D-pad with diagonal directions, zoom, speed slider, home button
- Patrol mode with saved waypoints and configurable dwell times
- Face detection with age range and gender estimation
- Real-time speech-to-text transcription from camera microphone
- Dark-theme single-page web UI served over local network
- All inference runs on-device, no internet required at runtime

## Hardware

- **Board**: Arduino UNO Q (Qualcomm QRB2210, aarch64, 4GB LPDDR4x RAM, Debian OS)
- **Camera**: Any ONVIF-compliant PTZ IP camera with RTSP stream

## AI Models

### Face Detection — YOLOv11n-face
- **Source**: [akanametov/yolo-face](https://github.com/akanametov/yolo-face)
- **Why**: Significantly more accurate than the OpenCV SSD approach at detecting faces at angles and in poor lighting. Lightweight enough to run every 2 seconds on the camera SubStream without blocking the main thread.

### Age & Gender Estimation — InsightFace buffalo_l
- **Source**: InsightFace model zoo, auto-downloaded on first run
- **Why**: buffalo_l includes `genderage.onnx` which provides age as a raw integer and gender as M/F string. The lighter buffalo_sc model was initially chosen but lacks this attribute model entirely.
- **Note**: Requires CPUExecutionProvider for ONNX Runtime. Age estimation has approximately ±10 year variance from single-frame inference, which is expected behaviour.

### Speech-to-Text — Moonshine tiny-en
- **Source**: [usefulsensors/moonshine](https://github.com/usefulsensors/moonshine), installed via `pip install moonshine-voice`
- **Why**: Purpose-built for edge devices. Benchmarked at 2.9s inference for an 8s audio clip on the QRB2210 (0.36x realtime), compared to faster-whisper base at 6.6s and vosk at 59s for the same clip. Ships as a native aarch64 wheel with the model bundled inside the package.
- **Chunking**: Uses energy-based silence detection to cut audio at natural pause boundaries rather than fixed time intervals, preventing sentence bleeding across chunks.


## Project Structure
```bash
camera-project/
├── app.py                  Flask server, HTML UI, REST API, MJPEG stream
├── onvif_controller.py     ONVIF camera abstraction (discovery, PTZ, profiles)
├── patrol.py               Waypoint manager and background patrol loop
├── inference.py            Face detection + age/gender inference thread
├── stt.py                  Speech-to-text producer/consumer pipeline
├── waypoints.json          Auto-created, persists patrol waypoints
└── models/
└── yolov11n-face.pt    YOLOv11n-face weights
```

## Installation

### 1. System dependencies
```bash
sudo apt update && sudo apt install -y ffmpeg python3-pip python3-venv
```

### 2. Python environment
```bash
mkdir ~/camera-project && cd ~/camera-project
python3 -m venv venv
source venv/bin/activate

# IMPORTANT: redirect pip temp/cache to home partition
export TMPDIR=/home/arduino/tmp
export PIP_CACHE_DIR=/home/arduino/pip-cache
mkdir -p $TMPDIR $PIP_CACHE_DIR
```

### 3. Install dependencies
```bash
pip install flask onvif-zeep zeep requests wsdiscovery \
            opencv-python-headless onnxruntime \
            ultralytics insightface moonshine-voice \
            soundfile numpy
```

> **Note**: PyTorch must be the CPU-only build. The default pip install may pull a CUDA build which crashes with `Illegal instruction` on ARM. Fix with:
> ```bash
> pip uninstall torch torchvision -y
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> ```

### 4. WSDL files for onvif-zeep
```bash
WSDL_DIR=$(python3 -c "import onvif, os; print(os.path.join(os.path.dirname(onvif.__file__), 'wsdl'))")
mkdir -p $WSDL_DIR
cd /tmp && git clone --no-checkout https://github.com/FalkTannhaeuser/python-onvif-zeep.git
cd python-onvif-zeep && git sparse-checkout init --cone && git sparse-checkout set wsdl && git checkout
cp -r wsdl/* $WSDL_DIR/
```

### 5. Download YOLOv11n-face
```bash
mkdir -p ~/camera-project/models
wget -P ~/camera-project/models \
  https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.pt
```

### 6. Set YOLO config directory
Add to your venv activate script so it persists:
```bash
echo 'export YOLO_CONFIG_DIR=/home/arduino/camera-project/.yolo_config' \
  >> ~/camera-project/venv/bin/activate
```

## Running

```bash
cd ~/camera-project
source venv/bin/activate
python app.py
```

Open `http://<board-ip>:5000` in your browser. The app will pre-load all models before serving — expect ~10 seconds on first start.

## Known Limitations

- STT accuracy depends on proximity to the camera microphone. The tiny-en model works best within 1-2 metres with clear speech.
- Age estimation has ±10 year variance, typical for single-frame inference without tracking.
- Face detection and STT cannot run simultaneously — only one AI mode is active at a time to avoid memory pressure.
- The root partition on the UNO Q is small (~2.3GB free). Always use `TMPDIR` and `PIP_CACHE_DIR` redirected to `/home/arduino` for any pip installs.

## Architecture Notes

The STT pipeline uses a producer/consumer pattern with a maxsize=1 audio queue. The producer thread captures audio via ffmpeg and uses energy-based silence detection (RMS threshold 0.025, minimum 4 seconds per chunk) to cut at natural sentence boundaries. The consumer thread runs Moonshine inference in parallel so capture and transcription overlap rather than run sequentially.

Both AI models are pre-loaded at app startup in blocking mode so the first click is always instant with no loading delay.