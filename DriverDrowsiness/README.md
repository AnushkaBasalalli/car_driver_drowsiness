# Driver Drowsiness Detection System

A beginner-friendly deep learning project that detects driver drowsiness in real-time using webcam video.

## Features

- Real-time webcam video capture with OpenCV
- Face and eye landmark detection using Mediapipe
- Eye region extraction + preprocessing (grayscale, resize, normalize)
- CNN model for eye state classification (`Open` vs `Closed`)
- EAR (Eye Aspect Ratio) as an additional safety signal
- Alarm trigger when eyes remain closed for a threshold duration
- Live status overlay: `Awake`, `Eyes Closing`, `Drowsy`
- FPS counter and EAR display
- Drowsiness event logging to CSV

## Project Structure

```text
DriverDrowsiness/
├── dataset/
│   ├── train/
│   │   ├── Open/
│   │   └── Closed/
│   └── test/
│       ├── Open/
│       └── Closed/
├── models/
├── logs/
├── assets/
│   └── alarm.wav
├── src/
│   ├── __init__.py
│   ├── utils.py
│   ├── train.py
│   └── detect.py
├── app.py
├── requirements.txt
└── README.md
```

## 1) Setup

### Create virtual environment (recommended)

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## 2) Prepare Dataset

Arrange your eye image dataset exactly as:

- `dataset/train/Open/`
- `dataset/train/Closed/`
- `dataset/test/Open/`
- `dataset/test/Closed/`

Each folder should contain eye images belonging to that class.

## 3) Train the CNN Model

```bash
python -m src.train --dataset_dir dataset --output_model_path models/eye_state_cnn.keras --epochs 15 --batch_size 32
```

This will:

- Train the model using binary classification
- Save the best model to `models/eye_state_cnn.keras`
- Print final test accuracy/loss

## 4) Add Alarm Sound

Place an alarm audio file at:

- `assets/alarm.wav`

If the alarm file does not exist, detection still runs but without sound.

## 5) Run Real-time Detection

```bash
python app.py --model_path models/eye_state_cnn.keras --alarm_sound_path assets/alarm.wav
```

Press `q` to quit.

## Runtime Output

On screen you will see:

- `Status: Awake / Eyes Closing / Drowsy`
- EAR value
- Left/Right open-eye probability from CNN
- FPS

When drowsiness is detected, events are logged in:

- `logs/drowsy_events.csv`

## Notes

- You may need to tune thresholds depending on camera and lighting:
  - `--ear_threshold` (default `0.21`)
  - `--close_duration_threshold` (default `2.0` seconds)
  - `--eye_open_prob_threshold` (default `0.5`)
- If webcam is not detected, try another camera index:
  - `python app.py --camera_index 1`
