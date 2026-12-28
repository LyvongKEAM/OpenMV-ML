# OpenMV ML Studio

A local web app to **train custom AI models and run them on the OpenMV Cam H7 Plus**.

Import a dataset, choose a base model, train it from scratch, with transfer learning or with fine-tuning,
convert it to int8, test it on your PC, and export it for the board, all from your browser and on your
own computer.

```
Data  →  Architecture  →  Training  →  Quantization Lab  →  Live test  →  Export to the board
```

![Overview](photo/overview.png)

## Features

- **Image classification**: MobileNetV2, MobileNetV1, MobileNetV3-Small, ResNet-8, Small CNN
- **Object detection**: YOLOv5n (the classic version, the one that runs on the H7 Plus)
- **Three training modes**: from scratch, transfer learning, fine-tuning
- **Dataset import**: folders, zip files, and YOLO / COCO / Pascal VOC detection datasets with automatic conversion
- **Live training curves**, with a Stop button that keeps the best epoch
- **Quantization Lab**: compares several int8 conversions and checks which ones the board can actually load
- **Live test** on pictures or the PC webcam, with the same int8 file the board runs
- **Export**: a ready-to-run `main.py`, a copy to the board's USB drive, and ROMFS writing without OpenMV IDE
- **Optional board benchmark**: speed, memory, and the same answers as the PC

## How it works

### 1. Dataset
Upload images for each class, or import a zip with one folder per class. The app shows how many images
each class has, splits them into training and test sets, and warns you if the classes are unbalanced.

![Dataset](photo/dataset.png)

### 2. Architecture
Choose a base model, the input size and the training mode. Only the modes that make sense for the chosen
model are offered (for example, ResNet-8 has no pretrained weights, so it trains from scratch).

![Architecture](photo/archi.png)

### 3. Training
Training runs in the background with live accuracy curves and a full log. You can stop it at any time,
and the weights of the best epoch are kept.

![Training](photo/training.png)

### 4. Quantization Lab
The trained model is converted to TensorFlow Lite in several ways (float32 and three int8 versions).
For each one, the app measures size, accuracy and agreement with the float model, and checks whether the
board can load it. TensorFlow's default int8 conversion is included on purpose: it has the same accuracy
but fails on the board, because its Dense layer is quantized per channel.

![Quantization Lab](photo/quantize.png)

### 5. Live test
Test the model on your own pictures or the PC webcam before anything goes to the board. You can choose the
Keras model or any int8 file, so you see exactly what the board will answer.

![Live test](photo/live.png)

### 6. Benchmark & export
Download a zip for OpenMV IDE (`trained.tflite`, `labels.txt` and a generated `main.py`) or copy the files
straight to the board's USB drive. An optional benchmark runs the model on the real board and measures its
speed and memory use.

![Benchmark and export](photo/benchmark.png)

## Installation

1. Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html).
2. Download this repository (green **Code** button → **Download ZIP**), or clone it:
   ```
   git clone https://github.com/LyvongKEAM/OpenMV-ML.git
   cd OpenMV-ML
   ```
3. Create the environment and start the app:
   ```
   conda create -n openmv-studio python=3.12 -y
   conda activate openmv-studio
   pip install -r requirements.txt
   streamlit run app.py
   ```
   The app opens in your browser at http://localhost:8501.

Tested with Python 3.12, TensorFlow 2.21, Streamlit 1.67 and OpenMV firmware 5.0.1.
Close OpenMV IDE before using the board from the app: only one program can use the board at a time.

### Object detection (optional)

YOLO training uses PyTorch in a separate environment, and can use an NVIDIA GPU on Windows:

```
conda create -n yolo python=3.12 -y
conda activate yolo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/ultralytics/yolov5
pip install -r yolov5/requirements.txt
```

Converting the detector to int8 TFLite runs in **WSL (Ubuntu)** with Miniconda:

```
conda create -n yolo_old python=3.11 -y
conda activate yolo_old
pip install "ultralytics<8.4.83" -r yolov5/requirements.txt
```

In a detection project, set the `yolo` Python path and the `yolov5` folder under **Training → Tool settings**,
and the WSL environment name on the **Quantization Lab** page.
If training stops with *CUDA out of memory*, lower the batch size (16 or 8).

## Project structure

| Path | Contents |
|---|---|
| `app.py` | Entry point (page navigation) |
| `core/` | All the logic: projects, training, conversion, quantization, deployment, ROMFS writing, YOLO |
| `ui/` | One module per page of the web app |
| `photo/` | Screenshots used in this README |
| `requirements.txt` | Python packages |

Your projects are saved in `projects/` (created when the app first runs, and not uploaded to Git).

## Tips

- Keep the classes **balanced** (similar numbers of images). With 98 % of the images in one class, a model can
  show 98 % accuracy while ignoring the image completely.
- Add some photos taken **with the OpenMV camera itself**, so the training data looks like what the board sees.
- For photo tests on the board, use **BMP** files (progressive JPEG and some PNG files fail on the board).
- After copying files to the board's drive, **reset the board** so it sees them.

## Results on the OpenMV Cam H7 Plus

| Model | Size | Speed on the board |
|---|---|---|
| MobileNetV2, 96×96, int8 (classification) | 0.6–2.7 MB | about 80–350 ms per frame |
| YOLOv5n, 224×224, int8 (detection, from ROMFS) | about 2 MB | about 4 s per frame |

The board has no neural accelerator, so detection is not real-time. YOLOv8n and YOLOv5nu load, but crash the
board during inference, which is why the classic YOLOv5n is used.

## Licence

This project is released under the MIT Licence.
It uses other projects with their own licences, including TensorFlow and Streamlit (Apache 2.0), PyTorch (BSD),
and [YOLOv5](https://github.com/ultralytics/yolov5) (AGPL-3.0, installed separately by the user).

## Author

**Lyvong KEAM**, Master 2 ESECA, INP-ENSEEIHT Toulouse.
Research project supervised by Mr. Blaise MULLIEZ, 2026.
