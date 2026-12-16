# 🚘 Licence Plate Recognition (ANPR)

**Detect a vehicle's licence plate in a photo and read its characters, end to end, locally, in ~50 ms.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EasyOCR-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-YOLOv9-005CED?logo=onnx&logoColor=white)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)
![No LLM](https://img.shields.io/badge/LLM-none-success)

![Web interface](docs/ui.png)

> Upload a photo → the plate is located, cropped and read → the number is shown with confidence scores.

---

## ✨ Highlights

- **Complete pipeline:** dataset generation → detection → OCR → evaluation → web app.
- **Classical vs deep learning, compared:** a hand-built OpenCV detector benchmarked against a
  pretrained **YOLOv9** detector, and a plate-specialised OCR benchmarked against **EasyOCR**.
- **Measured, not guessed:** precision, recall, IoU, plate accuracy and character error rate on 400
  labelled test images, with every stage evaluated separately to find where errors come from.
- **Engineering decisions backed by data:** a hybrid detector with a fallback, model-size and
  threshold sweeps, and a fixed runtime crash.
- **Usable product:** a clean web UI (Gradio) and a command-line tool. Runs fully offline on a laptop CPU.

## 📊 Results

Evaluated on **400 labelled test images**.

| Pipeline (detector + reader) | Plate read exactly right | Character error rate |
|---|:---:|:---:|
| **OpenCV + fast-plate-ocr** | **81.2 %** | **12.3 %** |
| Hybrid (YOLOv9 → OpenCV) + fast-plate-ocr | 81.0 % | 13.6 % |
| YOLOv9 + fast-plate-ocr | 69.0 % | 26.6 % |
| OpenCV + EasyOCR | 60.8 % | 16.6 % |

<details>
<summary><b>Stage-by-stage breakdown</b> (click to expand)</summary>

**Detection**: a box counts as correct when IoU ≥ 0.5 with the true box.

| Detector | Precision | Recall | Mean IoU |
|---|:---:|:---:|:---:|
| Classical OpenCV | 0.927 | 0.890 | 0.782 |
| YOLOv9-tiny (pretrained) | 0.887 | 0.745 | 0.661 |
| Hybrid (YOLOv9 → OpenCV) | 0.889 | 0.877 | 0.779 |

**Reading on perfect boxes**: isolates OCR quality from detection errors.

| Reader | Plate accuracy | Character error rate | Most common mistakes |
|---|:---:|:---:|---|
| fast-plate-ocr | **92.0 %** | **2.6 %** | `T→I`, `F→E`, `L→I` |
| EasyOCR | 67.5 % | 7.8 % | `0→O`, `7→Z`, `X→K` |

</details>

**Key takeaways**

1. **Detection is the bottleneck.** The reader alone gets 92 % of plates right, but the full pipeline
   gets 81 %. The missing 11 points come from finding the plate, not reading it.
2. **A specialised model beats a general one by 25 points.** EasyOCR is a strong general reader,
   but it doesn't know plate layouts and swaps `0/O` and `7/Z`.
3. **Bigger isn't always better.** On a 100-image sweep, the tiny 384-px YOLOv9 found 78 % of plates,
   the larger "small" 608-px model 69 %, and the 640-px tiny model only 52 %. They learned what *real* plates look like, and the test
   images are synthetic. That is the **domain gap**, measured. So the app defaults to a **hybrid**
   detector: YOLO for real-world photos, with OpenCV as a fallback.

![Predictions on test images: green = read correctly](docs/test_predictions.jpg)

---

## 🧠 How it works

```mermaid
flowchart LR
    A[📷 Input image] --> B{Detector}
    B -->|YOLOv9 finds plate| D[✂️ Crop plate]
    B -->|nothing found| C[OpenCV fallback:<br/>edges → contours → text score]
    C --> D
    D --> E[🔤 Plate OCR<br/>fast-plate-ocr]
    E --> F[🧹 Clean text<br/>A-Z, 0-9 only]
    F --> G[✅ Plate number + confidence]
```

### 1. Dataset preparation: `step1_generate_dataset.py`
Accuracy can only be measured on images whose answer is known. The generator builds each scene in
layers: a cluttered background, a car, **decoy rectangles** that look like blank plates, and a plate
with random text in real formats (`LLL-DDDD`, `LL-DD-LLL`, …), drawn in 9 fonts and 4 colour styles.
A **perspective transform** tilts the plate. Finally, camera effects are added: shadows, blur,
noise and JPEG compression. Every image comes with an exact box and text label. Fixed random seeds
make the dataset reproducible.

![Generated dataset samples](docs/dataset_samples.jpg)

### 2. Classical computer vision: `step2_classical_detector.py`
A detector built purely from image processing, no learning involved:
**grayscale → bilateral filter** (removes noise, keeps edges) **→ Canny edges → morphological close →
contours → shape filter** (4–6 corners, plate-like aspect ratio and size) **→ text score**. The text
score binarises each candidate with Otsu's method and counts black/white transitions; characters
create many, blank decoys none.

![OpenCV pipeline stages](docs/opencv_pipeline.jpg)

### 3. Pretrained deep-learning models: `step3_pretrained_models.py`
- **YOLOv9** (via `open-image-models`, ONNX Runtime): a one-stage object detector trained on real
  plate photos. It predicts boxes and confidences in a single pass.
- **fast-plate-ocr**: a compact transformer that reads the whole plate crop at once, with no
  character segmentation.
- **EasyOCR**: a general-purpose CRAFT text detector plus a CRNN recogniser (PyTorch), used as a
  comparison.

![Pretrained models on one image](docs/pretrained_walkthrough.jpg)

### 4. Evaluation: `step4_evaluate.py`
Runs every detector × reader combination and reports **precision, recall, IoU, plate accuracy,
character error rate (edit distance), the most frequent character confusions and latency**. It saves
example and failure images for error analysis.

### 5. Inference & UI: `step5_predict.py` and `app.py`
A command-line tool for single images or folders, and a **Gradio** web app with upload, camera and
paste input, confidence bars, the annotated detection, the plate crop and selectable models. Models
are loaded once and cached between requests.

---

## 🎓 What I learned

**Computer vision fundamentals**
- How classical techniques fit together into a working detector: noise filtering, Canny edge
  detection, contour analysis, polygon approximation, Otsu thresholding and perspective transforms.
- How a one-stage detector (YOLO) and sequence-based OCR models differ from hand-written rules, and
  where each one wins.

**Evaluation & data**
- Designing a labelled dataset generator with separate splits, reproducible seeds and deliberate
  **hard negatives** (decoy plates, striped grilles) that expose weak detectors.
- Choosing the right metrics (IoU, precision/recall, character error rate via Levenshtein distance)
  and **evaluating each stage separately**. That is how I found detection, not OCR, was the bottleneck.
- Recognising and measuring the **domain gap** between training data and test data, instead of
  assuming a bigger model is better.

**Engineering**
- Turning measurements into design decisions: parameter sweeps over model size and confidence
  threshold, and a **hybrid detector with a fallback** to keep recall high.
- Debugging real library issues: Apple's CoreML backend in ONNX Runtime **crashed on images with no
  detections**. I traced it and switched to the CPU provider. I also handled **BGR vs RGB** colour
  ordering between OpenCV, the OCR model and the web UI.
- Writing modular, swappable components behind one small interface (`detect()` / `read()`), and
  shipping them as both a CLI and a web app.

---

## 🚀 Quick start

```bash
git clone <your-repo-url>
cd <repo-folder>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python step1_generate_dataset.py      # create the labelled test set (~10 s)
python app.py                         # open http://127.0.0.1:7860
```

Pretrained weights (~10 MB YOLO, ~5 MB plate OCR, ~100 MB EasyOCR) download automatically on first
use and are cached.

<details>
<summary><b>All commands</b></summary>

```bash
python step2_classical_detector.py           # OpenCV detector + stage images
python step3_pretrained_models.py --index 0  # pretrained models on one image
python step4_evaluate.py                     # full benchmark (2–3 min); --limit 50 for a quick run
python step5_predict.py photo.jpg            # read a plate from the command line
python step5_predict.py photos/ --detector yolo --reader easyocr
```

Detector options: `hybrid` (default), `yolo`, `classical`. Reader options: `fastplate` (default), `easyocr`.
</details>

## 🗂️ Project structure

```
anpr/
  synth.py        synthetic scene & plate generator
  classical.py    OpenCV-only plate detector
  pretrained.py   YOLOv9, fast-plate-ocr, EasyOCR wrappers + hybrid detector
  pipeline.py     detector → crop → reader, result drawing
  metrics.py      IoU, precision/recall, edit distance, accuracy
  data.py, config.py
step1_…step5_     the five pipeline stages, runnable one by one
app.py            Gradio web interface
docs/             README images
```

## 🔭 Limitations & next steps

- **Synthetic test data.** The next milestone is evaluating on a labelled set of real photos (same
  `annotations.json` format) and fine-tuning the detector if needed.
- **Character confusions** (`T/I`, `F/E`, `O/0`) could be fixed with plate-format rules, e.g.
  "positions 4–7 of `LLL-DDDD` must be digits".
- **One plate per image** is assumed. Multi-plate support and video tracking are natural extensions.
- Plate **rectification** with its four corners before OCR would help with strongly tilted plates.

## 🛠️ Tech stack

Python · OpenCV · NumPy · Pillow · PyTorch (EasyOCR) · ONNX Runtime (YOLOv9, fast-plate-ocr) · Gradio · Matplotlib
