"""Web UI: upload a car photo, get the plate number back.

Run:  python app.py
Then open http://127.0.0.1:7860 in your browser.

How it works:
  Gradio builds the web page from Python. When an image is uploaded (or "Read plate"
  is pressed), Gradio calls read_plate() with it. That runs the same pipeline as
  step5_predict.py (detector -> crop -> reader) and returns the results to the page.
  The look comes from a Gradio theme plus the CSS string below.
"""
import html

import cv2
import gradio as gr

from anpr.config import DATA_DIR
from anpr.pipeline import PlateReader, crop_plate, draw_result

DETECTOR_CHOICES = {"Hybrid · YOLOv9 + OpenCV fallback": "hybrid",
                    "YOLOv9 (deep learning)": "yolo",
                    "Classical OpenCV (edges + contours)": "classical"}
READER_CHOICES = {"fast-plate-ocr · plate-specialised": "fastplate",
                  "EasyOCR · general text": "easyocr"}

SHORT_NAMES = {"hybrid": "Hybrid", "yolo": "YOLOv9", "classical": "OpenCV",
               "fastplate": "Plate OCR", "easyocr": "EasyOCR"}

_cache = {}   # models load once per combination, then stay in memory


def get_pipeline(detector, reader):
    key = (detector, reader)
    if key not in _cache:
        _cache[key] = PlateReader(detector, reader)
    return _cache[key]


# ------------------------------------------------------------------ result cards (HTML)
def _bar(label, value):
    pct = max(0, min(100, round(value * 100)))
    level = "high" if pct >= 80 else "mid" if pct >= 50 else "low"
    return (f'<div class="metric"><div class="metric-head"><span>{label}</span><b>{pct}%</b></div>'
            f'<div class="bar"><div class="fill {level}" style="width:{pct}%"></div></div></div>')


def card_empty():
    return ('<div class="result empty"><div class="result-icon">⌕</div>'
            '<div class="result-title">No image yet</div>'
            '<div class="result-sub">Upload a vehicle photo or pick a sample to read its plate.</div></div>')


def card_not_found():
    return ('<div class="result warn"><div class="result-icon">!</div>'
            '<div class="result-title">No plate detected</div>'
            '<div class="result-sub">Try a closer, sharper photo, or switch the detector in Settings.</div></div>')


def card_success(res, detector_label, reader_label):
    text = html.escape(res["text"]) if res["text"] else "—"
    note = "" if res["text"] else '<div class="result-sub">A plate was found but no characters could be read.</div>'
    return f"""
    <div class="result ok">
      <div class="eyebrow">Plate number</div>
      <div class="plate"><span>{text}</span></div>
      {note}
      <div class="metrics">
        {_bar("Detection confidence", res["det_score"])}
        {_bar("Reading confidence", res["ocr_score"])}
      </div>
      <div class="facts">
        <div><span>Processing time</span><b>{res["ms"]:.0f} ms</b></div>
        <div><span>Characters</span><b>{len(res["text"])}</b></div>
        <div><span>Detector</span><b>{SHORT_NAMES[DETECTOR_CHOICES[detector_label]]}</b></div>
        <div><span>Reader</span><b>{SHORT_NAMES[READER_CHOICES[reader_label]]}</b></div>
      </div>
    </div>"""


def read_plate(image_rgb, detector_label, reader_label):
    if image_rgb is None:
        return card_empty(), None, None
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)            # Gradio gives RGB, OpenCV uses BGR
    res = get_pipeline(DETECTOR_CHOICES[detector_label], READER_CHOICES[reader_label])(bgr)
    annotated = cv2.cvtColor(draw_result(bgr, res), cv2.COLOR_BGR2RGB)
    if res["box"] is None:
        return card_not_found(), annotated, None
    crop = cv2.cvtColor(crop_plate(bgr, res["box"]), cv2.COLOR_BGR2RGB)
    return card_success(res, detector_label, reader_label), annotated, crop


# ------------------------------------------------------------------ styling
THEME = gr.themes.Soft(
    primary_hue="indigo", neutral_hue="slate", radius_size="lg",
    font=["Inter", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"],
).set(block_shadow="0 1px 2px rgba(15,23,42,.06)", block_border_width="1px")

CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
footer { display: none !important; }

/* header */
.hero { display:flex; align-items:center; justify-content:space-between; gap:16px;
        padding: 22px 26px; border-radius: 16px; margin-bottom: 6px;
        background: linear-gradient(135deg, #1e1b4b 0%, #312e81 55%, #4338ca 100%); color: #fff; }
.hero h1 { margin:0; font-size: 1.55rem; font-weight: 700; letter-spacing: -.01em; color:#fff; }
.hero p  { margin:4px 0 0; color: #c7d2fe; font-size: .95rem; }
.hero .logo { width:44px; height:44px; border-radius:12px; background:rgba(255,255,255,.14);
              display:grid; place-items:center; font-weight:800; font-size:.8rem; letter-spacing:.04em; color:#fff; }
.hero .left { display:flex; align-items:center; gap:14px; }
.chips { display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end; }
.chip { font-size:.75rem; padding:5px 10px; border-radius:999px; background:rgba(255,255,255,.12);
        border:1px solid rgba(255,255,255,.18); color:#e0e7ff; white-space:nowrap; }

.section-title { font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.08em;
                 color: var(--body-text-color-subdued); margin: 2px 0 8px; }

/* result card */
.result { border-radius:14px; padding:22px; border:1px solid var(--border-color-primary);
          background: var(--block-background-fill); }
.result.empty, .result.warn { text-align:center; padding:40px 22px; }
.result-icon { width:46px; height:46px; margin:0 auto 12px; border-radius:50%; display:grid; place-items:center;
               font-size:1.3rem; font-weight:700; background:#eef2ff; color:#4338ca; }
.result.warn .result-icon { background:#fef3c7; color:#b45309; }
.result-title { font-weight:650; font-size:1.05rem; }
.result-sub { color: var(--body-text-color-subdued); font-size:.9rem; margin-top:4px; }
.eyebrow { font-size:.75rem; font-weight:600; letter-spacing:.08em; text-transform:uppercase;
           color: var(--body-text-color-subdued); margin-bottom:10px; }

/* the plate itself */
.plate { display:flex; justify-content:center; }
.plate span { display:inline-block; min-width:70%; text-align:center; padding:14px 26px;
              font-family: "DIN Alternate", "Arial Narrow", "Helvetica Neue", Arial, sans-serif;
              font-size: 2.6rem; font-weight:700; letter-spacing:.14em; color:#111827;
              background: linear-gradient(180deg, #fefce8, #fde68a); border:3px solid #111827;
              border-radius:10px; box-shadow: inset 0 0 0 3px #fde68a, 0 6px 18px rgba(15,23,42,.12); }

.metrics { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:20px; }
.metric-head { display:flex; justify-content:space-between; font-size:.82rem;
               color: var(--body-text-color-subdued); margin-bottom:6px; }
.metric-head b { color: var(--body-text-color); }
.bar { height:8px; border-radius:999px; background: var(--neutral-200); overflow:hidden; }
.fill { height:100%; border-radius:999px; }
.fill.high { background:#10b981; } .fill.mid { background:#f59e0b; } .fill.low { background:#ef4444; }

.facts { display:grid; grid-template-columns:repeat(4, 1fr); gap:10px; margin-top:18px; }
.facts div { padding:10px 12px; border-radius:10px; background: var(--background-fill-secondary); }
.facts span { display:block; font-size:.72rem; color: var(--body-text-color-subdued); }
.facts b { font-size:.92rem; }

#read-btn { font-weight:600; }
.note { font-size:.8rem; color: var(--body-text-color-subdued); text-align:center; margin-top:8px; }
@media (max-width: 760px) { .hero { flex-direction:column; align-items:flex-start; }
  .chips { justify-content:flex-start; } .facts { grid-template-columns:1fr 1fr; } .plate span { font-size:2rem; } }
"""

HEADER = """
<div class="hero">
  <div class="left">
    <div class="logo">ANPR</div>
    <div><h1>Licence Plate Recognition</h1>
         <p>Detect a vehicle's licence plate and read its characters, from a single photo.</p></div>
  </div>
  <div class="chips"><span class="chip">YOLOv9 detector</span><span class="chip">OpenCV fallback</span>
                     <span class="chip">Plate OCR</span><span class="chip">Runs locally</span></div>
</div>"""

examples_dir = DATA_DIR / "test" / "images"
examples = [[str(examples_dir / f"{i:06d}.jpg")] for i in (0, 1, 5, 9, 12)
            if (examples_dir / f"{i:06d}.jpg").exists()]

# ------------------------------------------------------------------ layout
with gr.Blocks(title="Licence Plate Recognition") as demo:
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5):
            gr.HTML('<div class="section-title">1 · Input image</div>')
            image_in = gr.Image(type="numpy", show_label=False, height=340,
                                sources=["upload", "clipboard", "webcam"])
            with gr.Accordion("Settings", open=False):
                detector = gr.Dropdown(list(DETECTOR_CHOICES), value=list(DETECTOR_CHOICES)[0],
                                       label="Plate detector")
                reader = gr.Dropdown(list(READER_CHOICES), value=list(READER_CHOICES)[0],
                                     label="Character reader")
            button = gr.Button("Read plate", variant="primary", size="lg", elem_id="read-btn")
            if examples:
                gr.Examples(examples, inputs=image_in, label="Sample images")
        with gr.Column(scale=6):
            gr.HTML('<div class="section-title">2 · Result</div>')
            result = gr.HTML(card_empty())
            with gr.Tabs():
                with gr.Tab("Detection"):
                    image_out = gr.Image(show_label=False, height=300, interactive=False)
                with gr.Tab("Plate crop"):
                    crop_out = gr.Image(show_label=False, height=160, interactive=False)
    gr.HTML('<div class="note">All processing happens on this computer. '
            'Images are not uploaded anywhere.</div>')

    inputs, outputs = [image_in, detector, reader], [result, image_out, crop_out]
    button.click(read_plate, inputs, outputs)
    image_in.change(read_plate, inputs, outputs)   # read as soon as an image arrives (or is cleared)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, theme=THEME, css=CSS)
