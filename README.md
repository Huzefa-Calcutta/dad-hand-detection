# Hand Presence Detection on Steering Wheel

Detecting whether a driver's hands are on the steering wheel using the [DAD (Driver Anomaly Detection)](https://www.ce.cit.tum.de/mmk/dad/) dataset and a CLIP-based approach — no per-frame annotation required.

---

## Why CLIP?

The obvious route would have been to label thousands of frames as "hands on" or "hands off" and train a supervised classifier. That works, but it's slow, expensive, and brittle — label quality directly caps your model quality, and the DAD dataset doesn't ship with hand-presence annotations.

Instead, this project takes a different path. CLIP (Contrastive Language-Image Pretraining) learns a shared embedding space between images and text. That means you can describe what you're looking for — *"driver with both hands on the steering wheel"* — and score each frame against that description without ever touching an annotation tool.

The depth frames from the DAD dataset are converted to colorized RGB images (using the Inferno colormap to preserve depth gradients in a form CLIP's visual features can work with), then matched against text prompts for both classes. Temporal smoothing over a 15-frame window cleans up any flickering at transition boundaries.

For teams that want a bit more accuracy, there's also a lightweight fine-tuning mode. It uses only session-level labels — normal driving sessions map to "hands on", anomalous/distracted sessions map to "hands off" — and trains a small linear head on top of a frozen CLIP encoder. No frame-level annotation, ever.

---

## Dataset

This project uses the **DAD (Driver Anomaly Detection)** dataset from TU Munich:

- 31 subjects, recorded inside a BMW cockpit driving simulator
- Two synchronized cameras: **front view** and **top view**
- Two modalities: **depth** and **infrared** (no RGB — Infineon CamBoard pico flexx)
- Resolution: 224 × 171 px | Frame rate: 45 fps
- ~95 GB total across 10 RAR parts

Download from: https://www.ce.cit.tum.de/mmk/dad/

> The top-view depth stream is the primary input for hand detection. The front camera partially obscures the left hand behind the steering wheel, making it less reliable for this task.

---

## Repo Structure

```
dad-hand-detection/
│
├── src/
│   ├── dataset.py          # PyTorch Dataset — loads depth frames, applies colormap
│   ├── model.py            # CLIPClassifier — frozen encoder + trainable linear head
│   ├── inference.py        # Zero-shot and fine-tuned inference logic
│   ├── utils.py            # Depth-to-RGB conversion, temporal smoothing, metrics
│   └── prompts.py          # Text prompt sets for zero-shot classification
│
├── scripts/
│   ├── extract.py          # Unpack the 10-part RAR dataset
│   ├── zero_shot.py        # Run zero-shot CLIP on a session or full dataset
│   ├── finetune.py         # Fine-tune with session-level weak labels
│   └── evaluate.py         # Compare zero-shot vs fine-tuned, export metrics
│
├── configs/
│   └── default.yaml        # Depth thresholds, ROI, model name, training params
│
├── notebooks/
│   └── exploration.ipynb   # Dataset walkthrough and label visualization
│
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/your-username/dad-hand-detection.git
cd dad-hand-detection

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Extract the dataset

Download all 10 parts from the DAD website into one folder, then:

```bash
python scripts/extract.py \
  --rar_dir  /path/to/downloaded_parts \
  --out_dir  /path/to/DAD_extracted
```

Needs `unrar` installed on your system (`sudo apt-get install unrar` or `brew install rar`).

### 3. Zero-shot inference — no training needed

```bash
# Single session
python scripts/zero_shot.py \
  --frames_dir /path/to/DAD_extracted/subject_01/normal_01/top_depth \
  --out_dir    ./results

# Full dataset
python scripts/zero_shot.py \
  --dataset_dir /path/to/DAD_extracted \
  --out_dir     ./results \
  --stride 5
```

### 4. Fine-tuning (optional, better accuracy)

```bash
python scripts/finetune.py \
  --dataset_dir /path/to/DAD_extracted \
  --out_dir     ./checkpoints \
  --epochs 10 \
  --batch_size 32
```

### 5. Evaluate

```bash
python scripts/evaluate.py \
  --dataset_dir   /path/to/DAD_extracted \
  --checkpoint    ./checkpoints/best_model.pt \
  --out_dir       ./eval_results
```

---

## How the Labeling-Free Pipeline Works

```
Top-view depth frame  (16-bit .png, 224×171)
          │
          ▼
  Clip to 200–1500mm range
  Normalize to 0–255
  Apply COLORMAP_INFERNO
  Resize to 224×224
          │
          ▼
   CLIP ViT-B/32 image encoder
          │
          ▼
   512-dim image embedding
          │
     ┌────┴────┐
     │         │
  cos-sim   cos-sim
     │         │
 "hands ON"  "hands OFF"
  text vec    text vec
     │         │
     └────┬────┘
          ▼
    label = argmax
          │
          ▼
  Temporal smoothing
  (rolling median, 15-frame window)
          │
          ▼
   Final prediction per frame
```

Text prompts are averaged across 4 variations per class before computing similarity. This makes the embedding more robust to exact wording and reduces sensitivity to prompt engineering.

---

## Text Prompts

The zero-shot accuracy is directly influenced by how the prompts are written. The defaults in `src/prompts.py` are:

**Hands ON prompts**
- `"a driver with both hands on the steering wheel"`
- `"hands gripping the steering wheel while driving"`
- `"driver's hands placed on the car steering wheel"`
- `"top view of hands on steering wheel"`

**Hands OFF prompts**
- `"a driver with hands removed from the steering wheel"`
- `"no hands on the steering wheel"`
- `"driver distracted, hands away from wheel"`
- `"top view of steering wheel with no hands"`

You can edit these freely in `src/prompts.py` — no retraining needed.

---

## Fine-tuning Architecture

When zero-shot isn't accurate enough, fine-tuning adds a small trainable head:

```
CLIP ViT-B/32 encoder  (frozen, or last 2 blocks unfrozen)
          │
      512-dim embedding
          │
   LayerNorm
   Linear(512 → 256)
   GELU
   Dropout(0.2)
   Linear(256 → 2)
          │
   [hands ON | hands OFF]
```

Training uses only **session-level supervision**: normal driving sessions → label 1, anomalous/distracted sessions → label 0. Frames are randomly sampled from each session (default 50 per session). No per-frame annotation at any point.

Data splits follow subject-independent partitioning consistent with the DAD paper:
- Train: subjects 1–25
- Val: subjects 26–28
- Test: subjects 29–31

---

## Configuration

All tunable parameters live in `configs/default.yaml`:

```yaml
depth:
  min_mm: 200
  max_mm: 1500
  colormap: INFERNO

roi:
  x: 60
  y: 80
  w: 104
  h: 60

clip:
  model: ViT-B-32
  pretrained: openai

training:
  epochs: 10
  batch_size: 32
  lr: 0.0001
  frames_per_session: 50
  unfreeze_last_n_blocks: 2

inference:
  stride: 5
  smooth_window: 15
```

---

## Output Format

Both zero-shot and fine-tuned modes produce the same CSV format:

| subject | session | frame | frame_idx | score_on | score_off | prob_on | prob_off | label | label_smooth |
|---|---|---|---|---|---|---|---|---|---|
| subject_01 | normal_01 | 000001.png | 0 | 0.284 | 0.261 | 0.74 | 0.26 | 1 | 1 |
| subject_01 | normal_01 | 000006.png | 5 | 0.251 | 0.279 | 0.31 | 0.69 | 0 | 1 |

`label_smooth` is the temporally smoothed prediction and is the recommended column to use downstream.

---

## Dependencies

See `requirements.txt` for the full list. Core dependencies:

| Package | Purpose |
|---|---|
| `torch` / `torchvision` | Deep learning backend |
| `open-clip-torch` | CLIP model loading and inference |
| `opencv-python` | Depth frame loading and colormap conversion |
| `numpy` / `pandas` | Array ops and CSV I/O |
| `tqdm` | Progress bars |
| `scikit-learn` | AUC / F1 metrics during evaluation |
| `pyyaml` | Config file parsing |

---

## Citation

If you use this project or the DAD dataset, please cite the original paper:

```bibtex
@article{kopuklu2020driver,
  title={Driver Anomaly Detection: A Dataset and Contrastive Learning Approach},
  author={K{\"o}p{\"u}kl{\"u}, Okan and Zheng, Jiapeng and Xu, Hang and Rigoll, Gerhard},
  journal={arXiv preprint arXiv:2009.14660},
  year={2020}
}
```

---

## License

Code in this repo is released under the MIT License. The DAD dataset has its own license — review `DAD_License.pdf` included with the download before using it in any non-research context.
