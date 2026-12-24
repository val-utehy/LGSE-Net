<div align="center">

# LGSE-Net

### LSE-Net: Luminance-Guided Saliency Estimation Network for Person Detection in Blurred Scenes
<p align="center">
  <img src="images/Fig1.jpg" width="85%"><br>
  <sub><b>Figure 1.</b> Overall architecture of LSE-Net</sub>
</p>
</div>

---
# Installation

> [!IMPORTANT]
> Python **3.11** is recommended for running this project.
>
> The code requires `python>=3.8`, `torch>=1.12.1` and `torchvision>=0.13.1`. The custom CUDA operators in `models/bricks/ops` are compiled automatically (via `ninja`) the first time the model runs, so a CUDA toolkit matching your PyTorch build is needed for GPU use.

---

## Option 1: Environment Setup with Conda

### Step 1: Create a Conda environment

```bash
conda create -n LGSE-Net python=3.11 -y
conda activate LGSE-Net
```

### Step 2: Clone the repository

```bash
git clone https://github.com/val-utehy/LGSE-Net.git
cd LGSE-Net
```

> [!NOTE]
> This repository is private. Make sure your GitHub account has permission to access it before cloning.

### Step 3: Install PyTorch

Install PyTorch and Torchvision for your CUDA version following [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Step 4: Install the other dependencies

```bash
pip install -r requirements.txt
```

---

## Option 2: Environment Setup with Python venv

Make sure Python 3.11 is available:

```bash
python3.11 --version
```

### Step 1: Create a virtual environment

```bash
python3.11 -m venv LGSE-Net
```

### Step 2: Activate the environment

Linux or macOS:

```bash
source LGSE-Net/bin/activate
```

Windows Command Prompt:

```bash
LGSE-Net\Scripts\activate
```

Windows PowerShell:

```powershell
LGSE-Net\Scripts\Activate.ps1
```

### Step 3: Install the dependencies

Clone the repository as in Option 1, Step 2, then install PyTorch and the remaining packages in the activated environment:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Verify the Environment

After installation, verify the Python, PyTorch, and Accelerate installations:

```bash
python --version
pip show torch
pip show accelerate
```

Check whether CUDA is available:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA version:', torch.version.cuda)"
```

---

# Dataset Preparation

Datasets use the COCO annotation format. Organize your data as follows:

```text
dataset/
  ├── train2017/
  ├── val2017/
  └── annotations/
      ├── instances_train2017.json
      └── instances_val2017.json
```

Use [`tools/visualize_datasets.py`](tools/visualize_datasets.py) to check that the annotations are correct:

```bash
python tools/visualize_datasets.py \
  --coco-img path/to/dataset/val2017 \
  --coco-ann path/to/dataset/annotations/instances_val2017.json \
  --show-dir visualize_dataset/
```

> [!NOTE]
> In the model configs under [`configs/salience_detr`](configs/salience_detr), `num_classes` must be larger than `max_category_id + 1` of your dataset (the default is `91`).

---

# Training

Train script will be updated soon.
<!-- Edit [`configs/train_config.py`](configs/train_config.py) before training. The main settings are:

| Setting | Description |
|---|---|
| `coco_path` | Path to the dataset root |
| `model_path` | Model config, e.g. `configs/salience_detr/das_detr_resnet18_800_1333.py` |
| `num_epochs`, `batch_size`, `learning_rate` | Training schedule |
| `resume_from_checkpoint` | A checkpoint folder to resume, or a `.pth` file to fine-tune |
| `output_dir` | Where checkpoints are saved (default: `checkpoints/{model_name}`) |

Training uses `accelerate`. Select GPUs with `CUDA_VISIBLE_DEVICES`; without it, all available GPUs are used:

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch main.py      # 1 GPU
CUDA_VISIBLE_DEVICES=0,1 accelerate launch main.py    # 2 GPUs
```

### Arguments

| Argument | Default | Description |
|---|---:|---|
| `--config-file` | `configs/train_config.py` | Path to the training config |
| `--mixed-precision` | `None` | `no`, `fp16`, `bf16`, or `fp8` |
| `--accumulate-steps` | `1` | Gradient accumulation steps |
| `--seed` | `None` | Random seed |
| `--use-deterministic-algorithms` | Disabled | Use deterministic algorithms |
| `--dynamo-backend` | `no` | torch dynamo backend | -->

---

# Evaluation

Evaluate a checkpoint with [`test.py`](test.py):

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch test.py \
  --coco-path path/to/dataset \
  --model-config configs/salience_detr/das_detr_resnet18_800_1333.py \
  --checkpoint path/to/best_ap.pth \
  --result result.json \
  --show-dir visualization/
```

To evaluate a saved result file instead of a model, give `--result` without `--model-config`:

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch test.py \
  --coco-path path/to/dataset \
  --result result.json
```

### Arguments

| Argument | Default | Description |
|---|---:|---|
| `--coco-path` | Required | Path to the dataset root |
| `--subset` | `val` | Dataset split |
| `--model-config` | `None` | Path to the model config |
| `--checkpoint` | `None` | Path or URL of the checkpoint |
| `--result` | `None` | JSON file to save (or read) detection results |
| `--show-dir` | `None` | Directory to save visualized detections |
| `--show-conf` | `0.5` | Confidence threshold for visualization |
| `--workers` | `2` | DataLoader workers |
| `--seed` | `42` | Random seed |

---

# Inference

Inference can be run through either the Python API or the provided command-line script.

---

## Option 1: Inference with the Python API

```python
import cv2
import torch

from util.lazy_load import Config
from util.utils import load_checkpoint, load_state_dict
from util.visualize import plot_bounding_boxes_on_image_cv2


model_config = "configs/salience_detr/das_detr_resnet18_800_1333.py"
checkpoint_path = "path/to/best_ap.pth"
image_path = "path/to/image.jpg"

device = "cuda" if torch.cuda.is_available() else "cpu"

model = Config(model_config).model.eval()
checkpoint = load_checkpoint(checkpoint_path)
if isinstance(checkpoint, dict) and "model" in checkpoint:
    checkpoint = checkpoint["model"]
load_state_dict(model, checkpoint)
model = model.to(device)

image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
torch_image = torch.tensor(image.transpose(2, 0, 1)).to(device)

with torch.inference_mode():
    prediction = model([torch_image])[0]

prediction = {k: v.cpu() for k, v in prediction.items()}
print(f"Detections: {len(prediction['boxes'])}")

result = plot_bounding_boxes_on_image_cv2(
    image=image,
    boxes=prediction["boxes"],
    labels=prediction["labels"],
    scores=prediction["scores"],
    classes=model.CLASSES,
    show_conf=0.5,
)
cv2.imwrite("result.jpg", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
```

See [`inference.ipynb`](inference.ipynb) for a step-by-step example with visualization.

---

## Option 2: Inference with `inference.py`

Run inference on an image folder:

```bash
python inference.py \
  --image-dir path/to/images \
  --model-config configs/salience_detr/das_detr_resnet18_800_1333.py \
  --checkpoint path/to/best_ap.pth \
  --show-dir runs/predict
```

### Arguments

| Argument | Default | Description |
|---|---:|---|
| `--image-dir` | Required | Path to an image directory |
| `--model-config` | Required | Path to the model config |
| `--checkpoint` | Required | Path to the model checkpoint |
| `--show-dir` | `None` | Directory to save annotated images |
| `--show-conf` | `0.5` | Confidence threshold for visualization |
| `--workers` | `2` | DataLoader workers |
| `--font-scale` | `1.0` | Label font scale |
| `--box-thick` | `1` | Box line thickness |
| `--seed` | `42` | Random seed |

---

## Save Predictions in YOLO Format

[`tools/infer_to_yolo.py`](tools/infer_to_yolo.py) writes one `<image_stem>.txt` per image (`<class_id> <cx> <cy> <w> <h> [<conf>]`, normalized):

```bash
python tools/infer_to_yolo.py \
  --image-dir path/to/images \
  --model-config configs/salience_detr/das_detr_resnet18_800_1333.py \
  --checkpoint path/to/best_ap.pth \
  --out-dir results/yolo_txt \
  --names person --conf 0.25
```

---

# Benchmark

Measure inference speed, memory and parameters of a model:

```bash
python tools/benchmark_model.py --model-config configs/salience_detr/das_detr_resnet18_800_1333.py
```

---

# Model Export

## Export to ONNX

```bash
python tools/pytorch2onnx.py \
  --model-config configs/salience_detr/das_detr_resnet18_800_1333.py \
  --checkpoint path/to/best_ap.pth \
  --save-file model.onnx \
  --simplify \
  --verify
```

`--simplify` simplifies the exported file with `onnxsim`, and `--verify` checks the error between the ONNX and PyTorch models. Other options: `--shape` (default `1333 800`) and `--opset-version` (default `17`). For inference with the ONNX file, see `ONNXDetector` in [`tools/pytorch2onnx.py`](tools/pytorch2onnx.py).

---

# Acknowledgement

The codebase is built upon Salience-DETR: https://github.com/xiuqhou/Salience-DETR
We sincerely thank their contribution to the object detection community.

---
