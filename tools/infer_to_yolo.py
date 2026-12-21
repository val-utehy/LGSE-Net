"""Run a trained detector on an image folder and save predictions as YOLO txt files.

Each image gets <image_stem>.txt with one line per detection:
    <class_id> <cx> <cy> <w> <h> [<conf>]
where coordinates are normalized to [0, 1] by the image width/height, and
class_id follows the order given by --names (same order as YOLO data.yaml).

Example:
    python tools/infer_to_yolo.py \
        --image-dir /path/to/exdark_2class/images/test \
        --model-config configs/salience_detr/salience_detr_resnet50_800_1333.py \
        --checkpoint checkpoints/.../best_ap50.pth \
        --out-dir results/yolo_txt_test \
        --names car person --conf 0.25
"""
import argparse
import os
import sys
from typing import Dict

import cv2
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from util.lazy_load import Config  # noqa: E402
from util.utils import load_checkpoint, load_state_dict  # noqa: E402
from util.visualize import plot_bounding_boxes_on_image_cv2  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Inference to YOLO txt format")
    parser.add_argument("--image-dir", type=str, required=True)
    parser.add_argument("--model-config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument(
        "--names", type=str, nargs="+", required=True,
        help="class names in YOLO index order, e.g. --names car person",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="minimum score to keep a box")
    parser.add_argument("--no-save-conf", action="store_true", help="do not append the score column")
    # visualization
    parser.add_argument("--show-dir", type=str, default=None, help="also save images with drawn boxes here")
    parser.add_argument("--box-thick", type=int, default=2)
    parser.add_argument("--font-scale", type=float, default=0.5)
    parser.add_argument("--fill-alpha", type=float, default=0.2)
    return parser.parse_args()


def load_image(path):
    # IMREAD_COLOR always gives 3-channel BGR (handles grayscale / RGBA files)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image.transpose(2, 0, 1).copy())


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Config(args.model_config).model.eval()
    checkpoint = load_checkpoint(args.checkpoint)
    if isinstance(checkpoint, Dict) and "model" in checkpoint:
        checkpoint = checkpoint["model"]
    load_state_dict(model, checkpoint)
    model = model.to(device)

    # model label index -> class name (registered from the training dataset);
    # map by name so COCO category ids (e.g. car=1, person=2) become YOLO ids (car=0, person=1)
    model_classes = list(model.CLASSES)
    name_to_yolo = {name: i for i, name in enumerate(args.names)}
    label_to_yolo = {i: name_to_yolo[n] for i, n in enumerate(model_classes) if n in name_to_yolo}
    missing = [n for n in args.names if n not in model_classes]
    if missing:
        print(f"[WARN] classes {missing} not found in model classes {model_classes}")
    print(f"model label -> YOLO id: { {model_classes[k]: v for k, v in label_to_yolo.items()} }")

    images = sorted(
        f for f in os.listdir(args.image_dir) if os.path.splitext(f)[1].lower() in IMG_EXTS
    )
    assert images, f"No images found in {args.image_dir}"
    os.makedirs(args.out_dir, exist_ok=True)
    if args.show_dir:
        os.makedirs(args.show_dir, exist_ok=True)

    num_boxes = 0
    with torch.inference_mode():
        for name in tqdm(images):
            image = load_image(os.path.join(args.image_dir, name))
            if image is None:
                print(f"[WARN] cannot read {name}, skipped")
                continue
            h, w = image.shape[-2:]
            pred = model(image.unsqueeze(0).to(device))[0]
            boxes = pred["boxes"].float().cpu().numpy()  # xyxy, pixels of the original image
            labels = pred["labels"].cpu().numpy()
            scores = pred["scores"].float().cpu().numpy()

            lines, kept = [], []
            for (x1, y1, x2, y2), label, score in zip(boxes, labels, scores):
                if score < args.conf or int(label) not in label_to_yolo:
                    continue
                x1, x2 = np.clip([x1, x2], 0, w)
                y1, y2 = np.clip([y1, y2], 0, h)
                bw, bh = x2 - x1, y2 - y1
                if bw <= 0 or bh <= 0:
                    continue
                cx, cy = x1 + bw / 2, y1 + bh / 2
                line = f"{label_to_yolo[int(label)]} {cx / w:.6f} {cy / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                if not args.no_save_conf:
                    line += f" {score:.6f}"
                lines.append(line)
                kept.append((x1, y1, x2, y2, label_to_yolo[int(label)], score))

            if args.show_dir:
                # the plot function takes BGR here and returns BGR (same convention as inference.py)
                vis = cv2.cvtColor(image.permute(1, 2, 0).numpy(), cv2.COLOR_RGB2BGR)
                if kept:
                    k = np.array(kept, dtype=np.float32)
                    vis = plot_bounding_boxes_on_image_cv2(
                        image=vis,
                        boxes=k[:, :4],
                        labels=k[:, 4].astype(np.int64),
                        scores=k[:, 5],
                        classes=args.names,
                        show_conf=0.0,
                        font_scale=args.font_scale,
                        box_thick=args.box_thick,
                        fill_alpha=args.fill_alpha,
                        text_alpha=1.0,
                    )
                if not cv2.imwrite(os.path.join(args.show_dir, name), vis):
                    print(f"[WARN] cannot write image {name}")

            # always write a file (empty = no detection), like YOLO's save_txt
            with open(os.path.join(args.out_dir, os.path.splitext(name)[0] + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            num_boxes += len(lines)

    print(f"Saved {len(images)} txt files ({num_boxes} boxes) to {os.path.abspath(args.out_dir)}")
    if args.show_dir:
        print(f"Saved visualizations to {os.path.abspath(args.show_dir)}")


if __name__ == "__main__":
    main()
