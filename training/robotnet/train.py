"""Fine-tune the robot detector.

    python -m training.robotnet.train images labels work output.onnx --held qm17 qm78 utah_qm15 --start yolo26n.pt

images, labels and work are folders. ultralytics (AGPL-3.0) has to be installed separately. Nothing goes online, and
your own ultralytics settings are not changed.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from multiview.robotnet import CANVAS

from .compose import SIDE, compose, load, match_of


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the robot detection network")
    parser.add_argument("images", type=Path, help="screenshots of the main and small views (match_view_frame.png)")
    parser.add_argument("labels", type=Path, help="label files (*.json)")
    parser.add_argument("work", type=Path, help="folder for the training images and intermediate weights")
    parser.add_argument("output", type=Path, help="output .onnx file")
    parser.add_argument("--start", type=Path, required=True, help="weights to start from")
    parser.add_argument("--held", nargs="+", required=True, help="matches kept out of training and only used for checking")
    parser.add_argument("--skip", nargs="*", default=[], help="matches to leave out completely")
    parser.add_argument("--count", type=int, default=3600, help="number of training images to make")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--rate", type=float, default=7e-4, help="initial learning rate")
    parser.add_argument("--freeze", type=int, default=0, help="freeze the first N layers; saves time when continuing from trained weights")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    labels = {name: robots for name, robots in load(args.labels).items() if match_of(name) not in args.skip}
    taught, judged = compose(args.images, labels, args.work / "data", args.count, args.held)
    if not judged:
        parser.error("none of the --held matches have labels, so there is nothing to check against")
    print(f"training: {taught} screenshots -> {args.count} images; held out: {judged} screenshots", flush=True)
    weights = fine_tune(args.work, args.start, args.epochs, args.batch, args.rate, args.threads, args.freeze)
    export(weights, args.output)
    print(f"wrote {args.output}")


def _quietly(work: Path) -> None:
    """Keep ultralytics offline and its settings in work. Has to run before ultralytics is imported."""
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str((work / "settings").resolve()))
    (work / "settings").mkdir(parents=True, exist_ok=True)


def fine_tune(work: Path, start: Path, epochs: int, batch: int, rate: float, threads: int, freeze: int = 0) -> Path:
    """Fine-tune and return the best weights file.

    The training images already contain the random changes, so YOLO's own mosaic, shift, scale and flip are off.
    """
    _quietly(work)
    import torch
    from ultralytics import YOLO, settings

    torch.set_num_threads(threads)
    settings.update({"sync": False, "runs_dir": str(work / "runs")})
    YOLO(str(start)).train(
        data=str(work / "data" / "data.yaml"), imgsz=SIDE, epochs=epochs, batch=batch, freeze=freeze or None, device="cpu", workers=2,
        optimizer="AdamW", lr0=rate, lrf=0.02, cos_lr=True, warmup_epochs=0.5, weight_decay=5e-4,
        mosaic=0, translate=0, scale=0, fliplr=0, hsv_h=0.01, hsv_s=0.3, hsv_v=0.2, close_mosaic=0,
        amp=False, plots=False, patience=0, cache=False, project=str((work / "runs").resolve()), name="robots", exist_ok=True)
    return work / "runs" / "robots" / "weights" / "best.pt"


def export(weights: Path, output: Path) -> None:
    from ultralytics import YOLO

    made = YOLO(str(weights)).export(format="onnx", imgsz=CANVAS, opset=17, simplify=False, dynamic=False, device="cpu")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(made, output)


if __name__ == "__main__":
    main()
