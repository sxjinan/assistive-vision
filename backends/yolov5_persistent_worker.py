from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent YOLOv5 worker for assistive_vision_dual_model.")
    parser.add_argument("--repo-dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.45)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol_stdout = sys.stdout

    # Keep YOLOv5 import/loading logs off stdout so stdout remains JSONL-only.
    with redirect_stdout(sys.stderr):
        runner = _YoloRunner(args)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            request_id = request.get("id")
            if request.get("cmd") == "shutdown":
                _write(protocol_stdout, {"id": request_id, "ok": True, "shutdown": True})
                break
            image_path = request["image_path"]
            detections, shape = runner.infer(image_path)
            _write(protocol_stdout, {"id": request_id, "ok": True, "shape": shape, "detections": detections})
        except Exception as exc:
            _write(protocol_stdout, {"id": request.get("id") if "request" in locals() else None, "ok": False, "error": str(exc)})
    return 0


class _YoloRunner:
    def __init__(self, args: argparse.Namespace):
        repo_dir = Path(args.repo_dir).resolve()
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

        import cv2  # type: ignore
        import numpy as np  # noqa: F401
        import torch  # type: ignore
        import models.yolo as yolo_module  # type: ignore
        from models.common import DetectMultiBackend  # type: ignore
        from utils.datasets import letterbox  # type: ignore
        from utils.general import check_img_size, non_max_suppression, scale_coords  # type: ignore
        from utils.torch_utils import select_device  # type: ignore

        if not hasattr(yolo_module, "DetectionModel"):
            yolo_module.DetectionModel = yolo_module.Model

        self.cv2 = cv2
        self.torch = torch
        self.letterbox = letterbox
        self.non_max_suppression = non_max_suppression
        self.scale_coords = scale_coords
        self.device = select_device(args.device)
        self.model = DetectMultiBackend(args.weights, device=self.device, dnn=False, data=args.data, fp16=False)
        self.stride = self.model.stride
        self.names = self.model.names
        self.pt = self.model.pt
        self.imgsz = check_img_size([args.imgsz, args.imgsz], s=self.stride)
        self.conf_thres = float(args.conf_thres)
        self.iou_thres = float(args.iou_thres)
        self.model.warmup(imgsz=(1, 3, *self.imgsz))

    def infer(self, image_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
        image_path = str(Path(image_path).resolve())
        im0 = self.cv2.imread(image_path)
        if im0 is None:
            raise RuntimeError(f"failed to read image: {image_path}")

        img = self.letterbox(im0, self.imgsz, stride=self.stride, auto=self.pt)[0]
        img = img.transpose((2, 0, 1))[::-1]
        img = self._as_contiguous(img)
        im = self.torch.from_numpy(img).to(self.device)
        im = im.float() / 255.0
        if len(im.shape) == 3:
            im = im[None]

        pred = self.model(im, augment=False, visualize=False)
        pred = self.non_max_suppression(pred, self.conf_thres, self.iou_thres, classes=None, agnostic=False, max_det=1000)
        det = pred[0]
        detections: list[dict[str, Any]] = []
        if len(det):
            det[:, :4] = self.scale_coords(im.shape[2:], det[:, :4], im0.shape).round()
            for *xyxy, conf, cls in det.tolist():
                class_id = int(cls)
                raw_name = self._name_for_class(class_id)
                detections.append(
                    {
                        "class_id": class_id,
                        "raw_class_name": str(raw_name),
                        "confidence": float(conf),
                        "bbox": [float(v) for v in xyxy],
                    }
                )
        h, w = im0.shape[:2]
        return detections, {"height": int(h), "width": int(w)}

    @staticmethod
    def _as_contiguous(img: Any) -> Any:
        import numpy as np

        return np.ascontiguousarray(img)

    def _name_for_class(self, class_id: int) -> str:
        if isinstance(self.names, dict):
            return str(self.names.get(class_id, class_id))
        if 0 <= class_id < len(self.names):
            return str(self.names[class_id])
        return str(class_id)


def _write(out: Any, payload: dict[str, Any]) -> None:
    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


if __name__ == "__main__":
    raise SystemExit(main())
