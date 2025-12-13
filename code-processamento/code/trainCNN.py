# faster_rcnn_finetune_coco.py
import os
import json
import time
from pathlib import Path
from typing import Optional, Dict, List

import torch
import torchvision
from torchvision.models.detection.faster_rcnn import fasterrcnn_resnet50_fpn
from torchvision.transforms import functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

# For evaluation
# pip install pycocotools
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from fixImageFormat import cross_validation_move_data
from fixImageFormat import move_imgs_origin


class CocoDetectionDataset(Dataset):
    def __init__(self, annotations_json: str, images_root: str, transforms=None):
        """
        annotations_json: path to COCO annotations file
        images_root: root directory where image files are located
        transforms: function(image, target) -> (image, target)
        """
        self.coco = COCO(annotations_json)
        self.img_ids = list(self.coco.getImgIds())
        self.images_root = images_root
        self.transforms = transforms

        # Build contiguous class id mapping: coco_cat_id -> label (1..N)
        cats = self.coco.loadCats(self.coco.getCatIds())
        # Keep original category ids order
        self.coco_cat_ids = [c['id'] for c in cats]
        self.catid2label = {cat_id: i + 1 for i, cat_id in enumerate(self.coco_cat_ids)}
        # reverse mapping label -> original coco id
        self.label2catid = {v: k for k, v in self.catid2label.items()}
        self.num_classes = len(self.coco_cat_ids) + 1  # +1 for background (if needed)

        # Save names
        self.names = {self.catid2label[c['id']]: c['name'] for c in cats}

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = os.path.join(self.images_root, img_info['file_name'])
        image = Image.open(img_path).convert("RGB")
        width, height = img_info['width'], img_info['height']

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        annotations = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        areas = []
        iscrowd = []
        for ann in annotations:
            # ann['bbox'] is [x,y,w,h] in COCO
            x, y, w, h = ann['bbox']
            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h
            boxes.append([x1, y1, x2, y2])
            # map category_id -> contiguous label
            labels.append(self.catid2label[ann['category_id']])
            areas.append(ann.get('area', w * h))
            iscrowd.append(ann.get('iscrowd', 0))

        # Empty dataset case handling
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.tensor([], dtype=torch.int64)
            areas = torch.tensor([], dtype=torch.float32)
            iscrowd = torch.tensor([], dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([img_id]),
            "area": areas,
            "iscrowd": iscrowd
        }

        if self.transforms:
            image, target = self.transforms(image, target)

        # Convert image to tensor
        if not isinstance(image, torch.Tensor):
            image = F.to_tensor(image)  # [C,H,W] float32 in [0,1]

        return image, target

    def get_coco(self):
        return self.coco

    def get_label_map(self):
        # returns label->category id map
        return self.label2catid

    def get_names(self):
        return self.names


# ----------------------------
# Transforms (simple)
# ----------------------------
def train_transforms(image: Image.Image, target: Dict):
    # you can add augmentations here (random flip, color jitter, etc.)
    # Example: random horizontal flip
    if torch.rand(1) < 0.5:
        image = F.hflip(image)
        w, h = image.size
        if "boxes" in target and target["boxes"].numel() > 0:
            boxes = target["boxes"]
            boxes = boxes.clone()
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]
            target["boxes"] = boxes
    return image, target

def val_transforms(image: Image.Image, target: Dict):
    # no augmentation for val
    return image, target


# ----------------------------
# collate_fn for dataloader
# ----------------------------
def collate_fn(batch):
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    return images, targets


# ----------------------------
# Model construction
# ----------------------------
def get_model(num_classes: int, pretrained_backbone: bool = True, freeze_backbone: bool = False):
    """
    num_classes: number of classes including background (i.e., labels max + 1)
    """
    model = fasterrcnn_resnet50_fpn(pretrained=pretrained_backbone, pretrained_backbone=pretrained_backbone)
    # Replace the classifier head
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)

    # Optionally freeze backbone parameters
    if freeze_backbone:
        for name, param in model.backbone.named_parameters():
            param.requires_grad = False

    return model


# ----------------------------
# Training loop
# ----------------------------
def train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=50):
    model.train()
    running_loss = 0.0
    it = 0
    start = time.time()
    for i, (images, targets) in enumerate(data_loader):
        it += 1
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        running_loss += losses.item()
        if (i + 1) % print_freq == 0:
            avg = running_loss / (i + 1)
            print(f"[Epoch {epoch}] Iter {i+1}/{len(data_loader)} - avg_loss: {avg:.4f}")

    epoch_time = time.time() - start
    avg_loss = running_loss / it if it else 0.0
    print(f"Epoch {epoch} finished. Avg loss: {avg_loss:.4f}. Time: {epoch_time:.1f}s")
    return avg_loss


# ----------------------------
# Evaluation helper (COCO API)
# ----------------------------
@torch.no_grad()
def evaluate_coco(model, dataset: CocoDetectionDataset, data_loader: DataLoader, device, results_folder: str):
    model.eval()
    results = []
    coco_gt = dataset.get_coco()
    label2catid = dataset.get_label_map()

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        # outputs is list of dicts
        for output, target in zip(outputs, targets):
            image_id = int(target['image_id'].item())
            boxes = output.get('boxes')
            scores = output.get('scores')
            labels = output.get('labels')
            if boxes is None:
                continue
            boxes = boxes.cpu().numpy()
            scores = scores.cpu().numpy()
            labels = labels.cpu().numpy()
            # boxes -> [x1,y1,x2,y2] -> convert to COCO [x,y,w,h]
            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box
                w = x2 - x1
                h = y2 - y1
                coco_cat_id = label2catid[int(label)]  # map back to original coco category id
                results.append({
                    "image_id": image_id,
                    "category_id": int(coco_cat_id),
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "score": float(score)
                })

    # Save results to json
    os.makedirs(results_folder, exist_ok=True)
    results_path = os.path.join(results_folder, "detections.json")
    with open(results_path, "w") as f:
        json.dump(results, f)

    # Evaluate with COCO API
    coco_dt = coco_gt.loadRes(results_path) if len(results) > 0 else coco_gt.loadRes([])
    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return coco_eval.stats  # 12 summary stats (APs, ARs)

# ...existing code...
def evaluate_checkpoint_extended(checkpoint_path: str, test_ann: str, images_root: str, results_folder: str,
                                 iou_thr: float = 0.5, score_thresh: float = 0.05,
                                 device: Optional[str] = None, batch_size: int = 1, num_workers: int = 2):
    """
    Evaluate checkpoint and return dict with:
      - map: mAP @[.5:.95]
      - map50: mAP@0.5
      - map75: mAP@0.75
      - precision, recall, f1 computed by greedy matching at iou_thr and score_thresh
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    dataset = CocoDetectionDataset(test_ann, f"{images_root}/test/", transforms=val_transforms)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, collate_fn=collate_fn)

    num_classes = len(dataset.get_coco().getCatIds()) + 1
    model = get_model(num_classes=num_classes, pretrained_backbone=False)
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    results = []
    # counters for TP/FP/FN
    TP = 0
    FP = 0
    FN = 0

    def iou(boxA, boxB):
        # boxes: [x1,y1,x2,y2]
        xa1, ya1, xa2, ya2 = boxA
        xb1, yb1, xb2, yb2 = boxB
        inter_x1 = max(xa1, xb1)
        inter_y1 = max(ya1, yb1)
        inter_x2 = min(xa2, xb2)
        inter_y2 = min(ya2, yb2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        areaA = max(0.0, (xa2 - xa1) * (ya2 - ya1))
        areaB = max(0.0, (xb2 - xb1) * (yb2 - yb1))
        union = areaA + areaB - inter_area
        return inter_area / union if union > 0 else 0.0

    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        for output, target in zip(outputs, targets):
            image_id = int(target['image_id'].item())

            pred_boxes = output.get('boxes')
            pred_scores = output.get('scores')
            pred_labels = output.get('labels')

            if pred_boxes is None or len(pred_boxes) == 0:
                filtered_preds = []
            else:
                # detach tensors before converting to numpy to avoid "requires_grad" error
                pred_boxes = pred_boxes.detach().cpu().numpy()
                pred_scores = pred_scores.detach().cpu().numpy()
                pred_labels = pred_labels.detach().cpu().numpy()
                # filter by score
                keep = pred_scores >= score_thresh
                pred_boxes = pred_boxes[keep]
                pred_scores = pred_scores[keep]
                pred_labels = pred_labels[keep]
                # sort by score desc
                order = np.argsort(-pred_scores)
                pred_boxes = pred_boxes[order]
                pred_scores = pred_scores[order]
                pred_labels = pred_labels[order]

            gt_boxes = target['boxes'].cpu().numpy() if target['boxes'].numel() else np.zeros((0,4))
            gt_labels = target['labels'].cpu().numpy() if target['labels'].numel() else np.zeros((0,), dtype=int)
            matched_gt = np.zeros(len(gt_boxes), dtype=bool)

            # record detections for COCO json
            for box, score, label in zip(pred_boxes, pred_scores, pred_labels):
                x1, y1, x2, y2 = box
                w = float(x2 - x1)
                h = float(y2 - y1)
                coco_cat_id = dataset.get_label_map().get(int(label), int(label))
                results.append({
                    "image_id": image_id,
                    "category_id": int(coco_cat_id),
                    "bbox": [float(x1), float(y1), w, h],
                    "score": float(score)
                })

            # greedy matching predictions -> gt (require same label)
            for pbox, plabel in zip(pred_boxes, pred_labels):
                best_i = -1
                best_iou = 0.0
                for gi, (gbox, glabel) in enumerate(zip(gt_boxes, gt_labels)):
                    if matched_gt[gi]:
                        continue
                    if int(glabel) != int(plabel):
                        continue
                    iou_v = iou(pbox, gbox)
                    if iou_v >= iou_thr and iou_v > best_iou:
                        best_iou = iou_v
                        best_i = gi
                if best_i >= 0:
                    TP += 1
                    matched_gt[best_i] = True
                else:
                    FP += 1
            FN += int(np.sum(~matched_gt))

    # save detections.json
    os.makedirs(results_folder, exist_ok=True)
    results_path = os.path.join(results_folder, "detections.json")
    with open(results_path, "w") as f:
        json.dump(results, f)

    # run COCOeval to get mAPs
    coco_gt = dataset.get_coco()
    coco_dt = coco_gt.loadRes(results_path) if len(results) > 0 else coco_gt.loadRes([])
    coco_eval = COCOeval(coco_gt, coco_dt, iouType='bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    stats = coco_eval.stats  # numpy array length 12

    map_all = float(stats[0]) if stats is not None else 0.0
    map50 = float(stats[1]) if stats is not None else 0.0
    map75 = float(stats[2]) if stats is not None else 0.0

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    metrics = {
        "map": map_all,
        "map50": map50,
        "map75": map75,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "TP": TP,
        "FP": FP,
        "FN": FN,
    }

    print(metrics)
    return metrics
# ----------------------------
# Main training runner
# ----------------------------
def main(
    train_ann="/path/to/annotations_train.json",
    val_ann="/path/to/annotations_val.json",
    images_root="/path/to/images",
    output_dir="./runs/fasterrcnn",
    epochs=12,
    batch_size=4,
    lr=0.005,
    device=None,
    num_workers=4,
    freeze_backbone=False,
    pretrained_backbone=True,
    it = 0,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)

    # Dataset and dataloaders
    train_dataset = CocoDetectionDataset(train_ann, f"{images_root}/train/", transforms=train_transforms)
    val_dataset = CocoDetectionDataset(val_ann, f"{images_root}/valid/", transforms=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=num_workers,
                            collate_fn=collate_fn)

    num_classes = len(train_dataset.get_coco().getCatIds()) + 1  # background + categories

    model = get_model(num_classes=num_classes, pretrained_backbone=pretrained_backbone,
                      freeze_backbone=freeze_backbone)
    model.to(device)

    # Optimizer & scheduler
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.1)

    best_map = 0.0
    os.makedirs(output_dir, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch, print_freq=50)
        lr_scheduler.step()

        # Save checkpoint every epoch
        if epoch % 5 == 0:
            ckpt_path = os.path.join(output_dir, f"it{i}/checkpoint_epoch_{epoch}.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "lr_scheduler_state_dict": lr_scheduler.state_dict(),
            }, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")

        # run COCO evaluation on validation set
        results_dir = os.path.join(output_dir, f"it{i}/eval_epoch_{epoch}")
        stats = evaluate_coco(model, val_dataset, val_loader, device, results_dir)
        # stats[0] is AP @[.5:.95] (mAP)
        current_map = float(stats[0]) if stats is not None else 0.0
        if current_map > best_map:
            best_map = current_map
            best_path = os.path.join(output_dir, "best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"New best mAP: {best_map:.4f} saved to {best_path}")

    print("Training finished.")

if __name__ == "__main__":
    train_annotations="/home/eduardocampos/Soybean/WEED6C-coco_formated/train/train_data.json"
    val_annotations="/home/eduardocampos/Soybean/WEED6C-coco_formated/test/test_data.json"
    images_root="/home/eduardocampos/Soybean/WEED6C-coco_formated/"
    output_dir="/home/eduardocampos/Soybean/WEED6C-coco_formated"  # folder containing all images referenced by jsons

    print("2")
    # for i in range(5):
    #     cross_validation_move_data(i)
    #     main(
    #         train_ann=train_annotations,
    #         val_ann=val_annotations,
    #         images_root=images_root,
    #         output_dir=output_dir,
    #         epochs=30,
    #         batch_size=16,
    #         lr=0.005,
    #         device=None,
    #         num_workers=4,
    #         freeze_backbone=False,
    #         pretrained_backbone=True,
    #         it=i
    #     )
    #     move_imgs_origin("/home/eduardocampos/Soybean/WEED6C-coco_formated")

    results = []
    for i in range(5):
        cross_validation_move_data(i)
        print(evaluate_checkpoint_extended(
            f"/home/eduardocampos/Soybean/WEED6C-coco_formated/it{i}/checkpoint_epoch_30.pth",
            "/home/eduardocampos/Soybean/WEED6C-coco_formated/test/test_data.json",
            "/home/eduardocampos/Soybean/WEED6C-coco_formated",
            "/home/eduardocampos/Soybean/WEED6C-coco_formated/it{i}/test_eval",
            iou_thr=0.5,
            score_thresh=0.3,
            batch_size=1,
            num_workers=2))
        move_imgs_origin("/home/eduardocampos/Soybean/WEED6C-coco_formated")

