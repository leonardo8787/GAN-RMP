
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import supervision as sv
from matplotlib.colors import LinearSegmentedColormap
from fixImageFormat import convert_coco_to_yolo,cross_validation_move_data
from fixImageFormat import move_imgs_origin 
from fixImageFormat import change_dir 
import pandas as pd
# 1. Import the backend selector
import matplotlib
# 2. Set the backend to 'Agg'
matplotlib.use('Agg')
# 3. Now, safely import pyplot
import matplotlib.pyplot as plt
from pathlib import Path

import math

def iou_xyxy(box1, box2):
    # box: [x1,y1,x2,y2]
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area1 = max(0.0, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union = area1 + area2 - inter
    if union == 0.0:
        return 0.0
    return inter / union

def load_ground_truths(labels_dir, images_dir):
    # returns dict image_id -> list of gt dicts {cls, bbox=[x1,y1,x2,y2]}
    gts = {}
    labels_path = Path(labels_dir)

    # If labels_dir is a COCO json file, parse it
    if labels_path.is_file() and labels_path.suffix.lower() == ".json":
        import json
        with open(labels_path, "r") as f:
            coco = json.load(f)
        images_info = {img["id"]: img["file_name"] for img in coco.get("images", [])}
        for ann in coco.get("annotations", []):
            file_name = images_info.get(ann["image_id"])
            if not file_name:
                continue
            image_stem = Path(file_name).stem
            # try direct path, then recursive search
            img_path = Path(images_dir) / file_name
            if not img_path.exists():
                matches = list(Path(images_dir).glob(f"**/{file_name}"))
                img_path = matches[0] if matches else None
            if img_path is None or not img_path.exists():
                # try by stem with any extension
                matches = list(Path(images_dir).glob(f"**/{image_stem}.*"))
                img_path = matches[0] if matches else None
            if img_path is None or not Path(img_path).exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            x, y, bw, bh = ann["bbox"]  # COCO: x,y,w,h (pixels)
            x1 = float(max(0.0, x))
            y1 = float(max(0.0, y))
            x2 = float(min(w, x + bw))
            y2 = float(min(h, y + bh))
            cls = int(ann.get("category_id", 0))
            gts.setdefault(image_stem, []).append({"cls": cls, "bbox": [x1, y1, x2, y2]})
        print(f"[debug] loaded {sum(len(v) for v in gts.values())} GT boxes from COCO json {labels_dir} for {len(gts)} images")
        return gts

    # Otherwise assume YOLO txt format (search recursively)
    txt_files = list(labels_path.glob("**/*.txt"))
    print(f"[debug] found {len(txt_files)} label txt files in {labels_dir}")
    for txt in txt_files:
        image_stem = txt.stem
        # look for image in images_dir (try common extensions and recursive)
        img_path_jpg = Path(images_dir) / (image_stem + ".jpg")
        img_path_png = Path(images_dir) / (image_stem + ".png")
        img_path = img_path_jpg if img_path_jpg.exists() else img_path_png
        if not img_path.exists():
            matches = list(Path(images_dir).glob(f"**/{image_stem}.*"))
            img_path = matches[0] if matches else None
        if img_path is None or not Path(img_path).exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = []
        with open(txt, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                cls = int(parts[0])
                cx = float(parts[1]); cy = float(parts[2]); bw = float(parts[3]); bh = float(parts[4])
                x1 = (cx - bw/2) * w
                y1 = (cy - bh/2) * h
                x2 = (cx + bw/2) * w
                y2 = (cy + bh/2) * h
                boxes.append({"cls": cls, "bbox": [x1, y1, x2, y2]})
        if boxes:
            gts[image_stem] = boxes
    print(f"[debug] loaded ground truths for {len(gts)} images (total boxes: {sum(len(v) for v in gts.values())})")
    return gts


def collect_predictions(model, images_dir, conf=0.001):
    preds = {}  # image_id -> list of pred dicts {cls, bbox, conf}
    img_paths = sorted(Path(images_dir).glob("*"))
    for img in img_paths:
        if img.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
            continue
        image_id = img.stem
        r = model.predict(source=str(img), conf=conf, verbose=False)
        # ultralytics returns a list-like of Results; take first
        if len(r) == 0:
            preds[image_id] = []
            continue
        res = r[0]
        boxes = []
        # try access xyxy, cls and conf robustly
        try:
            xyxy = res.boxes.xyxy.cpu().numpy()  # N x 4
            cls = res.boxes.cls.cpu().numpy().astype(int)  # N
            confs = res.boxes.conf.cpu().numpy()  # N
        except Exception:
            # fallback: use attributes directly (no .cpu())
            try:
                xyxy = res.boxes.xyxy.numpy()
                cls = res.boxes.cls.numpy().astype(int)
                confs = res.boxes.conf.numpy()
            except Exception:
                # if no boxes
                xyxy = []
                cls = []
                confs = []
        for k in range(len(xyxy)):
            boxes.append({"cls": int(cls[k]), "bbox": [float(xyxy[k][0]), float(xyxy[k][1]), float(xyxy[k][2]), float(xyxy[k][3])], "conf": float(confs[k])})
        preds[image_id] = boxes
    return preds

def compute_map_and_pr(preds, gts, iou_thresholds=[0.5, 0.75]):
    # gather classes
    classes = set()
    for boxes in gts.values():
        for b in boxes:
            classes.add(b["cls"])
    for boxes in preds.values():
        for b in boxes:
            classes.add(b["cls"])
    classes = sorted(list(classes))
    if len(classes) == 0:
        return {"map50":0.0,"map75":0.0,"map":0.0,"mp":0.0,"mr":0.0}
    maps = []
    # compute per IoU threshold
    for iou_thr in iou_thresholds:
        aps = []
        total_tp = 0
        total_fp = 0
        total_gt = 0
        for cls in classes:
            # collect all predictions of this class across images
            all_preds = []
            for img_id, boxes in preds.items():
                for p in boxes:
                    if p["cls"] == cls:
                        all_preds.append({"image_id": img_id, "conf": p["conf"], "bbox": p["bbox"]})
            # ground truths per image for this class
            gt_per_image = {}
            for img_id, boxes in gts.items():
                gt_per_image[img_id] = [b["bbox"] for b in boxes if b["cls"] == cls]
            npos = sum(len(v) for v in gt_per_image.values())
            total_gt += npos
            if len(all_preds) == 0:
                # no preds -> AP zero
                aps.append(0.0)
                continue
            # sort preds by confidence desc
            all_preds.sort(key=lambda x: x["conf"], reverse=True)
            tp = [0]*len(all_preds)
            fp = [0]*len(all_preds)
            matched = {img: [False]*len(gt_per_image.get(img, [])) for img in gt_per_image}
            for idx, p in enumerate(all_preds):
                best_iou = 0.0
                best_gt_idx = -1
                gts_img = gt_per_image.get(p["image_id"], [])
                for gi, gbox in enumerate(gts_img):
                    iou = iou_xyxy(p["bbox"], gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gi
                if best_iou >= iou_thr and best_gt_idx >= 0 and not matched[p["image_id"]][best_gt_idx]:
                    tp[idx] = 1
                    matched[p["image_id"]][best_gt_idx] = True
                else:
                    fp[idx] = 1
            # accumulate for class AP
            tp_cum = []
            fp_cum = []
            s_tp = 0
            s_fp = 0
            for t,f in zip(tp,fp):
                s_tp += t
                s_fp += f
                tp_cum.append(s_tp)
                fp_cum.append(s_fp)
            precisions = []
            recalls = []
            for s_t, s_f in zip(tp_cum, fp_cum):
                prec = s_t / (s_t + s_f) if (s_t + s_f) > 0 else 0.0
                rec = s_t / npos if npos > 0 else 0.0
                precisions.append(prec)
                recalls.append(rec)
            # AP - integrate precision-recall curve (trapz). Ensure curve starts at 0 rec and ends at 1 for stability.
            if len(recalls) == 0:
                ap = 0.0
            else:
                # sort by recall
                import numpy as np
                rec = np.array(recalls)
                prec = np.array(precisions)
                # ensure monotonic precision
                for i in range(len(prec)-2, -1, -1):
                    prec[i] = max(prec[i], prec[i+1])
                # include boundary points
                mrec = np.concatenate(([0.0], rec, [1.0]))
                mpre = np.concatenate(([0.0], prec, [0.0]))
                # compute area
                ap = 0.0
                for i in range(len(mrec)-1):
                    ap += (mrec[i+1] - mrec[i]) * mpre[i+1]
            aps.append(ap)
            total_tp += sum(tp)
            total_fp += sum(fp)
        maps.append(sum(aps)/len(aps) if len(aps)>0 else 0.0)
        # compute overall precision and recall at this iou thresh using total_tp,total_fp,total_gt
    map50 = maps[0] if len(maps)>0 else 0.0
    map75 = maps[1] if len(maps)>1 else 0.0
    m_ap = sum(maps)/len(maps) if len(maps)>0 else 0.0
    # For mp and mr compute overall using IoU=0.5 (as approximation)
    # recompute total_tp/total_fp/total_gt at 0.5
    iou_thr = 0.5
    total_tp = 0
    total_fp = 0
    total_gt = 0
    for cls in classes:
        all_preds = []
        for img_id, boxes in preds.items():
            for p in boxes:
                if p["cls"] == cls:
                    all_preds.append({"image_id": img_id, "conf": p["conf"], "bbox": p["bbox"]})
        gt_per_image = {}
        for img_id, boxes in gts.items():
            gt_per_image[img_id] = [b["bbox"] for b in boxes if b["cls"] == cls]
        npos = sum(len(v) for v in gt_per_image.values())
        total_gt += npos
        if len(all_preds) == 0:
            continue
        all_preds.sort(key=lambda x: x["conf"], reverse=True)
        matched = {img: [False]*len(gt_per_image.get(img, [])) for img in gt_per_image}
        for p in all_preds:
            best_iou = 0.0; best_gt_idx = -1
            gts_img = gt_per_image.get(p["image_id"], [])
            for gi, gbox in enumerate(gts_img):
                iou = iou_xyxy(p["bbox"], gbox)
                if iou > best_iou:
                    best_iou = iou; best_gt_idx = gi
            if best_iou >= iou_thr and best_gt_idx >= 0 and not matched[p["image_id"]][best_gt_idx]:
                total_tp += 1
                matched[p["image_id"]][best_gt_idx] = True
            else:
                total_fp += 1
    mp = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    mr = total_tp / total_gt if total_gt > 0 else 0.0
    return {"map50": map50, "map75": map75, "map": m_ap, "mp": mp, "mr": mr}


def evaluate_model_with_predict(model, images_dir, labels_dir, iou_thresholds=[0.5,0.75], conf=0.5):
    # collect ground truths and predictions (preds use given conf threshold)
    gts = load_ground_truths(labels_dir, images_dir)
    preds = collect_predictions(model, images_dir, conf=conf)
    metrics = compute_map_and_pr(preds, gts, iou_thresholds=iou_thresholds)
    return metrics


def validade_Yolos():
    values = []
    for i in range(5,10):
        cross_validation_move_data(i-5)
        convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/test/test_data.json",
                        output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/test")
        convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/train/train_data.json",
                        output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/train")
        convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/valid/valid_data.json",
                        output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/valid")
        change_dir("Yolo")
        for j in range(1,7):
            file =  f"/home/eduardocampos/Soybean/models/runs/detect/train{j+6*i}/weights/best.pt"
            # try:
            print(f"train{j+6*i}")
            model = YOLO(file)
            results = model.val(data="/home/eduardocampos/Soybean/YOLO_dataset/dataset.yaml",split = "test",iou = 0.5,conf=0.5,project="/home/eduardocampos/Soybean/YOLO_dataset")
            values.append([results.box.map50,results.box.map75,results.box.map,results.box.mp,results.box.mr])
        # except:

        move_imgs_origin("/home/eduardocampos/Soybean/YOLO_dataset/images")

    values = pd.DataFrame(values)
    print(values)
    values = values.rename(columns={0:"map50",1:"map75",2:"map",3:"precision",4:"recall"})
    models = ["yolo_v3","yolo_v8_n","yolo_v8_s","yolo_v8_m","yolo_v8_l","yolo_v8_x"]
    new_index = {index:f"{models[index%6]}_it{math.floor((index)/6)}" for index in range(0,30)}
    values  = values.rename(index=new_index)
    values["f1"] = 2*values["recall"]*values["precision"]/(values["recall"]*values["precision"])
    values.to_csv("/home/eduardocampos/Soybean/code/Yolo_final_AUG.csv")    

    # values = []
    # for i in range(5,10):
    #     cross_validation_move_data(i-5)
    #     convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/test/test_data.json",
    #                     output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/test")
    #     convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/train/train_data.json",
    #                     output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/train")
    #     convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/valid/valid_data.json",
    #                     output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/valid")
    #     change_dir("Yolo")
    #     for j in range(1,7):
    #         file =  f"/home/eduardocampos/Soybean/models/runs/detect/train{j+6*i}/weights/best.pt" 
    #         print(f"train{j+6*i}")
    #         model = YOLO(file)
    #         results = model.val(data="/home/eduardocampos/Soybean/YOLO_dataset/dataset.yaml",split = "test",iou = 0.5,conf=0.5,project="/home/eduardocampos/Soybean/YOLO_dataset")
    #         values.append([results.box.map50,results.box.map75,results.box.map,results.box.mp,results.box.mr])

    #     # except:

    #     move_imgs_origin("/home/eduardocampos/Soybean/YOLO_dataset/images")

    values = pd.DataFrame(values)
    values = values.rename(columns={0:"map50",1:"map75",2:"map",3:"precision",4:"recall"})
    models = ["yolo_v3","yolo_v8_n","yolo_v8_s","yolo_v8_m","yolo_v8_l","yolo_v8_x"]
    new_index = {index:f"{models[index%6]}_it{math.floor((index)/6)}" for index in range(0,30)}
    values  = values.rename(index=new_index)
    values["f1"] = 2*values["recall"]*values["precision"]/(values["recall"]*values["precision"])
    values.to_csv("/home/eduardocampos/Soybean/code/Yolo_final_AUG.csv")    

def validade_Yolo_across():
    values = []
    
    for i in range(0,5):
        cross_validation_move_data(i-5)
        convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/test/test_data.json",
                        output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/test")
        convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/train/train_data.json",
                        output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/train")
        convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/valid/valid_data.json",
                        output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/valid")
        change_dir("Yolo")
        #Yolo v3
        for j in range(1,2):
            file = f"/home/eduardocampos/Soybean/models/runs/detect/train{j+6*i}/weights/best.pt"
            print(f"train{j+6*i}")
            model = YOLO(file)
            ious = [0.1+ 0.05*u for u in range(0,13)]
            confs = [0.1 + 0.1*v for v in range(0,8)]
            for iou in ious:
                for conf in confs:
                    results = model.val(data="/home/eduardocampos/Soybean/YOLO_dataset/dataset.yaml",split = "test",iou = iou,conf=conf,save=False)
                    values.append([results.box.mp,results.box.mr])
                    
        move_imgs_origin("/home/eduardocampos/Soybean/YOLO_dataset/images")

    values = pd.DataFrame(values)
    # values = values.rename(columns={0:"map50",1:"map75",2:"map",3:"precision",4:"recall"})
    # models = ["yolo_v3","yolo_v8_n","yolo_v8_s","yolo_v8_m","yolo_v8_l","yolo_v8_x"]
    # new_index = {index:f"{models[index%6]}_it{math.floor((index)/6)}" for index in range(0,30)}
    # values  = values.rename(index=new_index)
    # values["f1"] = 2*values["recall"]*values["precision"]/(values["recall"]*values["precision"])
    values.to_csv("/home/eduardocampos/Soybean/code/across.csv")    

def confusion_Matriz():
    for index,nome_modelo in enumerate(["yolo_v3","yolo_v8_n","yolo_v8_s","yolo_v8_m","yolo_v8_l","yolo_v8_x"]):
        
        confs_matrix = []
        for i in range(0,5):
            cross_validation_move_data(i)
            convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/test/test_data.json",
                            output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/test")
            convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/train/train_data.json",
                            output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/train")
            convert_coco_to_yolo(coco_file="/home/eduardocampos/Soybean/WEED6C-coco_formated/valid/valid_data.json",
                            output_dir ="/home/eduardocampos/Soybean/YOLO_dataset/labels/valid")
            change_dir("Yolo")
            for j in range(index+1,index+2):
                print(f"---------{j}------------")
                file =  f"/home/eduardocampos/Soybean/models/runs/detect/train{j+6*i}/weights/best.pt"
                print(f"train{j+6*i}")
                model = YOLO(file)
                results = model.val(data="/home/eduardocampos/Soybean/YOLO_dataset/dataset.yaml",split = "test",iou = 0.5,conf=0.5,project="/home/eduardocampos/Soybean/YOLO_dataset")
                confs_matrix.append(results.confusion_matrix.to_df())
                
            move_imgs_origin("/home/eduardocampos/Soybean/YOLO_dataset/images")

        if len(confs_matrix) < 1:
            print("No confusion matrices collected.")
            return

        # sum available matrices (use all collected; previously code assumed 5)
        final_df = pd.DataFrame(confs_matrix[0]+confs_matrix[1]+confs_matrix[2]+confs_matrix[3]+confs_matrix[4])
        print(final_df)

        # plot confusion matrix and save image
        import matplotlib.pyplot as plt
        import numpy as np
        mat = final_df.iloc[:, 1:].to_numpy()
        print(mat)

        labels = ["Agrião","Capim-amargoso","cocos","Erva-de-santa-maria","soja","capim-Johnson","Chão"]


        fig, ax = plt.subplots(figsize=(max(6, len(labels)), max(5, len(labels))))
        im = ax.imshow(mat.tolist(), cmap="Blues", interpolation="nearest")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", font=dict(size=20))
        ax.set_yticklabels(labels, font=dict(size=20))
        ax.set_title(f"matrix de confusão {nome_modelo}", font=dict(size=20))
        ax.set_xlabel("Predição", font=dict(size=20))
        ax.set_ylabel("Verdadeiro", font=dict(size=20))
        fig.colorbar(im, ax=ax, shrink=0.6)
        # annotate cells
        max_val = mat.max() if mat.size else 1
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                color = "white" if val > max_val/2 else "black"
                ax.text(j, i, f"{int(val)}", ha="center", va="center", color=color, fontsize=9)

        plt.tight_layout()
        out_path = f"/home/eduardocampos/Soybean/code/confusion_matrix_{nome_modelo}.png"
        plt.savefig(out_path, dpi=200)
        plt.close(fig)
        print(f"Saved confusion matrix plot to {out_path}")

            # values.append([results.box.map50,results.box.map75,results.box.map,results.box.mp,results.box.mr])

        # except:

    #     move_imgs_origin("/home/eduardocampos/Soybean/YOLO_dataset/images")

    # values = pd.DataFrame(values)
    # print(values)
    # values = values.rename(columns={0:"map50",1:"map75",2:"map",3:"precision",4:"recall"})
    # models = ["yolo_v3","yolo_v8_n","yolo_v8_s","yolo_v8_m","yolo_v8_l","yolo_v8_x"]
    # new_index = {index:f"{models[index%6]}_it{math.floor((index)/6)}" for index in range(0,30)}
    # values  = values.rename(index=new_index)
    # values["f1"] = 2*values["recall"]*values["precision"]/(values["recall"]*values["precision"])
    # values.to_csv("/home/eduardocampos/Soybean/code/Yolo_final_AUG.csv")    


confusion_Matriz()