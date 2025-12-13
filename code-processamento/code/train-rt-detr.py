import torch
import requests

import numpy as np
import supervision as sv
import albumentations as A
from pathlib import Path 
import pandas as pd
from dataclasses import dataclass, replace
import torchvision

from PIL import Image
from pprint import pprint
from roboflow import Roboflow
from torch.utils.data import Dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    TrainingArguments,
    Trainer
)
from torchmetrics.detection.mean_ap import MeanAveragePrecision
import supervision as sv

from fixImageFormat import cross_validation_move_data
from fixImageFormat import move_imgs_origin


    


class PyTorchDetectionDataset(Dataset):
    def __init__(self, dataset: sv.DetectionDataset, processor, transform: A.Compose = None):
        self.dataset = dataset
        self.processor = processor
        self.transform = transform

    @staticmethod
    def annotations_as_coco(image_id, categories, boxes):
        annotations = []
        for category, bbox in zip(categories, boxes):
            x1, y1, x2, y2 = bbox
            formatted_annotation = {
                "image_id": image_id,
                "category_id": category,
                "bbox": [x1, y1, x2-x1, y2-y1],
                "iscrowd": 0,
                "area": (x2-x1)* (y2-y1),
            }
            annotations.append(formatted_annotation)

        return {
            "image_id": image_id,
            "annotations": annotations,
        }

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        if item is None:
            raise ValueError(f"Dataset returned None at index {idx}")
        _, image, annotations = item

        # Convert image to RGB numpy array
        image = image[:, :, ::-1]
        boxes = annotations.xyxy
        categories = annotations.class_id

        if self.transform:
            transformed = self.transform(
                image=image,
                bboxes=boxes,
                category=categories
            )
            image = transformed["image"]
            boxes = transformed["bboxes"]
            categories = transformed["category"]


        formatted_annotations = self.annotations_as_coco(
            image_id=idx, categories=categories, boxes=boxes)
        result = self.processor(
            images=image, annotations=formatted_annotations, return_tensors="pt")

        # Image processor expands batch dimension, lets squeeze it
        result = {k: v[0] for k, v in result.items()}

        return result   

def collate_fn(batch):
    data = {}
    data["pixel_values"] = torch.stack([x["pixel_values"] for x in batch])
    data["labels"] = [x["labels"] for x in batch]
    return data




@dataclass
class ModelOutput:
    logits: torch.Tensor
    pred_boxes: torch.Tensor


class MAPEvaluator:

    def __init__(self, image_processor, threshold=0.01, id2label=None):
        self.image_processor = image_processor
        self.threshold = threshold
        self.id2label = id2label

    def collect_image_sizes(self, targets):
        """Collect image sizes across the dataset as list of tensors with shape [batch_size, 2]."""
        image_sizes = []
        for batch in targets:
            batch_image_sizes = torch.tensor(np.array([x["size"] for x in batch]))
            image_sizes.append(batch_image_sizes)
        return image_sizes

    def collect_targets(self, targets, image_sizes):
        post_processed_targets = []
        for target_batch, image_size_batch in zip(targets, image_sizes):
            for target, (height, width) in zip(target_batch, image_size_batch):
                boxes = target["boxes"]
                boxes = sv.xcycwh_to_xyxy(boxes)
                boxes = boxes * np.array([width, height, width, height])
                boxes = torch.tensor(boxes)
                labels = torch.tensor(target["class_labels"])
                post_processed_targets.append({"boxes": boxes, "labels": labels})
        return post_processed_targets

    def collect_predictions(self, predictions, image_sizes):
        post_processed_predictions = []
        for batch, target_sizes in zip(predictions, image_sizes):
            batch_logits, batch_boxes = batch[1], batch[2]
            output = ModelOutput(logits=torch.tensor(batch_logits), pred_boxes=torch.tensor(batch_boxes))
            post_processed_output = self.image_processor.post_process_object_detection(
                output, threshold=self.threshold, target_sizes=target_sizes
            )
            post_processed_predictions.extend(post_processed_output)
        return post_processed_predictions

    @torch.no_grad()
    def __call__(self, evaluation_results):

        predictions, targets = evaluation_results.predictions, evaluation_results.label_ids

        image_sizes = self.collect_image_sizes(targets)
        post_processed_targets = self.collect_targets(targets, image_sizes)
        post_processed_predictions = self.collect_predictions(predictions, image_sizes)

        evaluator = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
        evaluator.warn_on_many_detections = False
        evaluator.update(post_processed_predictions, post_processed_targets)

        metrics = evaluator.compute()

        # Replace list of per class metrics with separate metric for each class
        classes = metrics.pop("classes")
        map_per_class = metrics.pop("map_per_class")
        mar_100_per_class = metrics.pop("mar_100_per_class")
        for class_id, class_map, class_mar in zip(classes, map_per_class, mar_100_per_class):
            class_name = id2label[class_id.item()] if id2label is not None else class_id.item()
            metrics[f"map_{class_name}"] = class_map
            metrics[f"mar_100_{class_name}"] = class_mar

        metrics = {k: round(v.item(), 4) for k, v in metrics.items()}

        return metrics
    


models = ["PekingU/rtdetr_v2_r18vd",
          "PekingU/rtdetr_v2_r34vd",
          "PekingU/rtdetr_v2_r50vd",
          "PekingU/rtdetr_v2_r101vd"]

for i in range(0,6):
    cross_validation_move_data(i)
    for single_model in models: 
        dataset_location = "/home/eduardocampos/Soybean/WEED6C-coco_formated"

        ds_train = sv.DetectionDataset.from_coco(
            images_directory_path=f"{dataset_location }/train",
            annotations_path=f"{dataset_location }/train/train_data.json",
        )
        ds_valid = sv.DetectionDataset.from_coco(
            images_directory_path=f"{dataset_location }/valid",
            annotations_path=f"{dataset_location }/valid/valid_data.json",
        )
        ds_test = sv.DetectionDataset.from_coco(
            images_directory_path=f"{dataset_location }/test",
            annotations_path=f"{dataset_location }/test/test_data.json",
        )

        print(f"Number of training images: {len(ds_train)}")
        print(f"Number of validation images: {len(ds_valid)}")
        print(f"Number of test images: {len(ds_test)}")


        valid_transform = A.Compose(
            [A.NoOp()],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["category"],
                clip=True,
                min_area=1
            ),
        )




        CHECKPOINT = single_model
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = AutoModelForObjectDetection.from_pretrained(CHECKPOINT).to(DEVICE)
        processor = AutoImageProcessor.from_pretrained(CHECKPOINT)


        IMAGE_SIZE = 640

        processor = AutoImageProcessor.from_pretrained(
            CHECKPOINT,
            IMAGE_SIZE = IMAGE_SIZE
        )

        train_augmentation_and_transform = A.Compose(
            [
                A.Perspective(p=0.1),
                A.HorizontalFlip(p=0.2),

                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.2
                ),

                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=20,
                    val_shift_limit=20,
                    p=0.1
                ),

                A.GaussianBlur(
                    blur_limit=(3, 7),
                    p=0.1
                ),

                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.1,
                    rotate_limit=10,
                    value=0,
                    p=0.2
                ),

                A.CoarseDropout(
                    num_holes=1,
                    max_h_size=32,
                    max_w_size=32,
                    fill_value=0,
                    p=0.1
                )
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["category"],
                clip=True,
                min_area=25
            ),
        )
        valid_transform = A.Compose(
            [A.NoOp()],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["category"],
                clip=True,
                min_area=1
            )
        )

        pytorch_dataset_train = PyTorchDetectionDataset(
            ds_train, processor, transform=train_augmentation_and_transform)
        pytorch_dataset_valid = PyTorchDetectionDataset(
            ds_valid, processor, transform=valid_transform)
        pytorch_dataset_test = PyTorchDetectionDataset(
            ds_test, processor, transform=valid_transform)


        id2label = {id: label for id, label in enumerate(ds_train.classes)}
        label2id = {label: id for id, label in enumerate(ds_train.classes)}
        eval_compute_metrics_fn = MAPEvaluator(image_processor=processor, threshold=0.01, id2label=id2label)


        training_args = TrainingArguments(
            logging_dir="./logs",
            logging_strategy="steps",
            logging_steps=5,  
            report_to="none", 
            output_dir=f"/home/eduardocampos/Soybean",
            num_train_epochs=30,
            max_grad_norm=0.1,
            learning_rate=5e-5,
            warmup_steps=0,
            per_device_train_batch_size=16,
            dataloader_num_workers=2,
            metric_for_best_model="eval_map",
            greater_is_better=True,
            load_best_model_at_end=True,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            remove_unused_columns=False,
            eval_do_concat_batches=False,
        )
        model = AutoModelForObjectDetection.from_pretrained(
            CHECKPOINT,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )


        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=pytorch_dataset_train,
            eval_dataset=pytorch_dataset_valid,
            data_collator=collate_fn,
            compute_metrics=eval_compute_metrics_fn,
        )

        torch.cuda.empty_cache()
        trainer.train()

        model.save_pretrained(f"/home/eduardocampos/Soybean/models/{single_model}_AUG/it{i}")
        processor.save_pretrained(f"/home/eduardocampos/Soybean/models/{single_model}_AUG/it{i}")
    move_imgs_origin("/home/eduardocampos/Soybean/WEED6C-coco_formated")



