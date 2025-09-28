from ultralytics import YOLO
from multiprocessing import freeze_support
import yaml
import numpy as np


def main():
    # Load augmentation config
    with open("augmentation_config.yaml", encoding="utf-8") as f:
        aug_config = yaml.safe_load(f)

    # Tính toán tham số augmentation có trọng số
    def get_aug_params():
        # Giá trị mặc định cho tất cả tham số
        defaults = {
            'degrees': 20,
            'mixup': 0.5,
            'hsv_h': 0.03,
            'copy_paste': 0.4,
            'shear': 0.2,
            'flipud': 0.3,
            'scale': 0.75,
            'perspective': 0.001
        }

        # Tính trung bình có trọng số
        params = {}
        for param in defaults.keys():
            total = 0
            weights = 0
            for cls_id, cls_params in aug_config['class_augmentations'].items():
                if param in cls_params:
                    # Trọng số tỉ lệ nghịch với số lượng mẫu (lớp ít mẫu có trọng số cao)
                    weight = 2.5 if int(cls_id) in [2, 9, 14, 16, 20] else 1.0
                    total += cls_params[param] * weight
                    weights += weight

            if weights > 0:
                params[param] = (total + defaults[param] * (21 - len(aug_config['class_augmentations']))) / 21
            else:
                params[param] = defaults[param]

        return params

    # Lấy tham số augmentation
    aug_params = get_aug_params()

    #khởi tạo
    model = YOLO("yolov8n.pt")
    #model = YOLO("runs/train_balanced_v6/weights/last.pt")

    #tham số cho class thiểu số
    results = model.train(

        #resume=True,
        data="config.yaml",
        epochs=3,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        patience=30,
        optimizer="Adam",
        cos_lr=True,
        warmup_epochs=3,
        lr0=0.005,
        lrf=0.01,
        amp=True,
        cls=0.5,  # weight của classification loss

        # Augmentation parameters
        degrees=aug_params['degrees'],
        mixup=aug_params['mixup'],
        hsv_h=aug_params['hsv_h'],
        copy_paste=aug_params['copy_paste'],
        shear=aug_params['shear'],
        flipud=aug_params['flipud'],
        scale=aug_params['scale'],
        perspective=aug_params['perspective'],

        #tham số cố định
        translate=0.2,
        hsv_s=0.8,
        hsv_v=0.5,
        mosaic=1.0,
        dropout=0.3,
        weight_decay=0.001,

         #lưu kết quả
        name="train_sample_v1",
        project="runs",
        save=True,
        exist_ok=True,
        verbose=True
    )

if __name__ == '__main__':
    freeze_support()
    main()
