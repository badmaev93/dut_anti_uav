# Задача 03B. Детекция БПЛА, fine-tuning YOLOv11n

## Датасет

DUT Anti-UAV (detection), 10 000 изображений, 1 класс `UAV`.

- Репозиторий: https://github.com/wangdongdut/DUT-Anti-UAV
- Статья: https://arxiv.org/abs/2205.10851
- Использованные архивы: https://huggingface.co/datasets/aegean-ai/dut-anti-uav (`detection/train.zip`, `val.zip`, `test.zip`)
- Разметка Pascal VOC XML переведена в формат YOLO скриптом `prepare_dataset.py`

| Сплит | Изображений | Боксов |
|---|---:|---:|
| train | 5 200 | 5 243 |
| val | 2 600 | 2 620 |
| test | 2 200 | 2 245 |

Объекты мелкие: медианная площадь бокса около 0.05% кадра.

## Подготовка данных

Архивы положить в `dataset_raw/`, затем:

```bash
pip install -r requirements.txt
python prepare_dataset.py
```

Появятся `dataset_yolo/` и `dut_anti_uav.yaml`.

## Обучение (YOLO CLI)

```bash
yolo detect train cfg=train_cfg.yaml model=yolo11n.pt data=dut_anti_uav.yaml project=runs/detect name=dut_uav_yolo11n
```

Параметры в `train_cfg.yaml`: 3 эпохи, `imgsz=416`, `freeze=10`, AdamW, cosine LR, CPU.

## Использованные возможности CLI

```bash
yolo checks
yolo settings
yolo cfg
yolo copy-cfg
yolo detect val model=weights/best.pt data=dut_anti_uav.yaml split=test imgsz=640
yolo detect predict model=weights/best.pt source=demo_images imgsz=640 save_txt=True save_conf=True save_crop=True
yolo export model=weights/best.pt format=torchscript imgsz=416
```

## Результаты

Тестовая выборка, `yolo detect val split=test`:

| imgsz | Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|---:|
| 416 | 0.842 | 0.626 | 0.684 | 0.343 |
| 640 | 0.878 | 0.711 | 0.798 | 0.429 |

Метрики на val после обучения (imgsz=416): P 0.832, R 0.532, mAP50 0.577, mAP50-95 0.271.

## Использование модели на Python

```bash
python predict_demo.py
```

Скрипт загружает `weights/best.pt`, детектирует дроны на изображениях из `demo_images/` и сохраняет результат в `demo_results/`.

![demo](demo_results/predictions_grid.png)

## Содержимое

- `weights/best.pt`, `weights/best.torchscript` — обученные веса
- `predict_demo.py` — демонстрация на Python
- `prepare_dataset.py` — подготовка датасета
- `train_cfg.yaml`, `dut_anti_uav.yaml` — конфиги
- `runs/detect/` — логи и графики обучения, валидации и предсказаний
- `demo_images/`, `demo_results/` — примеры
