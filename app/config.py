import os
import torch

UNSAFE_LABELS = {"Adults", "Gambling", "Political", "Violence"}
SAFE_LABELS = [
    "Cultural", "Entertainment", "Environment",
    "Products", "Social", "Sports", "Technology"
]

YOLO_MODEL_PATH = r"D:\PythonWorks\AllData\AungKhant\VideoImageDetect\multi-media-moderation-api\models\yolodec22.pt"
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMG_SIZE = 640
TEMP_DIR = "temp_media"
os.makedirs(TEMP_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
