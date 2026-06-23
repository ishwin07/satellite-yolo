from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="dataset/data.yaml",
    epochs=5,
    imgsz=416,
    batch=8,
    project="runs",
    name="xview_satellite"
)