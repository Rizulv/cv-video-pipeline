from ultralytics import YOLO
model = YOLO("lettuce-plant-v1.pt")
print("Number of classes:", model.model.nc)
print("Class names:", model.names)
