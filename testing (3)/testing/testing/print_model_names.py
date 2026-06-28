from ultralytics import YOLO
m = YOLO('hemletYoloV8_100epochs (1).pt')
print('model names:', m.names)
