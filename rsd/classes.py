"""Class definitions shared by every script.

torchvision detection models reserve label 0 for background, so our
classes are numbered from 1.
"""

CLASSES = ["car", "van", "truck", "pedestrian", "cyclist", "tram"]
NAME_TO_ID = {name: i + 1 for i, name in enumerate(CLASSES)}
ID_TO_NAME = {i: name for name, i in NAME_TO_ID.items()}

# KITTI label -> our class. Anything not listed (Misc, DontCare) is dropped.
KITTI_MAP = {
    "Car": "car",
    "Van": "van",
    "Truck": "truck",
    "Pedestrian": "pedestrian",
    "Person_sitting": "pedestrian",
    "Cyclist": "cyclist",
    "Tram": "tram",
}
