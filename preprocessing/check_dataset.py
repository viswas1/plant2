import os

base_path = "dataset_split/train"

for cls in os.listdir(base_path):

    cls_path = os.path.join(base_path, cls)

    if os.path.isdir(cls_path):

        count = len(os.listdir(cls_path))

        print(f"{cls}: {count}")