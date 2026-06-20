import os

train_path = "dataset_split/train"

for cls in sorted(os.listdir(train_path)):

    cls_path = os.path.join(train_path, cls)

    if os.path.isdir(cls_path):

        count = len(os.listdir(cls_path))

        print(f"{cls:<35} {count}")