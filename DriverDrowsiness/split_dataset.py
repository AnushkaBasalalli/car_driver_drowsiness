import os
import random
import shutil

base_dir = "dataset/train"
test_dir = "dataset/test"

classes = ["Open", "Closed"]

for cls in classes:
    src = os.path.join(base_dir, cls)
    dst = os.path.join(test_dir, cls)

    os.makedirs(dst, exist_ok=True)

    images = os.listdir(src)
    random.shuffle(images)

    split_size = int(0.2 * len(images))  # 20% for test

    test_images = images[:split_size]

    for img in test_images:
        shutil.move(os.path.join(src, img), os.path.join(dst, img))

print("Dataset split complete!")