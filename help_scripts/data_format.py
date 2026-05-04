import os
import cv2
import random
from collections import defaultdict
from pathlib import Path

# Paths
DATA_PATH = "data"
YOLO_PATH = "yolo_data"
EXTRA_LABELS_PATH = "labels"
DRIVE_SIGN_IMAGES_PATH = "drive-download-20260319T191058Z-3-001/sign_images"
IMAGE_WIDTH = 1360
IMAGE_HEIGHT = 800

# Folders
os.makedirs(f"{YOLO_PATH}/images", exist_ok=True)
os.makedirs(f"{YOLO_PATH}/labels", exist_ok=True)

# Parameters
VAL_FRACTION = 0.1  # fraction of images for validation
SUPPORTED_EXTS = (".png", ".jpg", ".jpeg")

# Read annotations and convert images to PNG
annotations = defaultdict(list)
all_images = []

with open(os.path.join(DATA_PATH, "gt.txt")) as f:
    for line in f:
        img, x1, y1, x2, y2, cls = line.strip().split(";")
        x1, y1, x2, y2 = map(float, (x1, y1, x2, y2))
        w = x2 - x1
        h = y2 - y1
        xc = (x1 + w / 2) / IMAGE_WIDTH
        yc = (y1 + h / 2) / IMAGE_HEIGHT
        w /= IMAGE_WIDTH
        h /= IMAGE_HEIGHT

        annotations[img].append(f"{cls} {xc} {yc} {w} {h}")
        all_images.append(img)

# Convert images and save labels in YOLO format
for img in all_images:
    src = os.path.join(DATA_PATH, img)
    image = cv2.imread(src)
    if image is None:
        print(f"Skipping corrupt image: {img}")
        continue

    # Convert to PNG
    new_name = img.replace(".ppm", ".png")
    dst_image = os.path.join(YOLO_PATH, "images", new_name)
    cv2.imwrite(dst_image, image)

    # Write YOLO labels
    label_name = img.replace(".ppm", ".txt")
    dst_label = os.path.join(YOLO_PATH, "labels", label_name)
    with open(dst_label, "w") as f:
        f.write("\n".join(annotations[img]))


def collect_images(root: Path, exts: tuple[str, ...]) -> dict[str, Path]:
    """Collect image files recursively keyed by lowercase filename and stem."""
    index: dict[str, Path] = {}
    if not root.exists():
        return index

    for img_path in root.rglob("*"):
        if not img_path.is_file() or img_path.suffix.lower() not in exts:
            continue
        index.setdefault(img_path.name.lower(), img_path)
        index.setdefault(img_path.stem.lower(), img_path)
    return index


# Include external YOLO labels + images from labels/ and drive-download/sign_images/
external_images = collect_images(Path(DRIVE_SIGN_IMAGES_PATH), SUPPORTED_EXTS)
external_images.update(collect_images(Path(EXTRA_LABELS_PATH), SUPPORTED_EXTS))

for label_path in sorted(Path(EXTRA_LABELS_PATH).glob("*.txt")):
    with open(label_path, "r") as f:
        label_content = f.read().strip()

    if not label_content:
        continue

    # Match by exact stem/name first, then by suffix after first '-' (e.g. hash-img_576 -> img_576)
    stem = label_path.stem.lower()
    suffix_after_dash = stem.split("-", 1)[1] if "-" in stem else stem

    matched_image = (
        external_images.get(stem)
        or external_images.get(suffix_after_dash)
        or external_images.get(f"{stem}.jpg")
        or external_images.get(f"{stem}.png")
        or external_images.get(f"{suffix_after_dash}.jpg")
        or external_images.get(f"{suffix_after_dash}.png")
    )

    if matched_image is None:
        print(f"Skipping unmatched external label: {label_path.name}")
        continue

    image = cv2.imread(str(matched_image))
    if image is None:
        print(f"Skipping corrupt external image: {matched_image}")
        continue

    output_base = label_path.stem
    dst_image = os.path.join(YOLO_PATH, "images", f"{output_base}.png")
    dst_label = os.path.join(YOLO_PATH, "labels", f"{output_base}.txt")

    cv2.imwrite(dst_image, image)
    with open(dst_label, "w") as f:
        f.write(label_content)

# Randomly split images into train/val
png_images = [f for f in os.listdir(os.path.join(YOLO_PATH, "images")) if f.endswith(SUPPORTED_EXTS)]
random.shuffle(png_images)
num_val = int(len(png_images) * VAL_FRACTION)
val_images = png_images[:num_val]
train_images = png_images[num_val:]

# write train.txt and val.txt
with open(os.path.join(YOLO_PATH, "train.txt"), "w") as f:
    for img in train_images:
        f.write(os.path.join(YOLO_PATH, "images", img) + "\n")

with open(os.path.join(YOLO_PATH, "val.txt"), "w") as f:
    for img in val_images:
        f.write(os.path.join(YOLO_PATH, "images", img) + "\n")

print(f"Train: {len(train_images)} images, Val: {len(val_images)} images")