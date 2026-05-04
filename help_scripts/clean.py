import collections
import os
from pathlib import Path
from PIL import Image

WIDTH = 1360
HEIGHT = 800
pics = collections.defaultdict(list)

with open("gt.txt", "r") as f:
    lines = f.readlines()

    for line in lines:

        # split input by ';'
        name, left, top, right, bottom, class_id = line.strip().split(';')

        # check if it is:
        # 13 - yield
        # 14 - stop
        # 17 - no entry
        if class_id in ['13', '14', '17']:
            left = int(left)
            top = int(top)
            right = int(right)
            bottom = int(bottom)
            c_id = class_id

            if class_id == '13':
                c_id = '4'
            elif class_id == '14':
                c_id = '3'
            elif class_id == '17':
                c_id = '0'

            # calculate center, width and height of the bounding box
            x_c = (left + right) / 2.0
            y_c = (top + bottom) / 2.0
            w = right - left
            h = bottom - top

            # scale the values to be between 0 and 1
            x_c /= WIDTH
            y_c /= HEIGHT
            w /= WIDTH
            h /= HEIGHT

            # convert the values to strings
            x_c = str(x_c)
            y_c = str(y_c)
            w = str(w)
            h = str(h)

            pics[name].append((c_id, x_c, y_c, w, h))

# create the YOLO format labels for each image and save them in the german_labels directory
for pic in pics:
    pic_name = pic.split('.')[0]
    pic_name = pic_name + ".txt"
    
    # write the labels to a text file in the german_labels directory
    with open("german_labels/" + pic_name, "w", encoding="utf-8") as f:
        for label in pics[pic]:
            f.write(' '.join(label) + '\n')

# delete all images that are not in the pics dictionary
images_dir = Path("german")
deleted_count = 0

for img_file in images_dir.glob("*.ppm"):
    img_name = img_file.name  # e.g., "00000.ppm"
    if img_name not in pics:
        img_file.unlink()
        print(f"Deleted: {img_name}")
        deleted_count += 1

print(f"\nTotal images deleted: {deleted_count}")
print(f"Total images kept: {len(pics)}")

# convert all .ppm images to .jpg
jpg_dir = Path("german_jpg")
jpg_dir.mkdir(exist_ok=True)

converted_count = 0
for img_file in images_dir.glob("*.ppm"):
    try:
        img = Image.open(img_file)
        jpg_name = img_file.stem + ".jpg"
        jpg_path = jpg_dir / jpg_name
        img.convert("RGB").save(jpg_path, "JPEG", quality=95)
        print(f"Converted: {img_file.name} -> {jpg_name}")
        converted_count += 1
    except Exception as e:
        print(f"Error converting {img_file.name}: {e}")

print(f"\nTotal images converted to JPG: {converted_count}")

