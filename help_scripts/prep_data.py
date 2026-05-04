from pathlib import Path
import random
import shutil


def prepare_yolo_split(
	images_dir: str = "images_copy",
	labels_dir: str = "labels_copy",
	out_images_dir: str = "images",
	out_labels_dir: str = "labels",
	train_ratio: float = 0.8,
	seed: int = 42,
) -> None:
	images_path = Path(images_dir)
	labels_path = Path(labels_dir)
	out_images_path = Path(out_images_dir)
	out_labels_path = Path(out_labels_dir)

	if not images_path.exists() or not images_path.is_dir():
		print(f"Missing images directory: {images_path}")
		return

	if not labels_path.exists() or not labels_path.is_dir():
		print(f"Missing labels directory: {labels_path}")
		return

	# YOLO-style split structure.
	for split_name in ("train", "val"):
		(out_images_path / split_name).mkdir(parents=True, exist_ok=True)
		(out_labels_path / split_name).mkdir(parents=True, exist_ok=True)

	image_exts = {".jpg", ".jpeg"}
	image_files = [
		p for p in images_path.iterdir() if p.is_file() and p.suffix.lower() in image_exts
	]

	paired = []
	missing_labels = 0

	for img_file in image_files:
		label_file = labels_path / f"{img_file.stem}.txt"
		if label_file.exists():
			paired.append((img_file, label_file))
		else:
			missing_labels += 1

	if not paired:
		print("No image/label pairs found.")
		return

	random.seed(seed)
	random.shuffle(paired)

	train_count = int(len(paired) * train_ratio)
	train_pairs = paired[:train_count]
	val_pairs = paired[train_count:]

	for img_file, label_file in train_pairs:
		shutil.copy2(img_file, out_images_path / "train" / img_file.name)
		shutil.copy2(label_file, out_labels_path / "train" / label_file.name)

	for img_file, label_file in val_pairs:
		shutil.copy2(img_file, out_images_path / "val" / img_file.name)
		shutil.copy2(label_file, out_labels_path / "val" / label_file.name)

	print(f"Total paired samples: {len(paired)}")
	print(f"Train samples: {len(train_pairs)}")
	print(f"Validation samples: {len(val_pairs)}")
	print(f"Images skipped (missing label): {missing_labels}")
	print(f"Created: {out_images_path / 'train'}")
	print(f"Created: {out_images_path / 'val'}")
	print(f"Created: {out_labels_path / 'train'}")
	print(f"Created: {out_labels_path / 'val'}")


if __name__ == "__main__":
	prepare_yolo_split()
