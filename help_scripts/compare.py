from pathlib import Path
import argparse


def collect_stems(directory: Path, extensions: set[str]) -> set[str]:
	return {
		p.stem
		for p in directory.iterdir()
		if p.is_file() and p.suffix.lower() in extensions
	}


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Check for images without labels and labels without images."
	)
	parser.add_argument("--images", default="images_copy", help="Images directory path.")
	parser.add_argument("--labels", default="labels_copy", help="Labels directory path.")
	args = parser.parse_args()

	images_dir = Path(args.images)
	labels_dir = Path(args.labels)

	if not images_dir.exists() or not images_dir.is_dir():
		print(f"Images directory not found: {images_dir}")
		return
	if not labels_dir.exists() or not labels_dir.is_dir():
		print(f"Labels directory not found: {labels_dir}")
		return

	image_exts = {".jpg"}
	label_exts = {".txt"}

	image_stems = collect_stems(images_dir, image_exts)
	label_stems = collect_stems(labels_dir, label_exts)

	images_without_labels = sorted(image_stems - label_stems)
	labels_without_images = sorted(label_stems - image_stems)

	print(f"Total images: {len(image_stems)}")
	print(f"Total labels: {len(label_stems)}")
	print()

	print(f"Images without labels: {len(images_without_labels)}")
	for stem in images_without_labels:
		print(f"  {stem}")

	deleted_count = 0
	for stem in images_without_labels:
		img_path = images_dir / f"{stem}.jpg"
		if img_path.exists():
			img_path.unlink()
			deleted_count += 1

	print()
	print(f"Deleted images without labels: {deleted_count}")

	print()
	print(f"Labels without images: {len(labels_without_images)}")
	for stem in labels_without_images:
		print(f"  {stem}")


if __name__ == "__main__":
	main()
