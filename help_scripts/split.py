from pathlib import Path


def rename_label_files(labels_dir: str = "labels-new") -> None:
	folder = Path(labels_dir)
	if not folder.exists() or not folder.is_dir():
		print(f"Labels directory not found: {folder}")
		return

	renamed_count = 0
	skipped_count = 0

	for file_path in folder.iterdir():
		if not file_path.is_file():
			continue

		filename = file_path.name
		if "-" not in filename:
			continue

		new_name = filename.split("-", 1)[1]
		target_path = file_path.with_name(new_name)

		if target_path.exists():
			print(f"Skipped (target exists): {filename} -> {new_name}")
			skipped_count += 1
			continue

		file_path.rename(target_path)
		print(f"Renamed: {filename} -> {new_name}")
		renamed_count += 1

	print(f"Done. Renamed: {renamed_count}, Skipped: {skipped_count}")


if __name__ == "__main__":
	rename_label_files("labels-new")
