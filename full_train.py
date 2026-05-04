from ultralytics import YOLO

def main() -> None:
	# Start from a pretrained YOLOv8 nano checkpoint.
	model = YOLO("yolov8n.pt")

	model.train(
		data="data.yaml",
		epochs=100,
		imgsz=640,
		batch=16,
		workers=8,
		project="runs/detect",
		name="391-project-track-data",
		pretrained=True,
		verbose=True,
	)

if __name__ == "__main__":
	main()
