# Project A4: Traffic Sign Detection (YOLOv8)

This project focuses on traffic sign recognition for our F1TENTH autonomous car.

Our objective is to detect key signs on the track in real time and trigger the appropriate driving behavior for each detected sign.

Our training data combines the German Traffic Sign dataset with images we collected ourselves on the lab track, and we labeled the custom images using Label Studio.

German Traffic Sign dataset link:
<https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html>

## Signs We Train On

- 0: NO_ENTRY
- 1: SLOW
- 2: SPEED_LIMIT
- 3: STOP
- 4: YIELD

The car will execute different driving behaviors in response to these signs when it sees them on the track.

- **NO_ENTRY**: U-turn (disables AEB, does 3-point turn using LiDAR for obstacle detection)
- **SLOW**: Reduces speed to 75% for 6 seconds
- **SPEED_LIMIT**: Caps speed at 1.0 m/s
- **STOP**: Stops for 7 seconds
- **YIELD**: Stops for 3 seconds, then drives slow (0.65 m/s) for 4 seconds


## Data Collection

We began data collection using the **German Traffic Sign Detection Benchmark (GTSDB)** as our initial dataset. This dataset provided a strong starting point because it contains real world traffic sign images and annotations for detection tasks.

The GTSDB archive includes:

- **900 full training images** at **1360 × 800** resolution in **PPM** format
- cropped image sections containing only the traffic signs
- a **CSV file** with ground truth annotations

For historical benchmarking purposes, the archive also provides:

- `FullIJCNN2013.zip`: the full dataset of 900 images
- `TrainIJCNN2013.zip`: 600 training images
- `TestIJCNN2013.zip`: 300 test images without ground truth labels
- `gt.txt`: ground truth annotations for the test set

We initially used this dataset because it is a well known benchmark for traffic sign detection and gave us a solid base for training a YOLOv8 model on common traffic sign classes.

However, after testing the model on our F1TENTH track, we found that the German dataset did not perform well enough for our specific use case. The dataset contains real world road scenes, camera angles, backgrounds, lighting conditions, and sign appearances that differ significantly from those on our lab track. Because of this domain mismatch, the YOLOv8 model did not generalize well to our custom environment.

As a result, we pivoted away from relying on the German dataset and instead focused on collecting and labeling our own track specific images. We captured **627 images** directly from the F1TENTH lab track so that the training data closely matched the actual environment where the car would operate. After seeing that this data was much more representative of our deployment setting, we continued with our own collected track data as the main dataset for training. This helped us include:

- the exact signs used on our track
- realistic camera viewpoints from the car
- lab specific lighting and background conditions
- distances and angles similar to real deployment
- images collected while driving at different speeds, including approximately **1.0** and **0.7**, to capture variation in sign appearance during motion

Collecting data at multiple speeds was especially useful because it introduced more realistic differences in motion blur, viewing angle, and sign visibility. This made the dataset more representative of how the car would actually observe signs during operation rather than only under ideal stationary or slow-moving conditions.

We also intentionally collected both **clear** and **slightly blurry** images. This was done to make the model more robust to motion blur and imperfect camera captures during real time driving, since the car may observe signs while moving quickly or turning.

<p align="center">
  <figure style="display:inline-block; margin: 0 12px; text-align:center;">
    <img src="assets/0.7-rgb_img_00190.jpg" alt="Example clear track image" width="300"/>
    <figcaption><b>Clear Data</b></figcaption>
  </figure>
  <figure style="display:inline-block; margin: 0 12px; text-align:center;">
    <img src="assets/rgb-3_img_00087.jpg" alt="Example blurry track image" width="300"/>
    <figcaption><b>Blurry Data</b></figcaption>
  </figure>
</p>

## Data Labelling

After collecting our custom track images, we used **Label Studio** to annotate them for object detection.

Each of the **627 custom track images** was reviewed and labeled manually with bounding boxes around the relevant traffic signs. We used the same sign classes as the rest of the project:

- `0: NO_ENTRY`
- `1: SLOW`
- `2: SPEED_LIMIT`
- `3: STOP`
- `4: YIELD`

Using Label Studio allowed us to create consistent bounding box annotations in a format that could later be exported and converted for YOLOv8 training. During labeling, we focused on making boxes tightly fit the visible sign region so the detector could learn accurate object locations.

Our labeling workflow was:

1. collect images from the lab track
2. upload the images into Label Studio
3. draw bounding boxes around each visible sign
4. assign the correct class label to each box
5. export the annotations for use in YOLO training

Because our custom data came directly from the lab environment, these annotations were especially useful for teaching the model how signs appear from the F1TENTH vehicle’s perspective rather than from generic road scenes.

We also made sure to include images with slight blur, different distances, and different sign placements so the labels reflected the range of conditions the car may encounter during operation.

This custom labeling process was an important part of improving our detector. While the GTSDB dataset gave us a useful starting point, the manually labeled track dataset made the training data much more representative of the final deployment setting.

## Data Processing and Preparation Pipeline

After labeling our custom track images in Label Studio, we built a preprocessing pipeline to convert the exported annotations into a clean YOLOv8 training dataset. All of the preprocessing scripts are located in the `help_scripts/` directory.

Because Label Studio exports YOLO labels as `.txt` files, an important part of the process was making sure every image had the correct matching label file and that the dataset was organized into the directory structure expected by YOLOv8. We also had to handle filename inconsistencies from export, especially when label filenames included prefixes or hash like identifiers.

### 1. Renaming exported label files

To clean up label filenames from export, we used `split.py`. This script removes the prefix before the first `-` in each filename so that the label filenames better match the corresponding image names.

For example:

```python
new_name = filename.split("-", 1)[1]
```

This would rename a file such as:

- `hash-img_576.txt` → `img_576.txt`

This made it easier to pair each annotation file with the correct image.

### 2. Checking image label consistency

We then used `compare.py` to verify that every image had a matching label file and every label file had a matching image. This script compares filename stems in the image and label folders and reports mismatches.

It also removes image files that do not have corresponding labels:

```python
images_without_labels = sorted(image_stems - label_stems)
labels_without_images = sorted(label_stems - image_stems)
```

This step was important because YOLO training expects clean image label pairs. Missing or mismatched files can reduce training quality or create issues during dataset preparation.

### 3. Creating the YOLO train/validation split

After cleaning the dataset, we used `prep_data.py` to organize the data into YOLO style training folders:

- `images/train`
- `images/val`
- `labels/train`
- `labels/val`

The script pairs images and labels by filename stem, randomly shuffles the dataset, and creates an 80/20 train validation split:

```python
train_ratio: float = 0.8
train_count = int(len(paired) * train_ratio)
```

This gave us a reproducible and structured dataset for training and validation.

### 4. Converting and combining data into YOLO format

We also created `data_format.py` to convert annotation data into YOLO format and combine multiple sources of labeled data into one training ready dataset.

This script:

- reads bounding box annotations
- converts them into YOLO normalized format
- converts source images into a consistent format
- matches external labels with corresponding images
- writes `train.txt` and `val.txt` files for dataset indexing

A key part of YOLO formatting is converting bounding boxes into normalized center/width/height representation:

```python
xc = (x1 + w / 2) / IMAGE_WIDTH
yc = (y1 + h / 2) / IMAGE_HEIGHT
w /= IMAGE_WIDTH
h /= IMAGE_HEIGHT
```

This step ensured that all annotations matched the format expected by YOLOv8.

### 5. Early work with the German dataset

Before fully pivoting to our custom track dataset, we also wrote `clean.py` to process the German Traffic Sign Detection Benchmark into a smaller YOLO style dataset containing only the classes relevant to our project.

This script:

- filtered the original German annotations down to the sign classes we cared about
- remapped those class IDs to our project class IDs
- generated YOLO label files
- deleted unused images
- converted `.ppm` images into `.jpg`

For example, class remapping was handled like this:

```python
if class_id == '13':
    c_id = '4'
elif class_id == '14':
    c_id = '3'
elif class_id == '17':
    c_id = '0'
```

Although we ultimately moved away from the German dataset as our main training source, this script was useful during our early experiments and helped us understand the preprocessing needed for YOLO training.

Together, these preprocessing scripts formed the bridge between raw labeled data and a clean training dataset. This pipeline allowed us to reliably transform collected images and Label Studio annotations into the final structure needed for model training.

## Model Training

Once the dataset had been cleaned, matched, and split into training and validation folders, we trained our object detector using **YOLOv8n** from the Ultralytics library.

We chose **YOLOv8n** because it is lightweight and fast, which makes it a good fit for a real time robotics application like F1TENTH. Since our final goal was deployment in a driving pipeline rather than offline only detection, inference speed was an important design consideration.

The images we used to train can be found [here](https://drive.google.com/drive/folders/1kyhfpdU45xxCSlDYAmEBi24_cl_CmR0Z?usp=drive_link). To train them yourself, download the top level `images` folder and place it in the root directory of this project (with the `train` and `val` folders). 

Our training script is implemented in `full_train.py`:

```python
from ultralytics import YOLO

def main() -> None:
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
```

### Training choices

We made several specific choices in this setup:

- **`yolov8n.pt`**: we started from pretrained YOLOv8 nano weights instead of training from scratch
- **`epochs=100`**: gave the model enough time to learn from the custom track dataset
- **`imgsz=640`**: a standard image size that balances detail and speed
- **`batch=16`**: large enough for efficient training while still fitting within available hardware limits
- **`pretrained=True`**: transfer learning helped the model converge faster and perform better on our smaller custom dataset

Using pretrained weights was especially important because our track dataset, while highly relevant, was still much smaller than large scale object detection datasets. Transfer learning allowed the model to start from useful visual features and then adapt to our specific traffic sign classes.

### Dataset configuration

Training was controlled through a `data.yaml` file, which defined:

- the paths to the training and validation image sets
- the number of classes
- the class names used by the model

This let YOLOv8 correctly map label indices to our five sign classes and use the right dataset splits during training.

### Training output

The training process produced a `best.pt` checkpoint inside the `runs/detect/.../weights/` directory. This file contains the trained model weights that we later used for local testing and on car deployment.

In other words, the pipeline from raw data to trained model was:

1. collect track images
2. label images in Label Studio
3. clean and match image label pairs
4. split data into train/validation sets
5. train YOLOv8n on the processed dataset
6. save the best model weights for testing and deployment

## Local Testing Before Car Deployment


Before moving to full testing on the F1TENTH car, we created a local testing script called `webcam_detect.py` to run real time traffic sign detection using a laptop webcam.

This gave us a fast way to validate the trained model outside the lab without needing the full vehicle setup. It allowed us to quickly check whether the model was detecting signs correctly, whether bounding boxes looked reasonable, and whether real time inference was fast enough to be practical.

The script automatically loads a trained YOLO model and runs live detection frame by frame:

```python
results = model.predict(
    source=frame,
    imgsz=args.imgsz,
    conf=args.conf,
    device=args.device,
    verbose=False,
)
annotated_frame = results[0].plot()
```

It also overlays FPS on the output window so we could monitor runtime performance during testing.

### How to run `webcam_detect.py`

1. Activate your virtual environment from the project root:

```bash
source venv/bin/activate
```

2. Make sure dependencies are installed:

```bash
pip install -r requirements.txt
```

3. Run webcam detection (auto-picks the newest `best.pt` in `runs/detect/**/weights/`):

```bash
python webcam_detect.py
```

4. In the preview window, press `q` to quit.

### Why this was useful

This local webcam pipeline helped us:

- test the model without needing the car
- validate that the trained weights were working correctly
- inspect bounding boxes and predicted labels visually
- adjust confidence thresholds and inference settings
- catch issues early before spending time on full lab deployment

In practice, this made development much faster. Instead of going directly from training to on car testing, we had an intermediate real time validation step that let us debug the detector in a much simpler environment first.

### Sign Detection and Behavior Logic

Our `GapFollowNode` integrates perception and control by combining camera based sign detection with LiDAR based navigation.

The node subscribes to:

- `/camera/color/image_raw` for RGB sign detection
- `/scan` for LiDAR based gap following
- `/odom` for vehicle speed feedback

Inside `gap_follow.py`, the trained YOLO model is loaded and used to detect signs from incoming camera frames:

```python
self.model = YOLO(str(MODEL_PATH))
```

and later:

```python
results = self.model.predict(
    source=img,
    imgsz=(480, 640),
    conf=0.6,
    device='cpu',
    verbose=False,
)
```

The detector selects the most relevant sign candidate using a bounding box area threshold and then updates the internal sign state. That state determines how the driving logic responds.

Depending on the detected sign, the node executes one of several behavior functions:

- `execute_no_entry()` → performs a multi step turnaround behavior
- `execute_stop()` → stops the car for a fixed amount of time
- `execute_slow()` → reduces the vehicle speed temporarily
- `execute_speed_lim()` → applies a speed cap
- `execute_yield()` → performs stop then slow behavior

If no sign specific behavior is active, the car continues using the normal gap following algorithm based on LiDAR.

This design allowed sign detection to directly influence the driving stack rather than existing as a standalone perception output.

### Prediction Refinement for Difficult Cases

In addition to YOLO inference, we added a small post processing step to improve predictions for visually ambiguous signs.

In particular, we used color and shape logic to help identify the `SLOW` sign when YOLO predictions were uncertain. The refinement checks whether a detected crop looks like a yellow diamond by:

- converting the crop to HSV color space
- measuring how much of the region is yellow
- finding the main contour
- checking whether the contour resembles a rotated diamond shape

This is handled in `refine_sign_prediction()` and `is_yellow_diamond()`.

For example, the model only applies this correction in cases where the class is likely to be confused or the confidence is lower:

```python
if cls_id in [self.STOP, self.YIELD, self.SLOW] or conf < 0.75:
    if self.is_yellow_diamond(crop):
        return self.SLOW
```

This extra logic helped us combine learned detection with simple geometric and color based reasoning, which made the pipeline more robust for our custom sign set.


## Testing Strategies

We used a combination of local laptop testing and on track testing to evaluate our traffic sign detection system and improve it iteratively.

### Local laptop testing

Before deploying the model on the F1TENTH car, we tested it locally using `webcam_detect.py`. This allowed us to run real time YOLOv8 inference directly from a laptop webcam without needing the full car setup. Using this script, we could quickly check whether the model was detecting signs correctly, whether bounding boxes looked reasonable, and whether inference speed was fast enough for live use.

The script also displayed the current FPS on the output window, which helped us monitor runtime performance during testing. In addition, our testing utilities in `data.py` allowed us to log predicted class labels, confidence scores, and bounding box sizes. This made it easier to inspect predictions in detail and understand when the model was uncertain or making incorrect classifications.

For example, during prediction we logged model confidence values and visualized the selected bounding box:

```python
print("Predicting with confidence: " + str(conf))
```

and

```python
label = f"{label} ({pred['conf']:.2f}) dim={max(int(w),int(h))}"
```

This local testing stage was useful because it let us debug and validate the model quickly before spending time on full lab deployment.

### On-track testing

After local testing, we evaluated the model on the actual F1TENTH track. During these tests, we observed which signs were detected reliably and which signs were frequently missed or confused. We kept track of which sign classes passed or failed under real driving conditions, including cases where detections were affected by motion blur, viewing angle, lighting, or sign size.

This helped us identify patterns in model failure. For example, some signs were harder to detect consistently because they appeared at more difficult angles or under less favorable lighting conditions. In other cases, the model produced lower confidence detections or confused visually similar signs.

A key part of this process was reviewing the logs from testing. By looking at confidence values, bounding box size, and the predicted class, we could identify which signs were performing more weakly and under what conditions they tended to fail. This gave us a more concrete way to judge performance than simply checking whether a sign was detected or not.

### Iterative improvement

We addressed these failures by improving both the dataset and the detection pipeline.

Our main solution was to collect more examples of the difficult cases. When a sign class performed poorly on track, we gathered additional images of that sign under the same types of conditions where it had failed, then labeled those new images and added them back into the training set. This allowed the model to learn from more realistic examples of the exact situations it struggled with.

We also improved performance through several additional strategies:

- collecting images at different speeds to capture motion blur variation
- collecting both clear and blurry images
- testing different camera viewpoints and sign distances
- using confidence thresholds during inference to reduce weak detections
- adding post processing logic for difficult cases, such as color and shape refinement for the `SLOW` sign

This testing strategy made the project highly iterative. Rather than treating training as a one time process, we repeatedly tested the model, identified weaknesses, collected better data, and retrained. This cycle was one of the main reasons the final detector performed better on our custom track environment.

## Additional Notes on Training and Tuning

In addition to improving the dataset itself, performance was also affected by how we trained and deployed the model. Based on testing, we found that training choices such as the number of epochs, image size, and model size influenced how well the detector performed on our track.

### Camera sampling rate and real time tradeoffs

Another important design choice was deciding how often camera frames should be sent to YOLO for sign detection during driving. In `gap_follow.py`, this was controlled in the RGB callback by only running detection once every fixed number of control ticks:

```python
if self.tick % 20 != 0:
    return

Our final model was trained in `full_train.py` using **YOLOv8n**:

```python
from ultralytics import YOLO

def main() -> None:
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
```

We chose **YOLOv8n** because it is lightweight and better suited for a real-time robotics pipeline. Since the detector had to run as part of the F1TENTH driving stack, runtime speed mattered in addition to raw detection accuracy.

Some important choices in this setup were:

- **`epochs=100`**: gave the model enough time to adapt to our custom dataset
- **`imgsz=640`**: balanced visual detail with runtime efficiency
- **`batch=16`**: supported stable training while fitting available hardware
- **`pretrained=True`**: helped the model converge faster than training from scratch
- **`workers=8`**: improved data loading speed during training

Testing also affected how we set inference parameters. For example, in `webcam_detect.py` the confidence threshold could be adjusted for local experiments:

```python
parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
```

In the on-car `gap_follow.py` pipeline, we used a stricter confidence threshold during sign detection:

```python
results = self.model.predict(
    source=img,
    imgsz=(480, 640),
    conf=0.6,
    device='cpu',
    verbose=False,
)
```

This helped reduce weaker detections that could otherwise trigger incorrect driving behavior. We also used a bounding box area threshold so that the system focused on the most relevant visible sign:

```python
if w*h >= self.sign_params['thres'] and (pred is None or w*h >= pred['w']*pred['h']):
```

Together, these choices show that final performance did not depend only on collecting better data. It also depended on selecting a model that fit our deployment setting, training it with reasonable parameters, and tuning the inference pipeline based on what we observed during testing.

## Training Instructions

1. Go to the Google Drive dataset link and download the `images` folder.
2. Put the downloaded `images` folder in the root directory of this project.

Google Drive dataset link:
<https://drive.google.com/drive/folders/1b8f0zLmR0J93NJtQ-8gzLv0pRf41Rhhv?usp=drive_link>

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

### ultralytics

This package is to support YOLOv8 - the object detection model we chose to use to detect traffic signals.


### torch - torchvision - torchaudio

This package is the machine learning framework to support training, validating and testing the model. 


### opencv-python (cv2)

This package is to support computer vision. 


5. Train the model:

```bash
python full_train.py
```


## Driving Algorithm Pipeline

### Main driving and safety algorithm

- For the main driving algorithm, we reuse the Gap Follow algorithm from milestone 4 and milestone 5. This is done within the `GapFollowNode` node, where the detection and appropriate responses to traffic signs are integrated. This mechanism will be explained further below. 

- On the other hand, we also reuse the safety node algorithm from previous milestones, which implements the Time-To-Collision algorithm with Distance-based AEB fallback. 

### Driving and response pipeline 

![Driving Pipeline](assets/project-drawing-pipeline.png)

- There are 3 nodes being run: `gap_folow_node`, `safety_node` and `drive_control`: 

    - `gap_folow_node`:
        - Input: 
            - RGB image from `/camera/color/image_raw`: the fine-tuned YOLO model will detect any signal and set the state accordingly. 
            - Lidar ranges from `/scan`: depends on the determined state at instance, will execute appropriate responses to the detected signals. 
        
        - Output: 
            - Publish to `/aeb_enabler`: certain reponses requires AEB to be turned off (U-turn). 
            - Publish the velocity and steer angle to `/gap_follow` topic for drive control to receive.

    - `safety_node`: 
        - Input: 
            - Lidar ranges from `/scan` to execute Time-To-Collision and Distance-based AEB. 
        - Output: 
            - Publish to `/safety` node for the `/drive_control` to receive. 

    - `drive_control`: 
        - Input: 
            - Velocity and Steering angle from `/gap_follow` topic. 
            - Boolean from `/safety`.
        - Output: 
            - If it does not receive a True signal from `/safety`, publish velocity and steer angle from `/gap_follow` to `/drive`.


### How to run the ROS2 package 

#### CUDA and CUTIP paths

```bash
export PATH=/usr/local/cuda/bin:$PATH

export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

export LD_LIBRARY_PATH=/usr/local/cuda-11.4/lib64:$LD_LIBRARY_PATH
```

Make sure to use `torch` version `2.2.0` and `torchvision` version `0.17.*`

#### ROS2 `project_a4` package
 
```bash
source /opt/ros/foxy/setup.bash
cd ~/sim_ws
git clone git@github.com:CPEN-391-25W2/Project_A4.git
# assumes f1tenth_gym_ros is at Project_A4/ f1tenth_gym_ros/
colcon build
source install/setup.bash
ros2 launch project_a4 project_a4_py.py
```

**Note:** the model part is hardcoded in the `gap_follow.py` file at 

```
# The absolute path of the model is hardcoded to guarantee functionality on simulation and Jetson car
# self.path = "/home/macos/sim_ws/src/Project_A4/project_a4/project_a4"
self.path = "/home/jetson/f1tenth_ws/src/Project_A4/project_a4/project_a4"

```

Please make sure this is changed to your specific location before launching. If this the case, change the path your specific case, `colcon build` and `source install/setup.bash` again before launching the package. 


To run the camera on the car, use:

```bash
source /opt/ros/foxy/setup.bash
ros2 launch realsense_camera rs_launch.py
```
