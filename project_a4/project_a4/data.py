"""
This module helps: 
    - get data from folders for simulation
    - fast prototyping functions

Please ignore since it does not affect other nodes.     
"""

import numpy as np
import os 
import matplotlib.pyplot as plt
from typing import Literal
import cv2 
from ultralytics import YOLO

# TODO: change this to your track_image folder directory
this_path = "/home/" + "macos"

def latest_experiment() -> int:
    """
    Getting the lastest experiment in the experiment directory.
    
    Returns: 
        int: the number of the new experiment 
    """
    res = 0
    exp_path = os.path.join(this_path, "experiment")
    for e in os.listdir(exp_path):
        if int(e) > res: 
            res = int(e)
    return res + 1

def get_depth_raw(tick: int) -> np.ndarray: 
    """
    Get the raw depth npy file from the track images based on the tick
    
    Args: 
        tick (int): tick number
    
    Returns: 
        np.ndarray: the raw depth data in form on numpy array
    """
    # data = np.load(f'{this_path}/track_images/track_images_2/depth_raw/tick_{tick}.npy')
    path = f'{this_path}/track_images/track_images_2/depth_raw/depth_{tick}.npy'
    if not os.path.exists(path):
        return None

    return np.load(path)


def get_rgb(tick: int) -> np.ndarray: 
    """
    Get the png picture based on the tick from the track images

    Args: 
        tick (int): tick number
    
    Returns: 
        np.ndarray: the RGB data in form on numpy array    
    """
    path = f'{this_path}/track_images/track_images_2/rgb/img_{tick}.jpg'
    if not os.path.exists(path):
        return None
    
    return cv2.imread(path)


def sim_score(img1: np.ndarray, img2: np.array, scale: int = 4, method: Literal['grayscale', 'rgb'] = 'grayscale') -> float: 
    """
    Gets the similarity score between two images

    Args: 
        img1 (np.ndarray): the image in numpy array format
        img2 (np.ndarray): the image in numpy array format
        scale (int): the factor to scale down the image by averaging the values in scale x scale squares. Defaulted to 4.
        method (str): can be either: "grayscale" converts to grayscale before averaging; "rgb" averages by channel 

    Returns: 
        float: similarity score between the img1 and img2, the higher it is the more similar the images are
    """
    if method not in ('grayscale', 'rgb'):
        raise ValueError("method must be 'grayscale' or 'rgb'")
    h, w, c = img1.shape
    x1 = int(w*0.35)
    x2 = int(w*0.65)
    y1 = int(h*0.3)
    y2 = int(h*0.7)

    def to_avg(img: np.ndarray) -> np.ndarray: 
        """
        Converts image to grayscale and average pixel values.

        Args: 
            img (np.ndarray): image to process

        Returns: 
            np.ndarray: the processed image
        """

        if img is None or scale < 0: 
            return None
        
        if method != 'rgb': 
            img_gr = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            y = img_gr.reshape(img_gr.shape[0]//scale, scale, img_gr.shape[1]//scale, scale)
        else: 
            y = img.reshape(img.shape[0]//scale, scale, img.shape[1]//scale, scale, c)

        # Calculate the mean along axes 1 and 3 (the inner 2x2 dimensions)
        # This results in a 2D array of averages
        processed = y.mean(axis=(1, 3))
        return processed

    img1_ = to_avg(img1[y1:y2, x1:x2])
    img2_ = to_avg(img2[y1:y2, x1:x2])

    # Calculate the Euclidean distance
    distance = np.linalg.norm(img1_ - img2_)

    # Calculate the maximum distance
    max_distance = np.linalg.norm(np.full(img1_.shape, 255))

    return 1.0 - (distance / max_distance)


def set_sim_mat_visualize(track_folder: str, experiments: list) -> None: 

    """
    Get all pictures from recorded data folder and builds a similarity matrix and visualize using a heatmap

    Args: 
        track_folder (str): the track image folder to retrieve data from
        experiments (list): the experiments to explore, a list of objects containing key: 'scale' and 'method'. Each object indicates an experiment with such scale and method.
    """

    # Gets the files
    png_files = [file for file in os.listdir(this_path + f"/track_images/{track_folder}/rgb") if file.endswith(".png")]

    # Extract ticks as integers
    ticks = sorted([int(file.split('_')[1].split('.')[0]) for file in png_files])
    n = len(ticks)

    images = [get_rgb(tick) for tick in ticks]
    
    plt.figure(figsize=(12, 6)) 
    plt.title(f"Similarity Plot vs the First Image")
    plt.xlabel("Tick Index")
    plt.ylabel("Similarity Score")
    plt.xticks(ticks=np.arange(n), labels=ticks, rotation=90)

    for exp in experiments: 

        sim_plot = np.full(n, 1.0)  

        for i in range(n):
            sim = sim_score(images[0], images[i], scale=exp["scale"], method=exp["method"])
            sim_plot[i] = sim

        # Visualize
        plt.plot(sim_plot, label=f"scale={exp['scale']}, method={exp['method']}")
        plt.legend()


    plt.savefig(this_path + f"/experiment/sim_plot_comb.png")
    plt.close()





NO_ENTRY = 0
SLOW = 1
SPEED_LIMIT = 2
STOP = 3
YIELD = 4

NAMES = {
    NO_ENTRY: 'NO_ENTRY',
    SLOW: 'SLOW',
    SPEED_LIMIT: 'SPEED_LIMIT',
    STOP: 'STOP',
    YIELD: 'YIELD',
}

def load_model(run:int=2): 

    path = "/home/macos/sim_ws/src/Project_A4/project_a4/project_a4"
    # path = "/home/jetson/f1tenth_ws/src/Project_A4/project_a4/project_a4"

    MODEL_PATH = path + f"/project/models/run_{run}/best.pt"

    return YOLO(str(MODEL_PATH))

def run(start_tick:int=0, run:int=2): 
    max_tick = 4800
    model = load_model(run=run)
    for tick in range(start_tick, max_tick): 
        img = get_rgb(tick)
        if img is not None:
            print("Min/Max pixel values:", img.min(), img.max())

            results = model.predict(
                source=img,
                imgsz=(480, 640),
                conf=0.25, #0.6
                device='cpu',
                verbose=False,
            )

            pred = None
            for box in results[0].boxes:
                x_c, y_c, w, h = box.xywh[0].tolist() if len(box.xywh.shape) > 1 else box.xywh.tolist()
                conf = float(box.conf[0])
                raw_cls = int(box.cls[0])

                x1 = int(max(0, x_c - w / 2))
                y1 = int(max(0, y_c - h / 2))
                x2 = int(min(img.shape[1], x_c + w / 2))
                y2 = int(min(img.shape[0], y_c + h / 2))

                crop = img[y1:y2, x1:x2]
                # bgr_img = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
                refined_cls = refine_sign_prediction(crop, raw_cls, conf)
                
                # area threshold and largest box selection
                if w*h >= 200 and (pred is None or w*h >= pred['w']*pred['h']):
                    pred = {
                        'x_c': x_c,
                        'y_c': y_c,
                        'w': w,
                        'h': h,
                        'conf': conf,
                        'cls': str(refined_cls),
                        'raw_cls': str(raw_cls),
                    }
                    print("Predicting with confidence: " + str(conf))
             
            view_mat(img, pred)

            if pred is not None: 
            
                if pred['cls'] != pred['raw_cls']:
                    print(
                        f"SIGN DETECTED: {pred['cls']} "
                        f"(corrected from {pred['raw_cls']}, conf={pred['conf']:.2f})"
                    )
                else:
                    print(
                        f"SIGN DETECTED: {pred['cls']}"
                    )



def view_mat(
    mat: np.ndarray,
    pred: dict = None
) -> None:
    """
    View depth image and show pixel value when hovering. This is used for debugging. 

    Args:
        mat (np.ndarray): matrix to view
        pred (dict): the prediction from the model which contains information about the bounding box

    """

    window = "Colorized Depth Map"

    img = mat.copy()

    if pred is None:
        return 
    elif len(pred):
        x_c, y_c = pred['x_c'], pred['y_c']
        w, h = pred['w'], pred['h']

        x1 = int(x_c - w / 2)
        y1 = int(y_c - h / 2)
        x2 = int(x_c + w / 2)
        y2 = int(y_c + h / 2)

        # Draw red bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

        # Label text 
        label = pred['cls']
        label = f"{label} ({pred['conf']:.2f}) dim={max(int(w),int(h))}"

        # Put text above box
        cv2.putText(
            img,
            label,
            (x1, max(y1 - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2
        )

    cv2.imshow(window, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    


def is_yellow_diamond(crop: np.ndarray, min_yellow_ratio: float = 0.12) -> bool:
    """
    Return True if the cropped sign image looks like a yellow diamond.

    Args:
        crop: BGR image crop from the original frame
        min_yellow_ratio: minimum fraction of yellow pixels required

    Returns:
        bool
    """
    if crop is None or crop.size == 0:
        return False

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Might need to refine these thresholds based on the training data and lighting conditio
    lower_yellow = np.array([10, 100, 130], dtype=np.uint8)
    upper_yellow = np.array([25, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    yellow_ratio = np.count_nonzero(mask) / mask.size


    mask = mask.astype("uint8") * 255 if mask.dtype != "uint8" else mask

    result = cv2.bitwise_and(crop, crop, mask=mask)

    view_mat(result, {})

    if yellow_ratio < min_yellow_ratio:
        print(f"Not yellow enough")
        return False

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        print(f"No contours found")
        return False

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    if area < 100:
        print(f"Contour area too small: {str(area)}")
        return False

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.04 * peri, True)

    # A diamond should look like a 4-sided polygon
    if len(approx) != 4:
        print(f"Not diamond, approx = {len(approx)}")
        return False

    rect = cv2.minAreaRect(largest)
    (_, _), (w, h), angle = rect

    if w <= 1 or h <= 1:
        print(f"Invalid diamond dimensions: {w} x {h}")
        return False

    # Diamond is roughly a rotated square
    aspect_ratio = min(w, h) / max(w, h)
    if aspect_ratio < 0.7:
        print(f"Aspect ratio too extreme: {aspect_ratio}")
        return False
    
    angle = abs(angle)

    # Rotated enough to not just be an upright rectangle
    res = 15 <= angle <= 75
    if not res:
        print(f"Angle not diamond-like: {angle}")
    return res





def main(args=None) -> None:
    """
    Main function to test and run experiments with the track data.

    Args: 
        args (None): command line arguments, not used and defaulted to None   
    """

    pass
    

if __name__ == "__main__":
    """
    Entry point of this module
    """
    main()