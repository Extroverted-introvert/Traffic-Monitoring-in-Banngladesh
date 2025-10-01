# Real-Time Traffic Object Detection for Urban Analysis

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-blue)](https://github.com/ultralytics/ultralytics)
[![License: CC BY-NC-ND 4.0](https://img.shields.io/badge/License-CC%20BY--NC--ND%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-nd/4.0/)
This project, developed as part of the WorldQuant University AI Lab, focuses on building a real-time object detection system for urban traffic analysis. Using traffic video feeds from Dhaka, Bangladesh, the system is designed to identify and label various vehicles, pedestrians, and other traffic elements.

The core of the project involves exploring, preparing, and annotating data to fine-tune a **YOLOv8 (You Only Look Once)** model. We start with a pre-trained model and extend its capabilities to recognize custom objects specific to the unique and often unstructured traffic conditions found in Dhaka. The final goal is to create a robust solution capable of monitoring traffic flow, detecting different vehicle types, and providing insights into urban congestion patterns.
![alt text](raw_sample.png)![alt text](processed_sample.png)

## Key Features

- **Data Preparation**: Techniques for organizing image datasets, separating annotations from images, and handling various file formats using Python's `pathlib`.
- **Video Processing**: Extraction of individual frames from video files for model training and analysis using OpenCV.
- **Annotation Parsing**: Parsing complex XML annotation files (Pascal VOC format) and converting them to the format required by YOLO.
- **Object Detection with YOLO**: Applying a pre-trained YOLOv8 model for initial object detection and understanding its output.
- **Custom Model Training**: Fine-tuning a YOLOv8 model on the custom Dhaka AI dataset to recognize specific vehicle classes like "auto rickshaw," "minibus," and "rickshaw."
- **Model Evaluation**: Assessing model performance using standard metrics such as Precision-Recall (PR) curves and confusion matrices.
- **Data Augmentation**: Exploring and applying data augmentation techniques with `torchvision` to improve model generalization and robustness.
- **End-to-End Application**: A capstone exercise applying the entire workflow to a new dataset (Istanbul traffic) to solidify the learned concepts.

## Project Structure & Notebooks

This project is organized into a series of Jupyter Notebooks that guide the user through the entire process, from basic file handling to training and evaluating a sophisticated deep learning model.

1.  **`01_introduction_to_pathlib.ipynb`**:
    - Introduces the `pathlib` module for modern, object-oriented file system path manipulation, a crucial skill for organizing large datasets.

2.  **`02_data_exploration_and_preparation.ipynb`**:
    - Explores the Dhaka AI dataset.
    - Separates image files (`.jpg`, `.png`) from annotation files (`.xml`).
    - Parses XML files to extract bounding box coordinates and labels.
    - Extracts still frames from a traffic video (`.mp4`) for further analysis.

3.  **`03_object_detection_with_yolo.ipynb`**:
    - Introduces the `ultralytics` library and the pre-trained YOLOv8 model.
    - Runs inference on single images, multiple images, and video files to detect common objects.
    - Analyzes the structure of the YOLO model's output, including bounding boxes, class predictions, and confidence scores.

4.  **`04_training_a_custom_yolo_model.ipynb`**:
    - Prepares the custom dataset for YOLO training by converting XML annotations into the required `.txt` format.
    - Splits the dataset into training and validation sets.
    - Configures a `data.yaml` file to define the dataset paths and class names.
    - Fine-tunes a `yolov8n` (nano) model on the custom Dhaka AI dataset.
    - Evaluates the trained model's performance using generated plots like PR curves and confusion matrices.

5.  **`05_data_augmentation_techniques.ipynb`**:
    - Investigates the built-in data augmentation features within the YOLO training pipeline.
    - Demonstrates how to manually apply augmentations (e.g., flips, rotations, color jitter) using `torchvision.transforms.v2`.
    - Shows how augmentations must be consistently applied to both images and their corresponding bounding boxes.

6.  **`06_capstone_istanbul_traffic_detection.ipynb`**:
    - A final project that applies all the learned skills to a new dataset of traffic in Istanbul.
    - This serves as a comprehensive test of the entire data preparation, training, and evaluation workflow.

## Workflow Overview

The project follows a standard machine learning workflow for object detection:

1.  **Data Preparation & Exploration**:
    - The project starts by organizing the raw data. Images and XML annotations from the [Dhaka AI dataset](https://www.kaggle.com/datasets/rifat963/dhakaai-dhaka-based-traffic-detection-dataset) are sorted into dedicated `images` and `annotations` folders.
    - Frames are extracted from a sample traffic video using `opencv-python`.

2.  **Annotation Conversion**:
    - The primary challenge is converting the annotation format. The dataset provides annotations in an XML format (similar to Pascal VOC).
    - These are parsed and converted into YOLO's `.txt` format, which requires one line per object with normalized coordinates:
      ```
      <class_index> <x_center> <y_center> <width> <height>
      ```

3.  **Model Training**:
    - The dataset is split into `train` and `val` sets (typically 80/20).
    - A `data.yaml` file is created to point the YOLO model to the dataset locations and define the custom class names.
    - The pre-trained `yolov8n.pt` model is fine-tuned on this custom dataset. The training process saves the best-performing model weights for later use.

4.  **Evaluation & Inference**:
    - The trained model is evaluated using the validation set. Metrics like classification loss, precision, and recall are analyzed.
    - The final model is used to run predictions on test images and videos, drawing bounding boxes around detected objects with high confidence.

## Getting Started

### Prerequisites

Ensure you have Python 3.9 or higher. The main libraries used in this project are:
- `ultralytics`
- `torch` & `torchvision`
- `opencv-python`
- `matplotlib`
- `pandas`
- `pyyaml`
- `torchinfo`

### Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  It is recommended to create a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  Install the required packages:
    ```bash
    pip install ultralytics torch torchvision opencv-python matplotlib pandas pyyaml torchinfo
    ```

### Running the Project

1.  **Place Datasets**: Ensure the data is placed in the correct directory structure as expected by the notebooks:
    - `data_images/train/` for the Dhaka AI image and annotation files.
    - `data_video/` for the Dhaka traffic video.
    - `istanbul_traffic/` for the capstone project dataset.

2.  **Execute Notebooks**: Run the Jupyter Notebooks in sequential order, starting from `01_introduction_to_pathlib.ipynb`. Each notebook builds upon the concepts and code from the previous one.

    > **Note on Training**: The training process in `04_training_a_custom_yolo_model.ipynb` can be time-consuming and requires a GPU. The notebook is configured to load pre-trained weights to allow for completion even on machines without a powerful GPU.

## License

This project is licensed under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License**. See the [LICENSE](https://creativecommons.org/licenses/by-nc-nd/4.0/) file for more details. Any downloading, reproduction, or redistribution of this material for personal or commercial use is strictly prohibited.