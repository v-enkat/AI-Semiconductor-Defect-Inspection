# AI-Driven Semiconductor Defect Intelligence & Precision Inspection

## Project Overview

AI-Driven Semiconductor Defect Intelligence & Precision Inspection is a deep learning-based project designed to automate semiconductor defect classification and segmentation using Scanning Electron Microscope (SEM) images.

The system uses Convolutional Neural Networks (CNN) for defect classification and U-Net for defect segmentation. Grad-CAM is incorporated to provide visual explanations of CNN predictions.

## Project Objectives

- Automate semiconductor defect classification.
- Identify and segment defect regions in SEM images.
- Evaluate deep learning models using appropriate performance metrics.
- Provide visual explanations through Grad-CAM.
- Develop an interactive inspection application using Streamlit.

## Dataset

**Dataset:** Carinthia-S

- Total Images: 4,591
- Defect Classes: 6
- Image Format: JPG
- Mask Format: PNG
- Image Dimensions: 480 × 480
- Annotation: Expert-validated segmentation masks
- License: CC BY 4.0

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11.9 |
| Image Processing | OpenCV, NumPy |
| Data Analysis | Pandas |
| Visualization | Matplotlib |
| Deep Learning | PyTorch |
| Classification | CNN |
| Segmentation | U-Net |
| Explainable AI | Grad-CAM |
| Application | Streamlit |

## Project Workflow

1. Project Selection
2. Dataset Collection
3. Data Preprocessing
4. Exploratory Data Analysis
5. CNN-Based Defect Classification
6. U-Net-Based Defect Segmentation
7. Model Evaluation
8. Grad-CAM Explainability
9. Streamlit Application Development

## Model Evaluation

### CNN Classification

Latest Sampling-Only CNN evaluation:

- Test Accuracy: 83.77%
- Macro F1-Score: 0.45
- Weighted F1-Score: 0.88

### U-Net Segmentation

- Test Samples: 690
- Overall Dice Score: 0.8423
- Overall IoU: 0.7519
- Non-Empty Dice: 0.8357
- Non-Empty IoU: 0.7406

## Model Checkpoints

The trained model checkpoint files are stored in the `Models` directory.

- `original_cnn_model.pth`
- `sampling_cnn_model.pth`
- `best_unet_model.pth`

These files contain the saved model weights used for application integration.

## Project Structure

```text
AI Semiconductor Defect Inspection/
│
├── Datasets/
│   ├── data/
│   │   ├── images/
│   │   ├── masks/
│   │   └── carinthia-s.csv
│   └── carinthia-s_dataset.html
│
├── Models/
│   ├── original_cnn_model.pth
│   ├── sampling_cnn_model.pth
│   └── best_unet_model.pth
│
├── Notebook/
│   ├── 01_Dataset_Inspection.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_EDA.ipynb
│   └── 04_Deep_Learning.ipynb
│
├── Results/
│   ├── Classification/
│   ├── Segmentation/
│   └── overlay_sample.jpg
│
├── Src/
│   ├── model_loader.py
│   └── preprocessing.py
│
├── Scripts/
│   ├── inspect_dataset.py
│   ├── validate_masks.py
│   └── visualize_overlay.py
│
├── venv/
├── main.py
├── inspection_history.db
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone or Download the Project

Download the project files to your local system.

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## Application

The project is implemented using Streamlit with five main pages:

1. **Home** – Project overview and system introduction.
2. **Inspection** – Upload SEM images and perform defect classification and segmentation.
3. **Inspection History** – View previously performed inspections.
4. **Model Analytics** – View model performance metrics and evaluation results.
5. **About System** – Technical details and project information.

The application integrates CNN-based defect classification, U-Net-based defect segmentation, Grad-CAM visualization, and SQLite-based inspection history.

## Live Deployment

The application is successfully deployed using Streamlit Community Cloud.

**Live Application:**  
https://ai-semiconductor-defect-inspection-mlsewzrsf3yy5obixx5wut.streamlit.app/

## Future Enhancements

- Improve minority-class defect classification.
- Improve Grad-CAM visualization quality.
- Enhance defect segmentation performance.

## License

The Carinthia-S dataset is distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license. Refer to the original dataset source for attribution requirements.

## Author

**Shri Venkat Subramani**

B.E. Computer Science and Engineering
