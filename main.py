# Import required libraries
import textwrap
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

# Import project modules
from Src.model_loader import load_cnn_model, load_unet_model
from Src.preprocessing import preprocess_image


# Store inspection history in a persistent SQLite database
PROJECT_PATH = Path(__file__).resolve().parent
HISTORY_DB_PATH = PROJECT_PATH / "inspection_history.db"


def initialize_history_database():
    # Create the inspection history table if it does not already exist
    with sqlite3.connect(HISTORY_DB_PATH) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inspection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_time TEXT NOT NULL,
                defect_label INTEGER NOT NULL,
                confidence REAL NOT NULL
            )
            """
        )
        connection.commit()


def save_inspection_history(defect_label, confidence):
    # Save one completed inspection with its date, time, label and confidence
    inspection_time = datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )

    with sqlite3.connect(HISTORY_DB_PATH) as connection:
        connection.execute(
            """
            INSERT INTO inspection_history
            (inspection_time, defect_label, confidence)
            VALUES (?, ?, ?)
            """,
            (inspection_time, int(defect_label), float(confidence))
        )
        connection.commit()


def load_inspection_history():
    # Retrieve the newest inspection records first
    with sqlite3.connect(HISTORY_DB_PATH) as connection:
        return pd.read_sql_query(
            """
            SELECT
                id AS 'Inspection ID',
                inspection_time AS 'Date & Time',
                defect_label AS 'Predicted Defect Label',
                ROUND(confidence, 2) AS 'Confidence (%)'
            FROM inspection_history
            ORDER BY id DESC
            """,
            connection
        )


# Initialize persistent history storage before displaying the app
initialize_history_database()


# Clear the uploaded SEM image and previous inspection results
def clear_uploaded_image():

    # Request the upload widget to reset on the next rerun
    st.session_state["clear_upload_requested"] = True

    # Remove previous inspection results
    st.session_state.pop("inspection_results", None)


# Configure the application page
st.set_page_config(
    page_title="AI Semiconductor Defect Inspection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load and cache the trained CNN model
@st.cache_resource
def get_cnn_model():
    model, model_device = load_cnn_model()
    return model, model_device


# Load and cache the trained U-Net model
@st.cache_resource
def get_unet_model():
    model, model_device = load_unet_model()
    return model, model_device


# Initialize both trained models
cnn_model, device = get_cnn_model()
unet_model, unet_device = get_unet_model()


# Preprocess an SEM image for the trained U-Net
def preprocess_unet_image(image):
    # Convert the image to grayscale and resize it to the training input size
    grayscale_image = image.convert("L").resize(
        (240, 240),
        Image.Resampling.BILINEAR
    )

    # Convert pixel values to float32 and normalize them to the range [0, 1]
    image_array = np.asarray(grayscale_image, dtype=np.float32) / 255.0

    # Add batch and channel dimensions to create [1, 1, 240, 240]
    image_array = np.expand_dims(image_array, axis=0)
    image_array = np.expand_dims(image_array, axis=0)

    # Convert the NumPy array to a PyTorch tensor on the U-Net device
    return torch.from_numpy(image_array).to(unet_device)


# Generate a binary defect mask using the trained U-Net
def predict_unet_mask(image):
    # Prepare the input tensor
    unet_input = preprocess_unet_image(image)

    # Generate segmentation logits without calculating gradients
    with torch.no_grad():
        logits = unet_model(unet_input)

        # Convert logits into probabilities and apply the 0.5 threshold
        probabilities = torch.sigmoid(logits)
        binary_mask = (probabilities >= 0.5).float()

    # Convert the predicted mask to an 8-bit image
    mask_array = (
        binary_mask.squeeze().cpu().numpy().astype(np.uint8) * 255
    )

    # Resize the mask to the original image dimensions using nearest-neighbor
    mask_image = Image.fromarray(mask_array, mode="L")
    mask_image = mask_image.resize(
        image.size,
        Image.Resampling.NEAREST
    )

    return mask_image


# Generate a Grad-CAM heatmap from the CNN's final convolutional layer
def generate_gradcam(image, target_class):
    # Prepare the input tensor and enable gradient calculation
    cnn_array = preprocess_image(image)
    input_tensor = torch.from_numpy(cnn_array).to(device)
    input_tensor.requires_grad_(True)

    # Capture feature maps from the final convolutional layer
    feature_maps = []

    # Retain gradients on the captured convolutional feature maps
    def capture_feature_maps(module, inputs, output):
        output.retain_grad()
        feature_maps.append(output)

    hook = cnn_model.conv3.register_forward_hook(
        capture_feature_maps
    )

    try:
        # Run a gradient-enabled forward pass for the selected class
        cnn_model.zero_grad(set_to_none=True)
        outputs = cnn_model(input_tensor)
        class_score = outputs[:, target_class].sum()

        # Backpropagate to obtain gradients for the captured feature maps
        class_score.backward()
        activations = feature_maps[0]
        gradients = activations.grad

        if gradients is None:
            raise RuntimeError(
                "Grad-CAM could not capture CNN feature gradients."
            )

        # Average gradients spatially to obtain channel importance weights
        channel_weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        # Combine weighted feature maps and keep positive class evidence
        cam = torch.relu(
            (channel_weights * activations).sum(
                dim=1,
                keepdim=True
            )
        )

        cam = torch.nn.functional.interpolate(
            cam,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False
        )

        # Normalize the heatmap to the range [0, 1]
        cam = cam.squeeze().detach().cpu().numpy()
        cam_min = float(cam.min())
        cam_max = float(cam.max())

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        # Convert the heatmap to a color image and blend it with the SEM image
        heatmap_uint8 = np.uint8(
            np.clip(cam * 255, 0, 255)
        )

        heatmap_bgr = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )

        heatmap_rgb = cv2.cvtColor(
            heatmap_bgr,
            cv2.COLOR_BGR2RGB
        )

        original_rgb = np.asarray(
            image.convert("RGB"),
            dtype=np.uint8
        )

        overlay = cv2.addWeighted(
            original_rgb,
            0.55,
            heatmap_rgb,
            0.45,
            0
        )

        return Image.fromarray(heatmap_rgb), Image.fromarray(overlay)

    finally:
        # Remove the hook so repeated inspections do not accumulate hooks
        hook.remove()


# Apply premium Obsidian Black and Champagne Gold visual styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

:root {
    --gold: #D6B477;
    --gold-bright: #F0D7A0;
    --ivory: #F4EBDD;
    --line: rgba(214, 180, 119, 0.25);
}

/* Semiconductor technology background */
.stApp {
    background:
        linear-gradient(
            115deg,
            rgba(7, 8, 11, 0.97),
            rgba(13, 12, 14, 0.91)
        ),
        url("https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&w=2200&q=85")
        center / cover fixed;
    color: var(--ivory);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stMain"] {
    background: transparent;
}

[data-testid="stMainBlockContainer"] {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #171513, #0B0B0D);
    border-right: 1px solid var(--line);
    box-shadow: 8px 0 35px rgba(0, 0, 0, 0.28);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #E9DDC9;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 0.55rem 0.7rem;
    border-radius: 9px;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(214, 180, 119, 0.12);
}

/* Typography */
h1, h2, h3, h4 {
    color: var(--ivory) !important;
    font-family: 'DM Sans', sans-serif;
    letter-spacing: -0.35px;
}

h1 {
    font-size: clamp(2rem, 3vw, 2.8rem) !important;
    font-weight: 700 !important;
}

p, li, label, .stCaption {
    color: #D0C6B7;
}

hr {
    border-color: var(--line) !important;
}

/* Premium cards */
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stMetric"],
div[data-testid="stExpander"] {
    background: linear-gradient(
        145deg,
        rgba(31, 29, 28, 0.91),
        rgba(15, 16, 19, 0.94)
    );
    border: 1px solid var(--line);
    border-radius: 15px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.20);
}

[data-testid="stMetric"] {
    padding: 17px 18px;
}

[data-testid="stMetricLabel"] {
    color: #C9BDAA !important;
}

[data-testid="stMetricValue"] {
    color: var(--gold-bright) !important;
    font-weight: 700;
}

/* Champagne gold buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, #E3C58D, #B58B4D);
    color: #17120B !important;
    border: 1px solid #E4C991 !important;
    border-radius: 10px;
    min-height: 2.7rem;
    font-weight: 700;
    box-shadow: 0 5px 18px rgba(181, 139, 77, 0.16);
    transition: all 0.22s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, #F0D7A0, #D1A966);
    border-color: #F0D7A0 !important;
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(214, 180, 119, 0.25);
}

.stButton > button p,
.stDownloadButton > button p {
    color: #17120B !important;
    font-weight: 700 !important;
}

/* Upload area */
[data-testid="stFileUploader"] section {
    background: rgba(24, 23, 23, 0.78);
    border: 1px dashed rgba(214, 180, 119, 0.65);
    border-radius: 14px;
}

[data-testid="stFileUploader"] button {
    border: 1px solid var(--gold) !important;
    color: var(--gold-bright) !important;
    border-radius: 8px;
}

/* Inputs and controls */
.stTextInput input,
.stNumberInput input,
.stSelectbox [data-baseweb="select"],
.stTextArea textarea {
    background: #171719 !important;
    color: var(--ivory) !important;
    border-color: var(--line) !important;
}

input[type="radio"],
input[type="checkbox"] {
    accent-color: var(--gold) !important;
}

[data-testid="stToggle"] label {
    color: var(--ivory) !important;
}

/* Tables and images */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stImage"] img {
    border: 1px solid rgba(214, 180, 119, 0.30);
    border-radius: 12px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}

/* Alerts */
[data-testid="stAlert"] {
    background: rgba(29, 27, 24, 0.92);
    border: 1px solid var(--line);
    border-radius: 12px;
}

[data-testid="stHeader"] {
    background: rgba(9, 10, 13, 0.25);
}

[data-testid="stVerticalBlock"] {
    gap: 1.15rem;
}

/* Hide heading anchor icons */
[data-testid="stHeaderActionElements"] {
    display: none !important;
}

/* Gold scrollbar */
::-webkit-scrollbar {
    width: 9px;
}

::-webkit-scrollbar-track {
    background: #0B0B0D;
}

::-webkit-scrollbar-thumb {
    background: #80653D;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #D6B477;
}
</style>
""", unsafe_allow_html=True)


# Create the application sidebar
st.sidebar.markdown(
    "<h2 style='text-align:center;'>SEMICONDUCTOR<br>AI INSPECTION</h2>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")


# Define the application pages
pages = [
    "Home",
    "Inspection",
    "Inspection History",
    "Model Analytics",
    "About System"
]


# Create sidebar navigation
selected_page = st.sidebar.radio(
    "NAVIGATION",
    pages,
    index=0
)


# Display the selected page
if selected_page == "Home":

    # Display the Home page hero section
    hero_html = textwrap.dedent("""
        <div style="padding: 35px 10px 25px 10px;">
            <p style="
                color:#D6B477;
                font-size:14px;
                letter-spacing:3px;
                font-weight:600;
            ">
                INTELLIGENT SEMICONDUCTOR INSPECTION
            </p>

            <h1 style="
                font-size:42px;
                line-height:1.3;
                color:#F4EBDD;
            ">
                AI-Driven Semiconductor Defect
                Intelligence & Precision Inspection
            </h1>

            <p style="
                font-size:18px;
                color:#C9BDAA;
                line-height:1.8;
            ">
                Advanced AI-powered inspection for defect
                classification, segmentation and explainability.
            </p>
        </div>
    """)

    # Render the HTML hero section
    st.html(hero_html)

    # Add primary navigation buttons
    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("Start Inspection", use_container_width=True):
            st.info("Select Inspection from the sidebar to begin.")

    with col2:
        if st.button("Explore Model Analytics", use_container_width=True):
            st.info("Select Model Analytics from the sidebar.")

    # Display core application capabilities
    st.markdown("### Core Inspection Capabilities")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### CNN Classification")
        st.write("Identify and classify semiconductor defect types.")

    with col2:
        st.markdown("#### U-Net Segmentation")
        st.write("Identify and visualize defect regions.")

    with col3:
        st.markdown("#### Grad-CAM Explainability")
        st.write("Understand the CNN model's inspection attention.")


elif selected_page == "Inspection":

    # Display the Inspection Workspace
    st.markdown("## 🔶 Inspection Workspace")
    st.write(
        "Upload an SEM image and run AI inspection to classify, "
        "localize, and explain semiconductor defects."
    )

    # Create upload and preview sections
    upload_col, preview_col = st.columns([1, 2])

    with upload_col:
        st.markdown("### Upload SEM Image")

            # Allow JPG and PNG uploads
            # Reset the upload widget before creating it
        if st.session_state.pop("clear_upload_requested", False):
            st.session_state.pop("sem_image_upload", None)

        uploaded_file = st.file_uploader(
            "Choose an SEM image",
            type=["jpg", "jpeg", "png"],
            key="sem_image_upload"
            )

    # Display the uploaded image preview
    with preview_col:
        st.markdown("### Inspection Preview")

        if uploaded_file is not None:
            # Read and display the uploaded SEM image
            uploaded_file.seek(0)
            preview_image = Image.open(uploaded_file).convert("RGB")
            st.image(preview_image, use_container_width=True)

            # Provide an option to remove the uploaded image
            st.button(
                "✖ Remove Image",
                on_click=clear_uploaded_image
            )
        else:
            # Display upload instruction
            st.info("Upload an SEM image to view the preview.")

    # Run CNN classification and U-Net segmentation
    if uploaded_file is not None:

        if st.button("🔍 Run Inspection", use_container_width=True):

            try:
                with st.spinner(
                    "Running CNN classification and U-Net segmentation..."
                ):

                    # Reset the uploaded file pointer and read the SEM image
                    uploaded_file.seek(0)
                    input_image = Image.open(uploaded_file).convert("RGB")

                    # Prepare the CNN input
                    cnn_array = preprocess_image(input_image)
                    cnn_tensor = torch.from_numpy(cnn_array).to(device)

                    # Generate CNN classification
                    with torch.no_grad():
                        cnn_outputs = cnn_model(cnn_tensor)
                        class_probabilities = torch.softmax(
                            cnn_outputs,
                            dim=1
                        )

                        confidence, predicted_class = torch.max(
                            class_probabilities,
                            dim=1
                        )

                    # Convert model index (0-5) to dataset label (1-6)
                    predicted_label = predicted_class.item() + 1
                    confidence_percentage = confidence.item() * 100

                    # Generate U-Net defect segmentation mask
                    segmentation_mask = predict_unet_mask(input_image)

                    # Generate Grad-CAM for the predicted CNN class
                    gradcam_heatmap, gradcam_overlay = generate_gradcam(
                        input_image,
                        predicted_class.item()
                    )

                    # Store results so they remain visible after Streamlit reruns
                    st.session_state["inspection_results"] = {
                        "predicted_label": predicted_label,
                        "confidence_percentage": confidence_percentage,
                        "original_image": input_image.copy(),
                        "segmentation_mask": segmentation_mask,
                        "gradcam_heatmap": gradcam_heatmap,
                        "gradcam_overlay": gradcam_overlay
                    }

                    # Save this completed inspection to persistent history
                    save_inspection_history(
                        predicted_label,
                        confidence_percentage
                    )

            except Exception as error:
                # Display a readable message if inference fails
                st.session_state.pop("inspection_results", None)
                st.error(f"Inspection failed: {error}")

    # Display the latest inspection results
    if st.session_state.get("inspection_results") is not None:

        results = st.session_state["inspection_results"]

        # Display CNN classification results
        st.markdown("### CNN Classification Result")
        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Predicted Defect Class",
                f"Label {results['predicted_label']}"
            )

        with result_col2:
            st.metric(
                "Prediction Confidence",
                f"{results['confidence_percentage']:.2f}%"
            )

        # Display U-Net segmentation result
        st.markdown("### U-Net Defect Segmentation")
        original_col, segmentation_col = st.columns(2)

        with original_col:
            st.markdown("#### Original SEM Image")
            st.image(
                results["original_image"],
                use_container_width=True
            )

        with segmentation_col:
            st.markdown("#### U-Net Segmentation")
            st.image(
                results["segmentation_mask"],
                use_container_width=True
            )

            # Keep the optional overlay control inside the U-Net card
            show_overlay = st.toggle(
                "Show Overlay",
                key="show_segmentation_overlay"
            )

            if show_overlay:
                # Blend the binary mask with the original SEM image
                original_rgb = np.asarray(
                    results["original_image"].convert("RGB"),
                    dtype=np.float32
                )

                mask_array = np.asarray(
                    results["segmentation_mask"],
                    dtype=np.uint8
                ) > 0

                overlay_array = original_rgb.copy()
                gold_overlay = np.zeros_like(overlay_array)

                gold_overlay[:, :, 0] = 255
                gold_overlay[:, :, 1] = 190
                gold_overlay[:, :, 2] = 80

                overlay_array[mask_array] = (
                    0.55 * original_rgb[mask_array]
                    + 0.45 * gold_overlay[mask_array]
                )

                overlay_image = Image.fromarray(
                    np.clip(overlay_array, 0, 255).astype(np.uint8)
                )

                st.image(
                    overlay_image,
                    caption="SEM Image with Predicted Defect Overlay",
                    use_container_width=True
                )

        # Display Grad-CAM explainability results
        st.markdown("### CNN Explainability — Grad-CAM")
        gradcam_col1, gradcam_col2 = st.columns(2)

        with gradcam_col1:
            st.markdown("#### Grad-CAM Heatmap")
            st.image(
                results["gradcam_heatmap"],
                use_container_width=True
            )

        with gradcam_col2:
            st.markdown("#### Grad-CAM Overlay")
            st.image(
                results["gradcam_overlay"],
                use_container_width=True
            )

        st.caption(
            "Grad-CAM highlights image regions that contribute to the CNN's "
            "predicted class. Warmer colors indicate stronger model attention; "
            "this is an explanation map, not a defect segmentation mask."
        )

        st.caption(
            "The segmentation mask is generated by the trained U-Net model. "
            "The optional overlay highlights pixels predicted as defect."
        )


elif selected_page == "Inspection History":

    # Display inspection history stored in the local SQLite database
    st.title("Inspection History")
    st.write(
        "Previously completed semiconductor defect inspections are stored "
        "locally and remain available after restarting the application."
    )

    history_df = load_inspection_history()

    if history_df.empty:
        st.info(
            "No inspection records found. Go to the Inspection page, "
            "upload an SEM image, and click Run Inspection."
        )
    else:
        # Display the total number of saved inspections
        st.metric("Total Inspections", len(history_df))

        # Display the newest records in a readable table
        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # Export the saved inspection history as a CSV file
        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Inspection History (CSV)",
            data=csv_data,
            file_name="semiconductor_inspection_history.csv",
            mime="text/csv"
        )


elif selected_page == "Model Analytics":

    # Display verified evaluation metrics from the completed notebook evaluation
    st.title("Model Analytics")
    st.write(
        "Performance summary of the trained CNN classification model "
        "and U-Net defect segmentation model."
    )

    st.markdown("### CNN Classification Performance")
    cnn_col1, cnn_col2, cnn_col3 = st.columns(3)

    with cnn_col1:
        st.metric("Accuracy", "93.48%")

    with cnn_col2:
        st.metric("Macro F1-score", "0.4241")

    with cnn_col3:
        st.metric("Weighted F1-score", "0.9273")

    st.caption(
        "The difference between macro and weighted F1 indicates uneven "
        "performance across defect classes. Accuracy alone may hide weaker "
        "performance on minority classes."
    )

    st.markdown("---")
    st.markdown("### U-Net Segmentation Performance")
    unet_col1, unet_col2 = st.columns(2)

    with unet_col1:
        st.metric("Dice Coefficient", "0.8246")

    with unet_col2:
        st.metric("Intersection over Union (IoU)", "0.7391")

    st.caption(
        "Non-empty-mask test performance: Dice 0.8307 and IoU 0.7408."
    )

    st.markdown("---")
    st.markdown("### Model Overview")
    overview_col1, overview_col2 = st.columns(2)

    with overview_col1:
        st.markdown("#### CNN")
        st.write("Task: Six-class defect classification")
        st.write("Primary checkpoint: original_cnn_model.pth")
        st.write("Explainability: Grad-CAM using the final convolutional layer")

    with overview_col2:
        st.markdown("#### U-Net")
        st.write("Task: Pixel-level defect segmentation")
        st.write("Primary checkpoint: best_unet_model.pth")
        st.write("Architecture: Lightweight encoder-decoder U-Net")

    st.warning(
        "These are the recorded evaluation results from the completed model "
        "evaluation. They are not recalculated from the image currently uploaded "
        "in the Inspection page."
    )


else:

    # Display the detailed About System page
    st.title("About System")
    st.write(
        "AI-Driven Semiconductor Defect Intelligence & Precision Inspection"
    )

    # Render the project overview as HTML instead of displaying HTML source code
    st.html(textwrap.dedent("""
        <div style="
            padding: 22px 25px;
            border: 1px solid rgba(214,180,119,0.45);
            border-radius: 14px;
            background: linear-gradient(
                135deg,
                rgba(214,180,119,0.12),
                rgba(15,16,19,0.94)
            );
            margin-bottom: 18px;
        ">
            <p style="
                color:#D6B477;
                letter-spacing:2px;
                font-size:12px;
                margin-bottom:8px;
            ">
                PROJECT OVERVIEW
            </p>

            <h2 style="color:#F0D7A0; margin-top:0;">
                Intelligent Semiconductor Defect Inspection
            </h2>

            <p style="
                color:#D2C5AF;
                line-height:1.8;
                margin-bottom:0;
            ">
                This software-based system analyzes Scanning Electron Microscope
                (SEM) images using deep learning. It combines CNN-based defect
                classification, U-Net-based pixel-level segmentation, and
                Grad-CAM explainability to support semiconductor defect inspection.
            </p>
        </div>
    """))

    # Explain the main project objectives
    st.markdown("### Project Objectives")
    objective_col1, objective_col2, objective_col3 = st.columns(3)

    with objective_col1:
        st.markdown("#### Defect Classification")
        st.write(
            "Predict one of the six dataset defect labels using the trained CNN model."
        )

    with objective_col2:
        st.markdown("#### Defect Segmentation")
        st.write(
            "Generate a pixel-level defect mask from an SEM image using the trained U-Net model."
        )

    with objective_col3:
        st.markdown("#### Model Explainability")
        st.write(
            "Use Grad-CAM to visualize image regions that contribute to the CNN prediction."
        )

    st.markdown("---")

    # Present the dataset information used in this project
    st.markdown("### Dataset Information")
    dataset_col1, dataset_col2, dataset_col3 = st.columns(3)

    with dataset_col1:
        st.metric("Dataset", "Carinthia-S")

    with dataset_col2:
        st.metric("SEM Images", "4,591")

    with dataset_col3:
        st.metric("Defect Classes", "6")

    st.write(
        "The project uses the Carinthia-S semiconductor defect dataset. "
        "It contains 4,591 SEM images with corresponding expert-validated "
        "segmentation masks."
    )

    dataset_details_col1, dataset_details_col2 = st.columns(2)

    with dataset_details_col1:
        st.markdown("#### Dataset Specifications")
        st.write("- Image format: JPG")
        st.write("- Mask format: PNG")
        st.write("- Image dimensions: 480 × 480 pixels")
        st.write("- Image-mask pairs: 4,591")
        st.write("- Defect labels: 1–6")

    with dataset_details_col2:
        st.markdown("#### Data Preparation")
        st.write("- Image loading and inspection")
        st.write("- Grayscale conversion for model input")
        st.write("- Resizing to the model's required input dimensions")
        st.write("- Pixel normalization")
        st.write("- Paired image and mask handling")

    st.markdown("---")

    # Describe the technologies used to implement the system
    st.markdown("### Technology Stack")
    tech_col1, tech_col2, tech_col3 = st.columns(3)

    with tech_col1:
        st.markdown("#### Programming")
        st.write("- Python")
        st.write("- NumPy")
        st.write("- Pandas")

    with tech_col2:
        st.markdown("#### Deep Learning & Vision")
        st.write("- PyTorch")
        st.write("- CNN")
        st.write("- U-Net")
        st.write("- OpenCV")

    with tech_col3:
        st.markdown("#### Application & Visualization")
        st.write("- Streamlit")
        st.write("- Matplotlib")
        st.write("- Grad-CAM")
        st.write("- SQLite")

    st.markdown("---")

    # Explain the responsibilities of each trained model
    st.markdown("### Deep Learning Models")
    model_col1, model_col2 = st.columns(2)

    with model_col1:
        st.markdown("#### CNN — Defect Classification")
        st.write(
            "The Convolutional Neural Network analyzes the SEM image and predicts "
            "one of the six defect labels."
        )
        st.caption("Checkpoint: Models/original_cnn_model.pth")

    with model_col2:
        st.markdown("#### U-Net — Defect Segmentation")
        st.write(
            "The lightweight encoder-decoder U-Net predicts a binary segmentation "
            "mask to identify suspected defect regions at pixel level."
        )
        st.caption("Checkpoint: Models/best_unet_model.pth")

    st.markdown("#### Grad-CAM — Explainability")
    st.write(
        "Grad-CAM uses gradients from the CNN's final convolutional layer to create "
        "a heatmap showing image regions that influence the predicted class. "
        "It explains CNN attention and is not a replacement for the U-Net mask."
    )

    st.markdown("---")

    # Summarize the end-to-end inspection workflow
    st.markdown("### System Workflow")
    workflow_steps = [
        ("01", "SEM Image Upload", "User uploads an SEM image in JPG or PNG format."),
        ("02", "Preprocessing", "The image is converted, resized and normalized for model input."),
        ("03", "CNN Classification", "The CNN predicts the defect label and confidence."),
        ("04", "U-Net Segmentation", "The U-Net generates the predicted defect mask."),
        ("05", "Grad-CAM", "A heatmap and overlay visualize CNN prediction attention."),
        ("06", "History Storage", "The completed inspection is saved in the local SQLite database.")
    ]

    for step_number, step_title, step_description in workflow_steps:
        step_col1, step_col2 = st.columns([0.14, 0.86])

        with step_col1:
            st.markdown(
                f"<h3 style='color:#C6A46A; margin:0;'>{step_number}</h3>",
                unsafe_allow_html=True
            )

        with step_col2:
            st.markdown(f"**{step_title}**")
            st.write(step_description)

    st.markdown("---")

    # Display the recorded evaluation metrics
    st.markdown("### Model Performance Summary")
    st.markdown("#### CNN Classification")

    performance_cnn_col1, performance_cnn_col2, performance_cnn_col3 = st.columns(3)

    with performance_cnn_col1:
        st.metric("Accuracy", "93.48%")

    with performance_cnn_col2:
        st.metric("Macro F1-score", "0.4241")

    with performance_cnn_col3:
        st.metric("Weighted F1-score", "0.9273")

    st.markdown("#### U-Net Segmentation")
    performance_unet_col1, performance_unet_col2 = st.columns(2)

    with performance_unet_col1:
        st.metric("Dice Coefficient", "0.8246")

    with performance_unet_col2:
        st.metric("Intersection over Union (IoU)", "0.7391")

    st.caption(
        "These values are the recorded test-set evaluation results from the "
        "completed model evaluation. They are not recalculated for each uploaded image."
    )

    st.markdown("---")

    # Describe local inspection-history and export functionality
    st.markdown("### Inspection History & Data Storage")
    st.write(
        "Completed inspections are stored locally in an SQLite database. "
        "The Inspection History page displays saved records, including inspection "
        "ID, date and time, predicted defect label, and confidence. Records can "
        "also be exported as a CSV file."
    )

    st.markdown("---")

    # State the intended scope of the application
    st.markdown("### System Scope")
    scope_col1, scope_col2 = st.columns(2)

    with scope_col1:
        st.markdown("#### Included")
        st.write("- Software-based SEM image inspection")
        st.write("- Six-label CNN classification")
        st.write("- U-Net defect segmentation")
        st.write("- Grad-CAM visualization")
        st.write("- Persistent local inspection history")

    with scope_col2:
        st.markdown("#### Important Notes")
        st.write("- Predictions depend on the trained models and input image quality.")
        st.write("- Grad-CAM is an explanatory visualization, not a segmentation mask.")
        st.write("- Displayed metrics are recorded evaluation results.")
        st.write("- This application is a research and demonstration system.")