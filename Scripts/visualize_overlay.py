from pathlib import Path
import pandas as pd
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent / "Datasets" / "data"

df = pd.read_csv(BASE / "carinthia-s.csv", sep=";")

for _, row in df.iterrows():

    image = cv2.imread(str(BASE / row["image_path"]))
    mask = cv2.imread(
        str(BASE / row["mask_path"]),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        continue

    if np.count_nonzero(mask) == 0:
        continue

    # Create green mask overlay
    colored_mask = np.zeros_like(image)
    colored_mask[mask > 0] = (0, 255, 0)

    overlay = cv2.addWeighted(
        image, 0.7,
        colored_mask, 0.5,
        0
    )

    output_path = Path(__file__).resolve().parent / "overlay_sample.jpg"

    cv2.imwrite(str(output_path), overlay)

    print("Selected image:", row["filename"])
    print("Mask pixel values:", np.unique(mask))
    print("Overlay saved:", output_path)

    break