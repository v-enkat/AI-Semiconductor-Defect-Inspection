from pathlib import Path
import pandas as pd
import cv2

# Dataset paths
BASE = Path(__file__).resolve().parent / "Datasets" / "data"

IMAGE_DIR = BASE / "images"
MASK_DIR = BASE / "masks"
CSV_FILE = BASE / "carinthia-s.csv"

print("\n===== CARINTHIA-S DATASET INSPECTION =====")

# 1. Count files
images = list(IMAGE_DIR.glob("*.jpg"))
masks = list(MASK_DIR.glob("*.png"))

print("\n1. FILE COUNTS")
print("Images:", len(images))
print("Masks:", len(masks))

# 2. Read CSV
df = pd.read_csv(CSV_FILE, sep=";")

print("\n2. CSV INFORMATION")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nFirst 5 records:")
print(df.head())

# 3. Defect class distribution
print("\n3. CLASS DISTRIBUTION")
print(df["label"].value_counts().sort_index())

# 4. Image-mask matching
missing_images = []
missing_masks = []

for _, row in df.iterrows():
    if not (BASE / row["image_path"]).is_file():
        missing_images.append(row["image_path"])

    if not (BASE / row["mask_path"]).is_file():
        missing_masks.append(row["mask_path"])

print("\n4. FILE MATCHING")
print("Missing images:", len(missing_images))
print("Missing masks:", len(missing_masks))

# 5. Inspect sample image and mask
print("\n5. IMAGE AND MASK QUALITY")

for _, row in df.head(10).iterrows():

    image = cv2.imread(str(BASE / row["image_path"]))
    mask = cv2.imread(
        str(BASE / row["mask_path"]),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None or mask is None:
        print("Unreadable file:", row["filename"])
        continue

    print(
        row["filename"],
        "| Image:", image.shape,
        "| Mask:", mask.shape,
        "| Mask values:", sorted(set(mask.flatten().tolist()))
    )

print("\n===== INSPECTION COMPLETED =====")