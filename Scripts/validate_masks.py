from pathlib import Path
import pandas as pd
import numpy as np
import cv2

BASE = Path(__file__).resolve().parent / "Datasets" / "data"

df = pd.read_csv(BASE / "carinthia-s.csv", sep=";")

empty_masks = 0
valid_masks = 0
failed_masks = 0

print("\n===== FULL MASK VALIDATION =====")

for _, row in df.iterrows():

    path = BASE / row["mask_path"]

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        failed_masks += 1
        continue

    if np.count_nonzero(mask) == 0:
        empty_masks += 1
    else:
        valid_masks += 1

print("\nTotal masks:", len(df))
print("Valid masks:", valid_masks)
print("Empty masks:", empty_masks)
print("Unreadable masks:", failed_masks)

print("\n===== MASK VALIDATION COMPLETED =====")