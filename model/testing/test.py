""""
This file compares results.csv with GT-final_test.csv and evaluates model performance.
It checks classification accuracy, IoU, precision, recall, TP/FP/FN, and shows a confusion matrix.
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# IoU calculation for two bounding boxes
def compute_iou(box_pred, box_true):
    xA = max(box_pred[0], box_true[0])
    yA = max(box_pred[1], box_true[1])
    xB = min(box_pred[2], box_true[2])
    yB = min(box_pred[3], box_true[3])

    inter_width = max(0, xB - xA)
    inter_height = max(0, yB - yA)
    inter_area = inter_width * inter_height

    pred_area = (box_pred[2] - box_pred[0]) * (box_pred[3] - box_pred[1])
    true_area = (box_true[2] - box_true[0]) * (box_true[3] - box_true[1])

    union_area = pred_area + true_area - inter_area + 1e-6
    return inter_area / union_area


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO predictions on GTSRB.")
    parser.add_argument(
        "--pred",
        default="model/testing/results.csv",
        help="Path to predictions CSV file."
    )
    parser.add_argument(
        "--gt",
        default="dataset/gtsrb/GT-final_test.csv",
        help="Path to ground-truth CSV file."
    )
    args = parser.parse_args()

    # Load predictions
    predictions = pd.read_csv(args.pred)
    predictions["Filename"] = predictions["Filename"].str.replace(".png", ".ppm")

    # Load ground truth
    ground_truth = pd.read_csv(args.gt, sep=';')

    # Merge both CSVs by filename
    merged_rows = predictions.merge(ground_truth, on="Filename", suffixes=("_pred", "_true"))

    # Evaluate IoU and detection metrics
    ious = []
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    IOU_THRESHOLD = 0.5

    true_classes = []
    pred_classes = []

    for _, row in merged_rows.iterrows():
        pred_box = (row["x1"], row["y1"], row["x2"], row["y2"])
        gt_box = (row["Roi.X1"], row["Roi.Y1"], row["Roi.X2"], row["Roi.Y2"])

        iou = compute_iou(pred_box, gt_box)
        ious.append(iou)

        predicted_class = row["Label"]
        actual_class = row["ClassId"]

        true_classes.append(actual_class)
        pred_classes.append(predicted_class)

        # TP / FP / FN logic
        if iou >= IOU_THRESHOLD:
            if predicted_class == actual_class:
                true_positives += 1
            else:
                false_positives += 1
        else:
            false_negatives += 1

    # Report results
    accuracy = accuracy_score(true_classes, pred_classes)
    mean_iou = np.mean(ious)

    print("\n--- YOLO Evaluation on GTSRB ---")
    print(f"Accuracy (class only): {accuracy * 100:.2f}%")
    print(f"Average IoU: {mean_iou:.3f}")
    print(f"TP: {true_positives}, FP: {false_positives}, FN: {false_negatives}")
    print(f"Detection Precision: {true_positives / (true_positives + false_positives + 1e-6):.3f}")
    print(f"Detection Recall:    {true_positives / (true_positives + false_negatives + 1e-6):.3f}")

    # Confusion matrix
    cm = confusion_matrix(true_classes, pred_classes)
    fig, ax = plt.subplots(figsize=(9, 9))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(
        cmap="viridis",
        xticks_rotation=90,
        values_format='.0f',
        ax=ax
    )

    ax.tick_params(axis='x', labelsize=8)
    ax.tick_params(axis='y', labelsize=8)

    plt.title("YOLO Confusion Matrix (GTSRB)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
