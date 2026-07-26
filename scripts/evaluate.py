"""
Stage 3 - Evaluation (mirrors "achieving an AUC increase from <0.5 to 0.74"
from the original project). Loads the trained model, scores the held-out
test split, and writes an AUC report.
"""
import argparse
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score, accuracy_score


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model)
    test = np.load(args.test)
    probs = model.predict(test["X"], verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)

    auc = float(roc_auc_score(test["y"], probs))
    acc = float(accuracy_score(test["y"], preds))

    report = {"auc": auc, "accuracy": acc, "n_test": int(len(test["y"]))}
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
