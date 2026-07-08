import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Must match your training script folders in Fire_Smoke.py
DATA_ROOT = Path("dataset")
TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR   = DATA_ROOT / "val"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

def load_ds(directory: Path, shuffle: bool):
    ds = tf.keras.utils.image_dataset_from_directory(
        directory=str(directory),
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED,
        label_mode="int",
    )
    return ds, ds.class_names

def build_feature_extractor():
    base = MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
        pooling="avg"   # gives a single embedding vector per image
    )
    base.trainable = False
    return base

def dataset_to_features(ds, extractor):
    feats = []
    labels = []
    for x, y in ds:
        x = tf.cast(x, tf.float32)
        x = preprocess_input(x)  # IMPORTANT for MobileNetV2
        f = extractor(x, training=False).numpy()
        feats.append(f)
        labels.append(y.numpy())
    X = np.concatenate(feats, axis=0)
    y = np.concatenate(labels, axis=0)
    return X, y

def evaluate_model(clf, X_train, y_train, X_val, y_val, class_names):
    clf.fit(X_train, y_train)
    pred = clf.predict(X_val)

    acc = accuracy_score(y_val, pred)
    print("\n==============================")
    print(f"Model: {clf.__class__.__name__}")
    print(f"Accuracy: {acc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, pred))
    print("\nClassification Report:")
    print(classification_report(y_val, pred, target_names=class_names))
    return acc

def main():
    if not TRAIN_DIR.exists() or not VAL_DIR.exists():
        raise RuntimeError(
            "dataset/train and dataset/val not found. "
            "Run your dataset preparation/training first."
        )

    train_ds, class_names = load_ds(TRAIN_DIR, shuffle=True)
    val_ds, _ = load_ds(VAL_DIR, shuffle=False)

    extractor = build_feature_extractor()

    print("[INFO] Extracting embeddings for TRAIN...")
    X_train, y_train = dataset_to_features(train_ds, extractor)

    print("[INFO] Extracting embeddings for VAL...")
    X_val, y_val = dataset_to_features(val_ds, extractor)

    # Other algorithms (choose one or compare both)
    lr = LogisticRegression(max_iter=5000, n_jobs=-1)
    svm = LinearSVC()

    acc_lr = evaluate_model(lr, X_train, y_train, X_val, y_val, class_names)
    acc_svm = evaluate_model(svm, X_train, y_train, X_val, y_val, class_names)

    print("\n✅ Summary")
    print(f"LogisticRegression accuracy: {acc_lr:.4f}")
    print(f"LinearSVC accuracy:         {acc_svm:.4f}")

if __name__ == "__main__":
    main()
