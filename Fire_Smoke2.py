# Fire_Smoke2.py
# EfficientNetV2B0 upgrade for Fire/Smoke/Normal classification
# Fix for: ReduceLROnPlateau + LearningRateSchedule conflict

import json
import zipfile
import shutil
from pathlib import Path
from typing import Optional

import requests
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ------------------ CONFIG ------------------ #
DATA_MODE = "github"

DATA_ROOT = Path("dataset")
TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR = DATA_ROOT / "val"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

INITIAL_EPOCHS = 8
FINETUNE_EPOCHS = 10

# Keep SAME so app_streamlit.py works without changes
FINAL_MODEL_PATH = "fire_smoke_detection_model.h5"
CLASS_INDICES_PATH = "class_indices.json"

CHECKPOINT_PATH = "best_fire_smoke_model.keras"
USE_FOCAL_LOSS = False
FINE_TUNE_UNFREEZE_FROM = -30

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------ (OPTIONAL) FOCAL LOSS ------------------ #
class CategoricalFocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, alpha=0.25, from_logits=False, name="cat_focal_loss"):
        super().__init__(name=name)
        self.gamma = gamma
        self.alpha = alpha
        self.from_logits = from_logits

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        if self.from_logits:
            y_pred = tf.nn.softmax(y_pred)

        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce = -y_true * tf.math.log(y_pred)
        weight = self.alpha * tf.pow(1.0 - y_pred, self.gamma)
        fl = weight * ce
        return tf.reduce_sum(fl, axis=-1)


# ------------------ UTILS ------------------ #
def clean_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def is_image_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS

def normalize_class_name(name: str) -> Optional[str]:
    n = name.strip().lower()
    if n in {"fire", "fires"}:
        return "Fire"
    if n in {"smoke", "smokes"}:
        return "Smoke"
    if n in {"normal", "neutral", "none", "background"}:
        return "Normal"
    return None

def count_images(folder: Path) -> int:
    return sum(1 for f in folder.rglob("*") if is_image_file(f))


# ------------------ DATA PREP (GITHUB RELEASE) ------------------ #
def prepare_github_deepquestai_dataset():
    print("[DATA] Downloading DeepQuestAI Fire-Smoke Dataset (GitHub release tag v1).")

    api = "https://api.github.com/repos/DeepQuestAI/Fire-Smoke-Dataset/releases/tags/v1"
    resp = requests.get(api, timeout=30)
    resp.raise_for_status()
    release_data = resp.json()

    assets = release_data.get("assets", [])
    zip_asset = next((a for a in assets if a.get("name", "").lower().endswith(".zip")), None)
    if not zip_asset:
        raise RuntimeError("No .zip asset found in GitHub release tag v1.")

    dl_url = zip_asset["browser_download_url"]
    print(f"[DATA] Downloading asset: {zip_asset.get('name')}")

    z = requests.get(dl_url, timeout=300)
    z.raise_for_status()

    tmp_zip = Path("deepquestai_fire_smoke.zip")
    tmp_zip.write_bytes(z.content)

    extract_dir = Path("deepquestai_extracted")
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(tmp_zip, "r") as zf:
        zf.extractall(extract_dir)
    tmp_zip.unlink(missing_ok=True)

    clean_dir(DATA_ROOT)
    for cls in ["Fire", "Smoke", "Normal"]:
        ensure_dir(TRAIN_DIR / cls)
        ensure_dir(VAL_DIR / cls)

    candidates_train, candidates_val = [], []
    for p in extract_dir.rglob("*"):
        if not p.is_dir():
            continue
        name = p.name.lower()
        if name in {"train", "training"}:
            candidates_train.append(p)
        if name in {"val", "valid", "validation", "test", "testing"}:
            candidates_val.append(p)

    def score_dir(d: Path) -> int:
        return sum(1 for f in d.rglob("*") if is_image_file(f))

    train_src = max(candidates_train, key=score_dir, default=None)
    val_src = max(candidates_val, key=score_dir, default=None)

    def copy_classwise(from_root: Path, to_root: Path):
        for d in from_root.rglob("*"):
            if not d.is_dir():
                continue
            cls = normalize_class_name(d.name)
            if not cls:
                continue
            for f in d.rglob("*"):
                if is_image_file(f):
                    dst_name = f"{d.parent.name}_{f.name}"
                    shutil.copy2(f, to_root / cls / dst_name)

    if train_src and val_src and score_dir(train_src) > 0 and score_dir(val_src) > 0:
        print(f"[DATA] Found train folder: {train_src}")
        print(f"[DATA] Found val/test folder: {val_src}")
        copy_classwise(train_src, TRAIN_DIR)
        copy_classwise(val_src, VAL_DIR)
    else:
        print("[DATA] Falling back to 80/20 split from class folders...")
        class_dirs = []
        for d in extract_dir.rglob("*"):
            if d.is_dir() and normalize_class_name(d.name):
                class_dirs.append(d)

        if not class_dirs:
            raise RuntimeError("Could not locate train/val folders or class folders in extracted dataset.")

        rng = np.random.default_rng(SEED)
        for cls_dir in class_dirs:
            cls = normalize_class_name(cls_dir.name)
            files = [f for f in cls_dir.rglob("*") if is_image_file(f)]
            if not files:
                continue
            rng.shuffle(files)
            n = len(files)
            split = max(1, int(0.8 * n))
            for f in files[:split]:
                shutil.copy2(f, TRAIN_DIR / cls / f.name)
            for f in files[split:]:
                shutil.copy2(f, VAL_DIR / cls / f.name)

    shutil.rmtree(extract_dir, ignore_errors=True)

    for split_name, split_dir in [("train", TRAIN_DIR), ("val", VAL_DIR)]:
        for cls in ["Fire", "Smoke", "Normal"]:
            cnt = count_images(split_dir / cls)
            print(f"[DATA] {split_name}/{cls}: {cnt} images")


def prepare_dataset():
    if DATA_MODE == "github":
        prepare_github_deepquestai_dataset()
    else:
        raise ValueError("For this version, set DATA_MODE='github'.")


# ------------------ GENERATORS ------------------ #
def build_generators():
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_directory(
        directory=str(TRAIN_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED,
    )
    val_gen = val_datagen.flow_from_directory(
        directory=str(VAL_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )
    return train_gen, val_gen

def save_class_indices(generator):
    with open(CLASS_INDICES_PATH, "w") as f:
        json.dump(generator.class_indices, f, indent=2)
    print(f"[INFO] Saved class indices -> {CLASS_INDICES_PATH}: {generator.class_indices}")


# ------------------ MODEL ------------------ #
def callbacks():
    # IMPORTANT: Remove ReduceLROnPlateau because cosine schedule is not settable
    return [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ModelCheckpoint(CHECKPOINT_PATH, monitor="val_loss", save_best_only=True, verbose=1),
    ]

def compile_with_cosine_adamw(model: tf.keras.Model, steps_per_epoch: int, epochs: int, base_lr: float):
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=base_lr,
        decay_steps=max(1, steps_per_epoch * epochs),
        alpha=1e-2,
    )
    optimizer = tf.keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4)
    loss_fn = CategoricalFocalLoss() if USE_FOCAL_LOSS else "categorical_crossentropy"
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

def build_efficientnetv2_model(num_classes: int):
    backbone = tf.keras.applications.EfficientNetV2B0(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False

    x = backbone.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = Dropout(0.30)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=backbone.input, outputs=outputs)
    return model, backbone

def enable_partial_finetune(backbone: tf.keras.Model, unfreeze_from: int):
    backbone.trainable = True
    n_layers = len(backbone.layers)
    start_idx = max(0, n_layers + unfreeze_from) if unfreeze_from < 0 else min(unfreeze_from, n_layers)

    for i, layer in enumerate(backbone.layers):
        layer.trainable = (i >= start_idx)

    print(f"[INFO] Fine-tune enabled from layer index {start_idx}/{n_layers} in backbone.")


# ------------------ MAIN ------------------ #
def main():
    # Optional: GPU memory growth (safe to keep; no harm on CPU)
    gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            print(f"[WARN] Could not set memory growth: {e}")

    prepare_dataset()
    train_gen, val_gen = build_generators()

    if train_gen.samples == 0 or val_gen.samples == 0:
        raise RuntimeError("No train/val images found. Check dataset structure.")

    save_class_indices(train_gen)

    num_classes = train_gen.num_classes
    steps_per_epoch = max(1, train_gen.samples // BATCH_SIZE)

    model, backbone = build_efficientnetv2_model(num_classes)

    # Phase 1: frozen backbone
    print("[TRAIN] Phase 1: training head with frozen EfficientNetV2B0 backbone.")
    compile_with_cosine_adamw(model, steps_per_epoch, INITIAL_EPOCHS, base_lr=1e-3)
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=INITIAL_EPOCHS,
        callbacks=callbacks(),
        verbose=1,
    )

    # Phase 2: partial fine-tuning
    print("[TRAIN] Phase 2: fine-tuning last layers of EfficientNetV2B0.")
    enable_partial_finetune(backbone, unfreeze_from=FINE_TUNE_UNFREEZE_FROM)
    compile_with_cosine_adamw(model, steps_per_epoch, FINETUNE_EPOCHS, base_lr=1e-4)
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=FINETUNE_EPOCHS,
        callbacks=callbacks(),
        verbose=1,
    )

    model.save(FINAL_MODEL_PATH)
    print(f"[DONE] Saved model -> {FINAL_MODEL_PATH}")
    print(f"[DONE] Saved class mapping -> {CLASS_INDICES_PATH}")
    print(f"[DONE] Best checkpoint -> {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
