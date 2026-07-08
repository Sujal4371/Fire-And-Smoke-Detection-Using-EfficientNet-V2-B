import io
import json
import zipfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import requests
import numpy as np
from PIL import Image

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ------------------ CONFIG ------------------ #
DATA_MODE = "github"  # "github" | "synthetic" | "urls"

DATA_ROOT = Path("dataset")
TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR   = DATA_ROOT / "val"

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
SEED       = 42
INITIAL_EPOCHS  = 8
FINETUNE_EPOCHS = 8

CHECKPOINT_PATH      = "best_fire_smoke_model.keras"
FINAL_MODEL_PATH     = "fire_smoke_detection_model.h5"
CLASS_INDICES_PATH   = "class_indices.json"

# Optional: URLs mode
URLS: Dict[str, List[str]] = {"Fire": [], "Smoke": [], "Normal": []}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------ HELPERS ------------------ #
def clean_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def is_image_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS

def split_counts(n: int, val_ratio: float = 0.25):
    v = max(1, int(round(n * val_ratio)))
    t = max(1, n - v)
    return t, v

def normalize_class_name(name: str) -> Optional[str]:
    n = name.strip().lower()
    if n in {"fire", "fires"}:
        return "Fire"
    if n in {"smoke", "smokes"}:
        return "Smoke"
    if n in {"normal", "neutral", "none", "background"}:
        return "Normal"
    return None


# ------------------ SYNTHETIC MODE ------------------ #
def make_solid_image(color: tuple, size=(224, 224)) -> Image.Image:
    return Image.new("RGB", size, color)

def prepare_synthetic_dataset(n_per_class: int = 24):
    print("[DATA] Preparing synthetic dataset...")
    clean_dir(DATA_ROOT)

    palette = {"Fire": (220, 60, 30), "Smoke": (150, 150, 150), "Normal": (40, 160, 60)}
    for cls in ["Fire", "Smoke", "Normal"]:
        ensure_dir(TRAIN_DIR / cls)
        ensure_dir(VAL_DIR / cls)

    t_count, v_count = split_counts(n_per_class)
    rng = np.random.default_rng(SEED)

    for cls, color in palette.items():
        for i in range(t_count):
            img = make_solid_image(color, IMG_SIZE).copy()
            arr = np.array(img)

            for _ in range(5):
                x1, y1 = rng.integers(0, IMG_SIZE[0] // 2, size=2)
                x2, y2 = x1 + rng.integers(5, 40), y1 + rng.integers(5, 40)
                arr[y1:y2, x1:x2] = np.clip(np.array(color) + rng.integers(-20, 20, size=3), 0, 255)

            Image.fromarray(arr.astype(np.uint8)).save(TRAIN_DIR / cls / f"{cls.lower()}_{i:03d}.jpg")

        for i in range(v_count):
            make_solid_image(color, IMG_SIZE).save(VAL_DIR / cls / f"{cls.lower()}_val_{i:03d}.jpg")

    print("[DATA] Synthetic dataset ready.")


# ------------------ URLS MODE ------------------ #
def download_image(url: str, dest: Path):
    try:
        r = requests.get(url, timeout=25)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB").resize(IMG_SIZE)
        img.save(dest)
        return True
    except Exception as e:
        print(f"[WARN] Failed {url}: {e}")
        return False

def prepare_urls_dataset(url_map: Dict[str, List[str]] = URLS):
    print("[DATA] Preparing dataset from URLs...")
    clean_dir(DATA_ROOT)

    for cls, urls in url_map.items():
        ensure_dir(TRAIN_DIR / cls)
        ensure_dir(VAL_DIR / cls)

        n = len(urls)
        if n == 0:
            print(f"[WARN] No URLs for class '{cls}'.")
            continue

        t_count, v_count = split_counts(n)
        for i, u in enumerate(urls[:t_count]):
            download_image(u, TRAIN_DIR / cls / f"{cls.lower()}_{i:03d}.jpg")
        for i, u in enumerate(urls[t_count:t_count + v_count]):
            download_image(u, VAL_DIR / cls / f"{cls.lower()}_val_{i:03d}.jpg")

    print("[DATA] URLs dataset ready.")


# ------------------ GITHUB MODE (DeepQuestAI) ------------------ #
def prepare_github_deepquestai_dataset():
    """
    Robustly downloads the zip from GitHub release tag v1,
    extracts it, and maps images into:
      dataset/train/{Fire,Smoke,Normal}
      dataset/val/{Fire,Smoke,Normal}
    """
    print("[DATA] Downloading DeepQuestAI Fire-Smoke Dataset (GitHub release tag v1)...")

    api = "https://api.github.com/repos/DeepQuestAI/Fire-Smoke-Dataset/releases/tags/v1"
    resp = requests.get(api, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    assets = data.get("assets", [])
    zip_asset = next((a for a in assets if a.get("name", "").lower().endswith(".zip")), None)
    if not zip_asset:
        raise RuntimeError("No .zip asset found in the DeepQuestAI release (tag v1).")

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

    # Clean dataset dirs
    clean_dir(DATA_ROOT)
    for cls in ["Fire", "Smoke", "Normal"]:
        ensure_dir(TRAIN_DIR / cls)
        ensure_dir(VAL_DIR / cls)

    # 1) Find candidate train/val folders (best match)
    candidates_train = []
    candidates_val = []

    for p in extract_dir.rglob("*"):
        if not p.is_dir():
            continue
        name = p.name.lower()
        if name in {"train", "training"}:
            candidates_train.append(p)
        if name in {"val", "valid", "validation", "test", "testing"}:
            candidates_val.append(p)

    # Helper to score folder by number of images under it
    def score_dir(d: Path) -> int:
        return sum(1 for f in d.rglob("*") if is_image_file(f))

    train_src = max(candidates_train, key=score_dir, default=None)
    val_src = max(candidates_val, key=score_dir, default=None)

    def copy_classwise(from_root: Path, to_root: Path):
        """
        Copies images from a root that contains class folders (maybe nested)
        into to_root/{Fire,Smoke,Normal}.
        """
        # look for class-like dirs anywhere under from_root
        for d in from_root.rglob("*"):
            if not d.is_dir():
                continue
            norm = normalize_class_name(d.name)
            if not norm:
                continue
            for f in d.rglob("*"):
                if is_image_file(f):
                    shutil.copy2(f, to_root / norm / f.name)

    if train_src and val_src and score_dir(train_src) > 0 and score_dir(val_src) > 0:
        print(f"[DATA] Found train folder: {train_src}")
        print(f"[DATA] Found val/test folder: {val_src}")
        copy_classwise(train_src, TRAIN_DIR)
        copy_classwise(val_src, VAL_DIR)
    else:
        # 2) Fallback: find top-level or near-top-level class dirs and do 80/20 split
        print("[DATA] Could not reliably locate train/val dirs. Falling back to 80/20 split from class folders...")
        # Find class folders anywhere
        class_dirs = []
        for d in extract_dir.rglob("*"):
            if d.is_dir() and normalize_class_name(d.name):
                class_dirs.append(d)

        if not class_dirs:
            raise RuntimeError("Could not locate train/val folders or class folders in the extracted zip.")

        rng = np.random.default_rng(SEED)
        for cls_dir in class_dirs:
            cls = normalize_class_name(cls_dir.name)
            files = [f for f in cls_dir.rglob("*") if is_image_file(f)]
            if not files:
                continue
            rng.shuffle(files)
            n = len(files)
            t = max(1, int(0.8 * n))
            for f in files[:t]:
                shutil.copy2(f, TRAIN_DIR / cls / f.name)
            for f in files[t:]:
                shutil.copy2(f, VAL_DIR / cls / f.name)

    # cleanup extracted
    shutil.rmtree(extract_dir, ignore_errors=True)

    # sanity check
    for split_name, split_dir in [("train", TRAIN_DIR), ("val", VAL_DIR)]:
        for cls in ["Fire", "Smoke", "Normal"]:
            cnt = sum(1 for f in (split_dir / cls).rglob("*") if is_image_file(f))
            print(f"[DATA] {split_name}/{cls}: {cnt} images")

    print("[DATA] GitHub dataset ready.")


def prepare_dataset():
    if DATA_MODE == "github":
        prepare_github_deepquestai_dataset()
    elif DATA_MODE == "synthetic":
        prepare_synthetic_dataset()
    elif DATA_MODE == "urls":
        prepare_urls_dataset(URLS)
    else:
        raise ValueError(f"Unknown DATA_MODE: {DATA_MODE}")


# ------------------ TRAINING ------------------ #
def build_generators():
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest"
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_gen = train_datagen.flow_from_directory(
        directory=str(TRAIN_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED
    )
    val_gen = val_datagen.flow_from_directory(
        directory=str(VAL_DIR),
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )
    return train_gen, val_gen


def build_model(num_classes: int):
    backbone = MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False

    x = backbone.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.30)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=backbone.input, outputs=outputs)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, backbone


def common_callbacks():
    return [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        ModelCheckpoint(CHECKPOINT_PATH, monitor="val_loss", save_best_only=True, verbose=1)
    ]


def save_class_indices(generator, path):
    with open(path, "w") as f:
        json.dump(generator.class_indices, f, indent=2)
    print(f"[INFO] Saved class indices to: {path} -> {generator.class_indices}")


def enable_finetune(model: Model, backbone: Model, unfreeze_from: int = -20):
    backbone.trainable = True
    n_layers = len(backbone.layers)
    start = max(0, n_layers + unfreeze_from) if unfreeze_from < 0 else min(unfreeze_from, n_layers)

    for i, layer in enumerate(backbone.layers):
        layer.trainable = (i >= start)

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    print(f"[INFO] Fine-tuning from layer index {start} of {n_layers} in backbone.")
    return model


def main():
    # GPU memory growth (optional)
    gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            print(f"[WARN] Could not set memory growth on {gpu}: {e}")

    # 1) Data
    prepare_dataset()

    # 2) Generators
    train_gen, val_gen = build_generators()
    if train_gen.samples == 0 or val_gen.samples == 0:
        raise RuntimeError("No training/validation samples found. Check dataset mapping.")

    num_classes = train_gen.num_classes
    print(f"[INFO] Detected {num_classes} classes: {train_gen.class_indices}")
    save_class_indices(train_gen, CLASS_INDICES_PATH)

    # 3) Model
    model, backbone = build_model(num_classes)

    # 4) Train (frozen)
    print("[INFO] Starting initial training with frozen backbone...")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=INITIAL_EPOCHS,
        callbacks=common_callbacks(),
        verbose=1
    )

    # 5) Fine-tune
    print("[INFO] Enabling fine-tuning of the last ~20 layers...")
    model = enable_finetune(model, backbone, unfreeze_from=-20)
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=FINETUNE_EPOCHS,
        callbacks=common_callbacks(),
        verbose=1
    )

    # 6) Save final
    model.save(FINAL_MODEL_PATH)
    print(f"[INFO] Saved final model to: {FINAL_MODEL_PATH}")
    print(f"[INFO] Best checkpoint saved to: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
