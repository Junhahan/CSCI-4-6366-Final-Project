import argparse
import os
import time
import matplotlib

matplotlib.use("Agg") # save figures to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from tensorflow import keras
from tensorflow.keras import layers
from audio_classification import CLASSES, OUT_DIR, load_features, make_datasets, speaker_split, standardize

MODEL_NAMES = ["baseline", "baseline_aug", "deep_cnn", "cnn_1d", "mobilenet"]

# Set random seed for reproducibility
def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    keras.utils.set_random_seed(seed) # seeds Python, NumPy and TensorFlow

BN_MOMENTUM = 0.9

def conv_bn_relu(x, filters, kernel=3):
    x = layers.Conv2D(filters, kernel, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum = BN_MOMENTUM)(x)
    return layers.ReLU()(x)

def classifier_head(x, units=64, dropout=0.3):
    x = layers.Dense(units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    return layers.Dense(len(CLASSES), activation="softmax")(x)

def build_baseline(input_shape, name="baseline") -> keras.Model:
    inputs = keras.Input(shape = input_shape)
    x = inputs
    for filters in (16, 32, 64):
        x = conv_bn_relu(x, filters)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    return keras.Model(inputs, classifier_head(x), name=name)

# Deep CNN: 4 blocks of Conv-BN-ReLU-Conv-BN-ReLU-MaxPool, global average pooling, larger dense head (~481k params)
def build_deep_cnn(input_shape) -> keras.Model:
    inputs = keras.Input(shape = input_shape)
    x = inputs
    for filters in (32, 64, 96, 128):
        x = conv_bn_relu(x, filters)
        x = conv_bn_relu(x, filters)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    return keras.Model(inputs, classifier_head(x, units=128,dropout=0.4), name="deep_cnn")

# 1D CNN: treat spectrogram as sequence of frames(time steps) with one feature per mel band
def build_cnn_1d(input_shape) -> keras.Model:
    inputs = keras.Input(shape = input_shape)
    x = layers.Reshape(input_shape[:2])(inputs)
    x = layers.Permute((2, 1))(x)
    for filters in (64, 96, 128):
        x = layers.Conv1D(filters, 5, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    return keras.Model(inputs, classifier_head(x), name="cnn_1d")

MOBILENET_SIZE = 128

# MobileNetV2: 1-channel input is resized to 128x128 and copied to 3 channels.
def build_mobilenet(input_shape) -> tuple[keras.Model, keras.Model]:
    inputs = keras.Input(shape=input_shape)
    x = layers.Resizing(MOBILENET_SIZE, MOBILENET_SIZE)(inputs)
    x = layers.Concatenate()([x, x, x])

    # Standardized values are roughly in [-3, 3]; MobileNetV2 expects inputs in [-1, 1]
    x = layers.Rescaling(1/3)(x)
    base = keras.applications.MobileNetV2( input_shape=(MOBILENET_SIZE, MOBILENET_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False 
    x = base(x, training=False) # keep pretrained BatchNorm statistics fixed, also when fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inputs, classifier_head(x, units=128, dropout=0.4), name="mobilenet"), base

# Training
def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

# Callbacks for early stopping and learning rate reduction
def callbacks(patience=15):
    return[
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(3, int(patience // 2.5))),
    ]

# Merge training histories from different seeds
def merge_histories(*histories):
    merged = {}
    for h in histories:
        for k, v in h.history.items():
            if k != "learning_rate":
                merged.setdefault(k, []).extend(v)
    return merged

# Train a single model 
def train_model(name, data, epochs, batch_size, seed):
    """Build and train one model. Returns (model, history dict)."""
    X_train, y_train, X_val, y_val = data
    input_shape = X_train.shape[1:]
    use_aug = name != "baseline"
    train_ds, val_ds = make_datasets(X_train, y_train, X_val, y_val, batch_size, use_aug, seed)

    if name == "mobilenet":
        model, base = build_mobilenet(input_shape)

        #train only new classifier head on top of frozen ImageNet features
        compile_model(model, 1e-3)
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=max(1, epochs // 3), callbacks=callbacks(patience=8), shuffle=False, verbose=0)
        
        # unfreeze the top of the network and fine-tune with a small learning rate
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        compile_model(model, 1e-4)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks(patience=10), shuffle=False, verbose=0)
        return model, merge_histories(h1, h2)

    builders = {
        "baseline": lambda s: build_baseline(s, "baseline"),
        "baseline_aug": lambda s: build_baseline(s, "baseline_aug"),
        "deep_cnn": build_deep_cnn,
        "cnn_1d": build_cnn_1d,
    }

    model = builders[name](input_shape)
    compile_model(model, 1e-3)

    # Augmented models see a different version of each clip every epoch, so they get more patience
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks(patience=20 if use_aug else 15), shuffle=False, verbose=0)
    return model, merge_histories(history)

# Evaluation and plots
def plot_history(history, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ("loss", "accuracy")):
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        ax.set_title(f"{name}: {key}")
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"curves_{name}.png", dpi=110)
    plt.close(fig)

# Plot confusion matrices
def plot_confusion_matrices(cms: dict):
    """One confusion matrix per model, summed over all seeds."""
    fig, axes = plt.subplots(1, len(cms), figsize=(4 * len(cms), 4.2), squeeze=False)
    for ax, (name, cm) in zip(axes[0], cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap="Blues", colorbar=False)
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{name}\n(all seeds, acc {acc:.3f})")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrices.png", dpi=110)
    plt.close(fig)

# Plot model comparisons
def plot_comparison(summary: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(summary.index, summary["test_acc_mean"], yerr=summary["test_acc_std"], capsize=5, color="#4C72B0")
    ax.axhline(1 / len(CLASSES), color="gray", linestyle="--", linewidth=1, label="chance")
    for i, (v, sd) in enumerate(zip(summary["test_acc_mean"], summary["test_acc_std"])):
        ax.text(i, v + sd + 0.02, f"{v:.3f}", ha="center")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test accuracy (mean +/- std over seeds)")
    ax.set_title("Model comparison (speaker-independent test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "model_comparison.png", dpi=110)
    plt.close(fig)

def main() -> None:
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--seeds", type=int, default=3, help="number of training runs per model")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    OUT_DIR.mkdir(exist_ok=True)

    # Data, split, standardization
    X, y, speakers = load_features()
    train, val, test = speaker_split(y, speakers)
    X_train, X_val, X_test = standardize(X[train], X[val], X[test])
    y_train, y_val, y_test = y[train], y[val], y[test]
    print(f"Train / val / test clips: {len(train)} / {len(val)} / {len(test)}")
    print(f"Train / val / test speakers: {len(set(speakers[train]))} / {len(set(speakers[val]))} / "
          f"{len(set(speakers[test]))} (no overlap)")
    for split_name, labels in (("train", y_train), ("val", y_val), ("test", y_test)):
        print(f"  {split_name:5s} per class: {dict(zip(CLASSES, np.bincount(labels).tolist()))}")

    # Train every model with several seeds
    rows, cms = [],{}
    best = (-1.0, None, None)
    for name in args.models:
        cms[name] = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
        for seed in range(args.seeds):
            set_seed(seed)
            start = time.time()
            model, history = train_model(name, (X_train, y_train, X_val, y_val), args.epochs, args.batch_size, seed)
            preds = model.predict(X_test, verbose=0).argmax(axis=1)
            val_acc = float((model.predict(X_val, verbose=0).argmax(axis=1) == y_val).mean())
            test_acc = float((preds == y_test).mean())
            macro_f1 = f1_score(y_test, preds, average="macro")
            cms[name] += confusion_matrix(y_test, preds, labels=range(len(CLASSES)))
            rows.append({"model": name, "seed": seed, "params": model.count_params(),
                         "epochs_run": len(history["loss"]), "val_acc": val_acc,
                         "test_acc": test_acc, "test_macro_f1": macro_f1,
                         "seconds": round(time.time() - start, 1)})
            print(f"{name:13s} seed {seed}: val acc {val_acc:.3f}  test acc {test_acc:.3f}  "
                  f"macro F1 {macro_f1:.3f}  ({rows[-1]['epochs_run']} epochs, {rows[-1]['seconds']} s)")
            if seed == 0:
                plot_history(history, name)

            # Keep a model with the best validation accuracy (never chosen by test accuracy)
            if val_acc > best[0]:
                best = (val_acc, name, model)
            keras.backend.clear_session()

    # Compare
    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "results_per_seed.csv", index=False)
    summary = results.groupby("model", sort=False).agg(
        params=("params", "first"),
        val_acc_mean=("val_acc", "mean"),
        test_acc_mean=("test_acc", "mean"),
        test_acc_std=("test_acc", "std"),
        test_f1_mean=("test_macro_f1", "mean"),
        seconds_per_run=("seconds", "mean"),
    ).fillna(0)
    
    summary.to_csv(OUT_DIR / "results_summary.csv")
    print("\n=== Model comparison (test set: unseen speakers) ===")
    print(summary.round(3).to_string())

    plot_comparison(summary)
    plot_confusion_matrices(cms)
    best[2].save(OUT_DIR / "best_model.keras")
    print(f"\nBest model by validation accuracy: {best[1]} (val acc {best[0]:.3f}), "
          f"saved to {OUT_DIR / 'best_model.keras'}")
    print(f"Figures and result tables saved to {OUT_DIR}/")

if __name__ == "__main__":
    main()
