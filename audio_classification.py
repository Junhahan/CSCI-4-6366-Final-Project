"""
Data stage of the project:
Index the dataset and run basic exploratory data analysis (EDA)
Visualize example waveforms and log-mel spectrograms
Preprocess audio (resample to 16 kHz, pad/trim to 1 s, log-mel spectrogram)

Speaker-independent train / validation / test split, standardization, data augmentation

The models, training and comparison are in train_models.py, which imports this file.
"""

from pathlib import Path

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold

# Configuration
DATA_DIR = Path(__file__).resolve().parent / "Animals"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
CLASSES = ["bird", "cat", "dog"]

SAMPLE_RATE = 16_000  # Speech Commands clips are 16 kHz
CLIP_SECONDS = 1.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)
N_FFT = 512  # 32 ms window
HOP_LENGTH = 160  # 10 ms hop -> ~101 frames per clip
N_MELS = 64


# Index the dataset + EDA
def build_index(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    # Return one row per clip with its path, label, speaker id, sample rate and duration.
    rows = []
    for label in CLASSES:
        # Iterate over all WAV files in the class subdirectory
        for wav in sorted((data_dir / label).glob("*.wav")):
            info = librosa.get_duration(path=str(wav))
            sr = librosa.get_samplerate(str(wav))
            # Check if the sample rate is consistent
            if sr != SAMPLE_RATE:
                print(f"Warning: {wav} has sample rate {sr} (expected {SAMPLE_RATE})")
            rows.append({
                "path": str(wav),
                "label": label,
                # Speech Commands file names are <speaker>_nohash_<n>.wav
                "speaker": wav.stem.split("_nohash_")[0],
                "sample_rate": sr,
                "duration": info,
            })
    return pd.DataFrame(rows)

# Exploratory Data Analysis
def run_eda(df: pd.DataFrame) -> None:
    print("\n=== Dataset summary ===")
    print(f"Total clips: {len(df)}")
    print(df["label"].value_counts().reindex(CLASSES).to_string())
    print(f"\nSample rates: {sorted(df['sample_rate'].unique())}")
    print("\nDuration (s):")
    print(df["duration"].describe().round(3).to_string())
    print(f"Clips shorter than 1 s: {(df['duration'] < CLIP_SECONDS).sum()}")
    print(f"Unique speakers: {df['speaker'].nunique()}")

    # Plot class balance
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = df["label"].value_counts().reindex(CLASSES)
    axes[0].bar(counts.index, counts.values, color=["#4C72B0", "#DD8452", "#55A868"])
    axes[0].set_title("Clips per class")
    axes[0].set_ylabel("Number of clips")

    # Annotate bars with counts
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 2, str(v), ha="center")
    axes[1].hist(df["duration"], bins=30, color="#4C72B0")
    axes[1].set_title("Clip duration")
    axes[1].set_xlabel("Seconds")
    axes[1].set_ylabel("Number of clips")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "eda_class_balance_duration.png", dpi=120)
    plt.close(fig)

# Preprocessing
def load_clip(path: str) -> np.ndarray:
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    # Pad or trim the audio to 1 second
    if len(y) < CLIP_SAMPLES:
        pad = CLIP_SAMPLES - len(y)
        # Pad with zeros
        y = np.pad(y, (pad // 2, pad - pad // 2))   # center the word
    return y[:CLIP_SAMPLES]

# Compute log-mel spectrogram
def log_mel(y: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    return librosa.power_to_db(mel, ref=np.max)

# Plot examples
def plot_examples(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, len(CLASSES), figsize=(14, 7), constrained_layout=True)
    # Plot waveforms
    for col, label in enumerate(CLASSES):
        path = df[df["label"] == label].iloc[0]["path"]
        y = load_clip(path)
        t = np.arange(len(y)) / SAMPLE_RATE
        axes[0, col].plot(t, y, linewidth=0.6)
        axes[0, col].set_title(f'"{label}" waveform')
        axes[0, col].set_xlabel("Time (s)")
        img = librosa.display.specshow(
            log_mel(y), sr=SAMPLE_RATE, hop_length=HOP_LENGTH,
            x_axis="time", y_axis="mel", ax=axes[1, col],
        )
        axes[1, col].set_title(f'"{label}" log-mel spectrogram')
    fig.colorbar(img, ax=axes[1, :].tolist(), format="%+2.0f dB")
    fig.savefig(OUT_DIR / "examples_waveform_spectrogram.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

# Return X of shape (n, N_MELS, frames, 1) and integer labels y
def featurize(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = np.stack([log_mel(load_clip(p)) for p in df["path"]]).astype("float32")
    y = df["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    return X[..., np.newaxis], y


SPLIT_SEED = 42  # the split stays fixed; only model initialization / shuffling changes per seed


# Features with speaker ids (used by train_models.py)
def load_features() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return spectrograms X (n, 64, 101, 1), labels y and speaker ids. Cached after the first run."""
    cache = OUT_DIR / "features.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if "speakers" in data:
            return data["X"], data["y"], data["speakers"]
    print("Computing log-mel spectrograms ...")
    df = build_index()
    X, y = featurize(df)
    speakers = df["speaker"].to_numpy().astype(str)
    np.savez_compressed(cache, X=X, y=y, speakers=speakers)
    return X, y, speakers


def speaker_split(y, speakers, seed: int = SPLIT_SEED):
    """
    Speaker-independent split: every clip from a speaker goes to the same set, so the test set only
    has voices the model never heard. StratifiedGroupKFold keeps the class balance close to equal.
    Test = 1 of 7 folds (~14%), validation = 1 of 6 folds of the rest (~14%), train = the rest (~71%).
    """
    idx = np.arange(len(y))
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    rest, test = next(outer.split(idx, y, speakers))
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    tr, va = next(inner.split(rest, y[rest], speakers[rest]))
    train, val = rest[tr], rest[va]
    # Sanity check: no speaker in more than one set
    s_tr, s_va, s_te = set(speakers[train]), set(speakers[val]), set(speakers[test])
    assert not (s_tr & s_va or s_tr & s_te or s_va & s_te), "speaker leakage between splits"
    return train, val, test


def standardize(X_train, *others):
    """Standardize with mean/std from the training set only (no test leakage)."""
    mean, std = X_train.mean(), X_train.std() + 1e-6
    return [(X - mean) / std for X in (X_train, *others)]


# Data augmentation (training set only)
def augment(x, y):
    """
    x: one standardized spectrogram (mel, frames, 1).
    - Random time shift of up to +/-10 frames (100 ms), filling the gap with the minimum value (silence)
    - SpecAugment: one frequency mask (up to 8 mel bands) and one time mask (up to 15 frames)
    """
    n_mels, n_frames = x.shape[0], x.shape[1]
    fill = tf.reduce_min(x)

    shift = tf.random.uniform([], -10, 11, dtype=tf.int32)
    x = tf.roll(x, shift=shift, axis=1)
    frame_ids = tf.range(n_frames)[tf.newaxis, :, tf.newaxis]
    wrapped = tf.logical_or(frame_ids < shift, frame_ids >= n_frames + shift)
    x = tf.where(wrapped, fill, x)

    def mask(x, axis_len, max_width, axis):
        width = tf.random.uniform([], 0, max_width + 1, dtype=tf.int32)
        start = tf.random.uniform([], 0, axis_len - width + 1, dtype=tf.int32)
        ids = tf.range(axis_len)
        m = tf.logical_and(ids >= start, ids < start + width)
        m = tf.reshape(m, [-1, 1, 1] if axis == 0 else [1, -1, 1])
        return tf.where(m, fill, x)

    x = mask(x, n_mels, 8, axis=0)
    x = mask(x, n_frames, 15, axis=1)
    return x, y


def make_datasets(X_train, y_train, X_val, y_val, batch_size: int, use_aug: bool, seed: int):
    train = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(len(y_train), seed=seed)
    if use_aug:
        train = train.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    train = train.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size)
    return train, val



def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)

    # Index + EDA
    df = build_index()
    run_eda(df)

    # Example plots
    plot_examples(df)

    X, y = featurize(df)
    print(f"Feature tensor: {X.shape}  (clips, mel bands, frames, channels)")
    print(f"Feature range: {X.min():.1f} to {X.max():.1f} dB")
    np.savez_compressed(OUT_DIR / "features.npz", X=X, y=y,
                        speakers=df["speaker"].to_numpy().astype(str))


if __name__ == "__main__":
    main()
