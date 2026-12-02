# CSCI-4-6366-Final-Project
CSCI 4/6366: Intro to Deep Learning Final Project

## Audio Classification: "bird", "cat", or "dog"

### Project summary
For the Project, we chose the pre-approved Audio Classification project. This project creates a deep learning model that labels short audio clips of people saying "bird," "cat," or "dog" from the Kaggle dataset, as described in the project description. Each clip will become a log-mel spectrogram for a CNN classifier, which we will compare against other CNN designs using test accuracy and a confusion matrix.

Our pipeline:
1. Load each clip at 16 kHz and pad or trim it to 1 second.

2. Convert each clip to a log-mel spectrogram, which lets us treat the audio as a single-channel image.

3. Train a baseline CNN classifier from scratch.

4. Compare the baseline with other CNN designs using test accuracy and confusion matrices

### initial work
[`audio_classification.py`](audio_classification.py) includes the initial stage of the project [`audio_classification.ipynb`](audio_classification.ipynb):

- Loads all the 610 clips that have been placed in the folder `Animals/` (193 bird, 207 cat, 210 dog; 16 kHz mono WAV)
- Indices the clips and confirms the class distribution, clip durations, sampling frequencies, and speaker counts
- Plots example waveforms and logarithmic Mel spectrograms per class
- Performs some preprocessing of the audio (resampling to 16 kHz, padding/truncating to 1 second, 64-band logarithmic Mel spectrogram) leading to a feature tensor of shape `(610, 64, 101, 1)` which will be saved as a file called `outputs/features.npz`

**What we found so far:** The data is nearly balanced in class proportions, every clip is 16 kHz, and 74 out of 610 are shorter than 1 s (shortest at 0.51 s), so they are zero-padded to 1s. The clips are taken from 531 unique speakers.

**Next steps:** stratified train / validation / test splits, a baseline CNN trained from scratch, then the deeper / 1D / pretrained models listed above, data
augmentation, and more clips from Speech Commands if needed.

### Team members
| Junha Han | [@Junhahan](https://github.com/Junhahan) |
| Kyungmin Baek | [@min-04A](https://github.com/min-04A) |

### Datasets
- **Human Words Audio Classification** (Kaggle, primary dataset):
  https://www.kaggle.com/datasets/warcoder/cats-vs-dogs-vs-birds-audio-classification
- **Speech Commands v0.02** (Google; original source of the recordings, and extra data if we need it):
  http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz
  (paper: Warden, 2018, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, https://arxiv.org/abs/1804.03209)
  The archive (2.3 GB) is too large for GitHub, so it is not in the repository; download it from the link above.

### References
- Keras: (https://keras.io/examples/audio/stft/)
- TensorFlow: (https://www.tensorflow.org/tutorials/audio/simple_audio)
- Hershey et al., (https://arxiv.org/abs/1609.09430), ICASSP 2017
- Gemmeke et al., (https://research.google.com/audioset/), ICASSP 2017

