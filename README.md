# CSCI-4-6366-Final-Project
CSCI 4/6366: Intro to Deep Learning Final Project

## Audio Classification: "bird", "cat", or "dog"

### Project summary
For the Project, we chose the pre-approved Audio Classification project. This project creates a deep learning model that labels short audio clips of people saying "bird," "cat," or "dog" from the Kaggle dataset, as described in the project description. Each clip becomes a log-mel spectrogram for a CNN classifier, which we compare against other CNN designs using test accuracy and a confusion matrix.

Our pipeline:
1. Load each clip at 16 kHz and pad or trim it to 1 second.

2. Convert each clip to a log-mel spectrogram, which lets us treat the audio as a single-channel image.

3. Train a baseline CNN classifier from scratch.

4. Compare the baseline with other CNN designs using test accuracy and confusion matrices.

### Data and preprocessing
[`audio_classification.py`](audio_classification.py) handles the data side of the project:

- Loads all the 610 clips that have been placed in the folder `Animals/` (193 bird, 207 cat, 210 dog; 16 kHz mono WAV)
- Indexes the clips and confirms the class distribution, clip durations, sampling frequencies, and speaker counts
- Plots example waveforms and logarithmic Mel spectrograms per class
- Performs some preprocessing of the audio (resampling to 16 kHz, padding/truncating to 1 second, 64-band logarithmic Mel spectrogram) leading to a feature tensor of shape `(610, 64, 101, 1)` which is saved as `outputs/features.npz`
- **Speaker-independent split:** about 70 / 15 / 15 (437 / 86 / 87 clips), stratified by class. All clips from one speaker go to the same set, so the test set only has voices the models never heard.
- **Standardization** with training-set statistics only.
- **Data augmentation** (training only): random time shift of up to 100 ms and SpecAugment frequency/time masking.

**What we found so far:** The data is nearly balanced in class proportions, every clip is 16 kHz, and 74 out of 610 are shorter than 1 s (shortest at 0.51 s), so they are zero-padded to 1s. The clips are taken from 531 unique speakers.

### Model training and comparison
[`train_models.py`](train_models.py) trains five models on the data from `audio_classification.py`, each with
3 random seeds, and compares them on the speaker-independent test set:

| Model | Description | Parameters | Test accuracy (mean ± std) | Test macro F1 |
|-------|-------------|-----------:|---------------------------:|--------------:|
| `baseline` | 3-block 2D CNN, no augmentation | 28k | 0.870 ± 0.035 | 0.868 |
| `baseline_aug` | same CNN, with augmentation | 28k | 0.801 ± 0.018 | 0.793 |
| `deep_cnn` | 4 double-conv blocks (VGG style), with augmentation | 481k | **0.950 ± 0.007** | **0.951** |
| `cnn_1d` | 1D CNN over time, mel bands as channels, with augmentation | 122k | 0.943 ± 0.011 | 0.942 |
| `mobilenet` | ImageNet-pretrained MobileNetV2, frozen then fine-tuned | 2.4M | 0.793 ± 0.020 | 0.788 |

**What we found:** the deeper 2D CNN and the 1D CNN are clearly best (about 95%) and also the most stable acrossn seeds. The 1D CNN gets almost the same accuracy in about 10 s of training, against about 130 s for the deep CNN. The ImageNet-pretrained MobileNet does worst, so features learned from photos did not transfer well to spectrograms with this little data. In the smaller models, most mistakes are "dog" clips predicted as "bird" or "cat". Augmentation lowered the small baseline's accuracy; many runs were still improving when they hit the 60-epoch limit, so the augmented models may need longer training.

`train_models.py` saves the comparison chart, confusion matrices, training curves, result tables and the best model (chosen by validation accuracy) to `outputs/`. The results of our full run are included in [`outputs/`](outputs), so the notebook can be opened without retraining (about 20 minutes).

Most remaining errors come from clips where the word is cut off: 3 of the best model's 4 test mistakes are clips with only a short burst of sound at the very end.

**Presentation notebook:** [`project_presentation.ipynb`](project_presentation.ipynb) walks through the whole project in order: data, spectrograms, the speaker split and augmentation, diagrams and explanations of each model, a live training run, the results, and the best model's predictions on individual test clips (with audio).

**Next steps:** train the augmented models for longer, add more "bird" / "cat" / "dog" clips from Speech Commands so the test set is larger, and write up the final analysis.

### Running
```bash
pip install -r requirements.txt
python audio_classification.py   # data checks, example plots, features
python train_models.py           # all models, 3 seeds each (about 20 min on a laptop CPU)
python train_models.py --seeds 1 --epochs 10 --models baseline cnn_1d   # quick run
jupyter notebook project_presentation.ipynb   # presentation (run train_models.py first)
```
The clips must be in `Animals/bird`, `Animals/cat` and `Animals/dog` (download from the Kaggle link below).

### Team members
| Name | GitHub username |
|------|-----------------|
| Junha Han | [@Junhahan](https://github.com/Junhahan) |
| Kyeongmin Baek | [@min-04A](https://github.com/min-04A) |

### Datasets
- **Human Words Audio Classification** (Kaggle, primary dataset):
  https://www.kaggle.com/datasets/warcoder/cats-vs-dogs-vs-birds-audio-classification
- **Speech Commands v0.02** (Google; original source of the recordings, and extra data if we need it):
  http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz
  (paper: Warden, 2018, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, https://arxiv.org/abs/1804.03209)
  The archive (2.3 GB) is too large for GitHub, so it is not in the repository; download it from the link above.

### References
- Keras: [Audio Classification with the STFTSpectrogram layer](https://keras.io/examples/audio/stft/)
- TensorFlow: [Simple audio recognition: Recognizing keywords](https://www.tensorflow.org/tutorials/audio/simple_audio)
- Hershey et al., [CNN Architectures for Large-Scale Audio Classification](https://arxiv.org/abs/1609.09430), ICASSP 2017
- Gemmeke et al., [Audio Set: An Ontology and Human-Labeled Dataset for Audio Events](https://research.google.com/audioset/), ICASSP 2017
