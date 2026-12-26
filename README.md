# Urban Sound Classification: CNN vs. SVM

Classifies 10 city sounds (sirens, drilling, dog barks and others) and tests how well each model survives noise it was not tuned for. Individual final project for ECE 176, Introduction to Deep Learning, UC San Diego, 2026.

**Stack:** Python, PyTorch, librosa, scikit-learn, Google Colab (GPU)

## Results

Mean accuracy over the official 10 folds of [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) (8,732 clips). Noise was added at test time only, with no retraining.

| Test audio | CNN | SVM | CNN lead |
|---|:---:|:---:|:---:|
| Clean | **73.3%** (±5.2) | 66.1% (±5.0) | 7.2 points |
| 10 dB SNR | 73.2% | 52.8% | 20.4 points |
| 0 dB SNR | 66.2% | 29.3% | 36.9 points |
| -5 dB SNR | 56.7% | 19.4% | 37.3 points |

![Accuracy of both models as noise increases](results/noise_robustness.png)

Drilling is the exception: at -5 dB the SVM still beats the CNN on that class.

## How it works

- **CNN:** each clip becomes a 128×128 log-mel spectrogram, classified by a 4-block network with about 8.8M parameters.
- **SVM baseline:** 40 MFCCs per clip, reduced to their mean and standard deviation (80 values), with an RBF kernel.
- **Noise test:** white Gaussian noise at five levels, from 20 dB down to -5 dB SNR.

## Run it

1. Open `ECE176_Complete_Notebook.ipynb` in Google Colab and select a GPU runtime.
2. Follow Part 1 to connect Google Drive and download the dataset.
3. Run the remaining cells in order. Training saves checkpoints, so it can resume after a disconnect.

To read the results without running anything, see `results/` or the [full report](ECE176_Final_Report_SUBMIT.pdf).

## Limitations

- The CNN's best epoch was chosen on the same fold used for testing, so its accuracy is somewhat optimistic. A separate validation fold would fix this.
- CNN training included light random noise as augmentation, which may explain part of its robustness.
- Only synthetic white noise was tested, not real street recordings.
