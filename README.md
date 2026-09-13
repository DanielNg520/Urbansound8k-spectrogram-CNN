# UrbanSound8K: CNN vs. SVM Audio Classification with Noise Robustness Analysis

A comparative study of CNN and SVM approaches to urban sound classification, with a post-hoc noise robustness experiment evaluating model degradation under additive white Gaussian noise (AWGN) — conditions representative of real-world edge deployment environments.

**Course:** ECE 176 – Introduction to Deep Learning, UC San Diego  
**Dataset:** [UrbanSound8K](https://urbansounddataset.webaudio.net/urbansound8k.html) (10 classes, 8732 clips, official 10-fold CV)

---

## Results Summary

### Clean Data (10-Fold Cross-Validation)

| Model | Mean Accuracy | Std |
|-------|:---:|:---:|
| CNN (Mel Spectrogram) | **73.3%** | ±5.2% |
| SVM (MFCC) | 66.1% | ±5.0% |

### Noise Robustness (AWGN, No Retraining)

| SNR Level | CNN Accuracy | SVM Accuracy | CNN Advantage |
|-----------|:---:|:---:|:---:|
| Clean | 73.3% | 66.1% | +7.2 pp |
| 20 dB | 75.5% | 59.8% | +15.7 pp |
| 10 dB | 73.2% | 52.8% | +20.4 pp |
| 5 dB | 70.6% | 43.2% | +27.4 pp |
| 0 dB | 66.2% | 29.3% | +36.9 pp |
| −5 dB | 56.7% | 19.4% | +37.3 pp |

CNN advantage grows from **+7 pp on clean data to +37 pp at −5 dB SNR**, without retraining either model. SVM collapses near chance at severe noise while CNN retains meaningful classification ability.

> **Edge deployment relevance:** The −5 to 0 dB SNR range corresponds to realistic microphone noise floors on embedded systems and IoT devices (e.g., ESP32 with an I2S MEMS microphone). This experiment directly simulates what happens when a trained model is deployed to a noisy acoustic environment without domain adaptation.

---

## Approach

### CNN Pipeline
- **Input:** 128-band Mel spectrogram, 128×128 px, computed with librosa
- **Architecture:** Custom CNN — Conv→BN→ReLU→Pool stack, followed by FC layers and dropout
- **Training:** PyTorch, 10-fold CV following official UrbanSound8K split protocol (clips from the same recording are never split across folds)

### SVM Pipeline
- **Input:** 40 MFCC features (mean + variance across time = 80-dim vector)
- **Classifier:** RBF-kernel SVM via scikit-learn
- **Same fold protocol** as CNN for a fair comparison

### Noise Robustness Experiment
AWGN injected at inference time only — neither model was retrained or fine-tuned. This is a **post-hoc distribution shift test**, not a data augmentation study.

```python
def add_awgn(signal, snr_db):
    signal_power = np.mean(signal ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
    return signal + noise
```

---

## Key Findings

- CNN's learned spatial features from spectrograms are substantially more robust to noise than MFCC statistics fed to an SVM
- The **drilling** class is a notable exception: SVM outperforms CNN under heavy noise (−5 dB), likely due to the class's distinctive low-frequency tonal content that survives noise better in MFCC space
- SVM's hand-crafted feature pipeline degrades near-linearly with SNR; CNN degradation is sublinear until −5 dB
- Fold-to-fold variance is high (expected on UrbanSound8K due to grouped, non-random splits) — mean across all 10 folds is the meaningful metric

---

## Visualizations

### Noise Robustness Curves
![Noise Robustness](noise_robustness.png)

### Per-Class Accuracy at 5 dB SNR
![Per-Class Noise 5dB](per_class_noise_5db.png)

### CNN Confusion Matrix (Clean Data)
![Confusion Matrix](confusion_matrix.png)

---

## Repo Structure

```
.
├── ECE176_Complete_Notebook.ipynb   # Full pipeline: preprocessing → training → noise experiment
├── cnn_results.json                 # Per-fold CNN accuracy (clean)
├── svm_results.json                 # Per-fold SVM accuracy (clean)
├── noise_results.json               # CNN vs SVM accuracy at all SNR levels
├── confusion_matrix.png
├── noise_robustness.png
├── per_class_noise_5db.png
└── ECE176_Final_Report_SUBMIT.pdf   # Full written report
```

---

## Setup

```bash
pip install torch torchaudio librosa scikit-learn numpy matplotlib
```

The notebook is self-contained. Dataset must be downloaded separately from the [official source](https://urbansounddataset.webaudio.net/urbansound8k.html) and placed at the path configured in the notebook.

**Recommended:** Run on Google Colab with GPU runtime. The notebook was developed on Colab Pro (A100).

---

## Edge ML Notes

This project does not include on-device deployment, but the noise robustness experiment was designed with edge scenarios in mind:

- The SNR range tested (−5 to 20 dB) covers typical embedded microphone operating conditions
- The CNN's Mel spectrogram input is compatible with ONNX export for TFLite/TensorRT conversion
- Planned extensions: post-training quantization (float32 → int8), FLOP/latency profiling, ONNX export

---

## References

1. Salamon, J., Jacoby, C., & Bello, J. P. (2014). A Dataset and Taxonomy for Urban Sound Research. *ACM MM*.
2. McFee, B. et al. (2015). librosa: Audio and Music Signal Analysis in Python. *SciPy*.
3. Paszke, A. et al. (2019). PyTorch: An Imperative Style Deep Learning Library. *NeurIPS*.
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*.
