# DeepFER: Facial Emotion Recognition Using Deep Learning

A Deep Learning for Computer Vision project that classifies a face into one of 7 emotions:
**angry, disgust, fear, happy, neutral, sad, surprise.**
It contains the full pipeline: data analysis, a CNN trained from scratch, evaluation, a web app and a
real-time webcam / video demo.

## Results (held-out test set, 7,178 images)

| Metric | Value |
|---|---|
| Accuracy | **60.7 %** |
| Accuracy without the 568 test images that also occur in train | 59.4 % |
| Macro F1 | 0.557 |
| Weighted F1 | 0.594 |
| Best validation accuracy | 61.8 % (epoch 17 of 17 run) |

The test set was never used for training, early stopping or choosing the checkpoint (a 10 % validation
split of the training set was used for that).

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| happy | 0.817 | 0.847 | 0.832 | 1774 |
| surprise | 0.716 | 0.765 | 0.740 | 831 |
| neutral | 0.502 | 0.703 | 0.586 | 1233 |
| angry | 0.506 | 0.561 | 0.532 | 958 |
| sad | 0.495 | 0.415 | 0.452 | 1247 |
| disgust | 0.439 | 0.423 | 0.431 | 111 |
| fear | 0.492 | 0.243 | 0.325 | 1024 |

**Reading the results**
- `happy` and `surprise` are recognised best; `fear` is the weakest class (F1 0.33).
- Most frequent confusions:
  - `sad` predicted as `neutral`: 361 images (29% of all `sad` images)
  - `fear` predicted as `sad`: 219 images (21% of all `fear` images)
  - `fear` predicted as `neutral`: 179 images (17% of all `fear` images)
  - `fear` predicted as `angry`: 177 images (17% of all `fear` images)
- `disgust` has only 436 training images; class weights help, but its F1 is still low (0.43).
- Training accuracy is now close to validation accuracy, so the model is no longer clearly under-fitting.
- The curves in `outputs/training_curves_deepfer_cnn.png` are still rising when training stops, so longer training is the most likely cheap way to improve accuracy. The dip at epoch 8 is the instability at the high learning rate just before the first interruption.
- Dataset caveat: about 8 % of the test images have a pixel-identical copy in the training set
  and some duplicate groups carry conflicting labels (see `notebooks/01_eda.ipynb`). This noise limits the accuracy any
  model can reach on this dataset and is why the table also lists accuracy without the duplicates.

### Versions
| Version | Preset | Parameters | Best val. acc. | Test acc. |
|---|---|---|---|---|
| v1 (`models/deepfer_cnn_v1.keras`) | `strong` | 354,687 | 58.3 % | 56.7 % |
| **v2 (`models/deepfer_cnn.keras`, used by the apps)** | `light` | 642,727 | 61.8 % | 60.7 % |

v1 under-fitted (heavy dropout/augmentation, narrow layers, short training). v2 reduces the regularisation, widens the
network and uses a cosine learning-rate schedule. The comparison with a second student project is in
`outputs/comparison_with_friend_project.md`.

Plots are in `outputs/`: `training_curves_deepfer_cnn.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`,
`per_class_metrics.png`, `misclassified_examples.png` (v1 results are in `outputs/v1/`).
Numbers are in `outputs/metrics.json` and `outputs/classification_report.txt`.

## Project structure

```
DeepFER/
├── dataset/archive-3/        # train/ and test/, one folder per emotion (48x48 grayscale)
├── notebooks/
│   ├── 01_eda.ipynb          # class balance, samples, mean faces, duplicate check
│   ├── 02_training.ipynb     # architecture, training setup, curves, v1 vs v2, augmentation demo
│   └── 03_evaluation.ipynb   # test metrics, confusion matrix, mistakes, inference demo
├── src/
│   ├── config.py             # paths, class names, hyper-parameters
│   ├── data.py               # loading + caching, stratified split, class weights
│   ├── model.py              # CNN presets (strong = v1, light = v2) + optional MobileNetV2 transfer model
│   ├── train.py              # training script (supports --resume)
│   ├── evaluate.py           # test-set metrics and plots
│   └── predict.py            # face detection, preprocessing, inference, drawing
├── models/
│   ├── deepfer_cnn.keras     # trained model v2 (best validation checkpoint)
│   ├── deepfer_cnn_v1.keras  # first model, kept for comparison
│   └── haarcascade_frontalface_default.xml   # face detector (bundled, see Notes)
├── app/
│   ├── streamlit_app.py      # web app: upload a photo or use the camera
│   └── realtime_webcam.py    # real-time recognition from a webcam or a video file
├── outputs/                  # plots, metrics, training history and logs
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow >= 2.16 is required because the models are saved in the Keras 3 `.keras` format.

## Usage (run from the project root)

```bash
python -m src.train --epochs 24                 # train v2 (about 1.5-3 min/epoch on one CPU core)
python -m src.train --preset strong --schedule plateau --epochs 30   # v1 settings
python -m src.train --resume --epochs 10 --lr 0.00025 --schedule plateau   # continue from the saved model
python -m src.evaluate                          # metrics + plots in outputs/
streamlit run app/streamlit_app.py              # web app
python app/realtime_webcam.py                   # real-time webcam (press q to quit)
python app/realtime_webcam.py --video clip.mp4 --output out.mp4 --no-display   # process a video file
python -m src.train --model transfer            # optional: MobileNetV2 transfer learning
```

The trained model in `models/` lets you run the evaluation and the apps immediately.
The model takes raw pixel values (0-255) and rescales them internally.

## Method

- **Data:** 28,709 training and 7,178 test images, 48x48 grayscale. 10 % of the training set (stratified)
  is held out for validation; the test set is used only for the final evaluation.
- **Imbalance:** `happy` has about 16 times more images than `disgust`. Training uses square-root
  inverse-frequency class weights.
- **Augmentation:** horizontal flip, rotation, zoom and translation, active only in training (half strength in v2).
- **Model (v2):** VGG-style CNN, 4 convolution blocks (32, 64, 128, 256 filters; Conv-BatchNorm-ReLU) with max-pooling and
  dropout, global average pooling, Dense(256) and a 7-way softmax; 642,727 parameters.
- **Training (v2):** Adam with cosine learning-rate decay, class weights, EarlyStopping, checkpoint on best validation accuracy. The sandbox killed the process twice, so training ran in two interrupted parts: 8 epochs (lr 2e-3, 24-epoch cosine plan), then a resume from the best checkpoint with a fresh 10-epoch cosine cycle starting at lr 1.2e-3, which was interrupted after its 9th epoch when the learning rate had almost fully decayed (17 epochs in total; the history/curves were rebuilt from the logs). Logs: `outputs/train_log_v2.txt`, `outputs/train_log_v2b.txt`.
- **Inference:** Haar-cascade face detection, crop to 48x48 grayscale, CNN prediction. The webcam script smooths
  predictions over the last 5 frames.

## Notes and limitations

- Accuracy is about 61 %; do not use this model for decisions about people. Real photos with unusual
  lighting, angles, glasses or occlusion are less reliable than the dataset images.
- Some OpenCV 5 wheels do not ship the Haar-cascade XML file, so it is bundled in `models/`. `requirements.txt` allows
  any OpenCV >= 4.8; the face-detection code was tested with OpenCV 4.12 and 5.0.
- The MobileNetV2 transfer-learning option is included but was **not trained or evaluated** (it needs ImageNet weights
  and a faster machine).
- The live webcam path needs a physical camera and was not tested with one. The same code (`process_frame`) was tested on a
  generated video file, and the Streamlit app was smoke-tested for start-up.

## Dataset

Facial-expression images organised as `dataset/archive-3/{train,test}/<emotion>/` (FER-style, 35,887 images).
