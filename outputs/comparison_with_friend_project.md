# DeepFER: comparison with a friend's project

Both projects use the **same dataset** (verified file-by-file: 28,709 train / 7,178 test images, byte-identical) and
were evaluated on the same 7,178 test images.

## Accuracy

| Model | Test accuracy | Macro F1 | Accuracy without train duplicates | How the checkpoint was chosen |
|---|---|---|---|---|
| Friend `models/emotion_model.keras` (= `final_emotion_model.keras`, identical predictions) | 58.0 % | 0.498 | 56.6 % | on the **test set** (it was also the validation set) |
| Friend, as `predict.py` would label it | 34.6 % | 0.281 | 35.2 % | (label-order bug, see below) |
| Mine v1 | 56.7 % | 0.523 | - | separate validation split |
| **Mine v2 (final)** | **60.7 %** | **0.557** | **59.4 %** | separate validation split |

The friend's number is slightly optimistic because the best checkpoint and the learning-rate schedule were selected on the
test data. Mine were selected on a held-out validation split, so the test figure is an honest estimate.

## Problems found in the friend's project (confirmed by running the code)

1. **`predict.py` uses the wrong label order.** It lists `Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral`, but Keras
   orders the classes alphabetically (`... happy, neutral, sad, surprise`). Neutral, sad and surprise are therefore
   reported as sad, surprise and neutral. Accuracy through `predict.py` is 34.6 % instead of 58.0 %.
   `app.py` has the correct order. Fix: use one shared label list taken from `class_names`.
2. **The test set is used as validation data** (`validation_data=test_dataset`), so early stopping, the checkpoint and the
   learning-rate schedule all peek at the test set. Fix: split a validation set from the training data.
3. **Augmentation is never used in training.** `train.py` does not import `src/preprocess.py`, so the README's
   "data augmentation" feature is not active. Also, `preprocess.py` calls `.cache()` *after* augmenting, which would
   freeze the random augmentation after the first epoch, and it crashes on `train_dataset.class_names`
   (AttributeError: the dataset loses that attribute after `.map`).
4. **Hard-coded Windows paths** in `src/load_dataset.py` and `src/test_dataset.py`
   (`C:/Users/mansi/Desktop/...`) make them fail on any other computer.
5. **Two model files, two different checkpoint rules.** `emotion_model.keras` is saved at best `val_accuracy`,
   `final_emotion_model.keras` at best `val_loss`; `app.py` loads one and `predict.py` the other.
6. **Face detection can fail silently with new OpenCV.** `requirements.txt` allows `opencv-python>=4.10.0`, which now installs
   OpenCV 5.x; in that version the Haar-cascade XML is not shipped, so the detector in `app.py` loads empty and the app cannot find faces.
7. **No evaluation:** there is no test-set accuracy, confusion matrix or per-class report, and class imbalance
   (`disgust` has 436 images) is not handled. Macro F1 is 0.50 vs 0.56 here.
8. Smaller things: `predict.py` has no face detection (the input must already be a cropped face), `plt.show()` blocks
   `train.py`, `__pycache__` was committed, and there is no `.gitignore`.

## Problems found in my own project (all fixed in this version)

1. **README/notebook described the wrong network** ("0.64 M parameters, 32/64/128/256 filters") while the shipped model had
   354,687 parameters with narrower layers. The code now has two named presets (`strong` = v1, `light` = v2) whose
   parameter counts match the saved models exactly, and the docs state the real numbers.
2. **Under-fitting:** v1 reached only 56.7 % because of heavy dropout/augmentation. v2 lowers the
   regularisation, widens the network and uses cosine learning-rate decay.
3. **Face detection crashed with some OpenCV 5 builds** (class or XML file missing). The cascade file is now bundled in
   `models/` with fallbacks and a warning instead of a crash.
4. **Duplicate images between train and test** were not noticed; `evaluate.py` and the EDA notebook now report them and the
   accuracy without them.
5. **`requirements.txt`** allowed TensorFlow versions that cannot read `.keras` (Keras 3) files; it now requires TF >= 2.16.
6. **Webcam script untestable without a camera:** refactored into `process_frame()`, with `--video`, `--output`, `--no-display`.
7. **Streamlit `use_container_width`** is deprecated in new versions; the app now uses a compatibility helper.
8. Added `.gitignore`; removed two stale files (`src/realtime.py`, `src/utils.py`) that were left over and would have crashed.

## What the friend's project does better
- Simpler and easier to read for a beginner (one script per task, no package imports).
- Slightly higher raw test accuracy than my v1 (but see the caveat above).

## Still true for both
- Both models are small CNNs trained from scratch; neither uses transfer learning, which the project slides list as an objective.
