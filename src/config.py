"""Central configuration for the DeepFER project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset" / "archive-3"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
CACHE_FILE = ROOT / "dataset" / ".fer_cache.npz"

MODEL_PATH = MODELS_DIR / "deepfer_cnn.keras"
HISTORY_PATH = OUTPUTS_DIR / "history.json"

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 48           # FER images are 48x48 grayscale
BATCH_SIZE = 64
EPOCHS = 40
VAL_SPLIT = 0.10        # fraction of train set held out for validation
SEED = 42
