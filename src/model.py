"""Model definitions: a custom CNN (main model) and an optional transfer-learning model."""
from tensorflow import keras
from tensorflow.keras import layers

from .config import IMG_SIZE, NUM_CLASSES


# Regularisation presets. "strong" (v1) under-fitted: validation accuracy stayed above training
# accuracy. "light" keeps augmentation/dropout but at about half the strength.
PRESETS = {
    # v1: first shipped model (354,687 params). Under-fitted: val accuracy stayed above train accuracy.
    "strong": dict(width=0.75, b2_convs=1, drops=(0.15, 0.25, 0.30, 0.35), head_drop=0.5, aug=1.0),
    # v2: wider network (642,727 params) with about half the dropout / augmentation strength.
    "light":  dict(width=1.00, b2_convs=2, drops=(0.10, 0.15, 0.20, 0.25), head_drop=0.4, aug=0.5),
}


def augmentation(strength=1.0):
    """Random augmentation layers (only active during training)."""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08 * strength),
        layers.RandomZoom(0.10 * strength),
        layers.RandomTranslation(0.08 * strength, 0.08 * strength),
    ], name="augmentation")


def _conv_block(x, filters, n_convs=2, drop=0.25):
    for _ in range(n_convs):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(drop)(x)


def build_cnn(preset="light", width=None):
    """VGG-style CNN for 48x48 grayscale faces.

    Input: uint8/float pixels in 0-255 (rescaling to 0-1 happens inside the model).
    `preset` selects the architecture/regularisation, see PRESETS.
    """
    cfg = PRESETS[preset]
    width = cfg["width"] if width is None else width
    d1, d2, d3, d4 = cfg["drops"]
    f = lambda c: max(8, int(c * width))
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 1))
    x = layers.Rescaling(1.0 / 255)(inp)
    x = augmentation(cfg["aug"])(x)
    x = _conv_block(x, f(32), n_convs=1, drop=d1)
    x = _conv_block(x, f(64), n_convs=cfg["b2_convs"], drop=d2)
    x = _conv_block(x, f(128), n_convs=2, drop=d3)
    x = _conv_block(x, f(256), n_convs=1, drop=d4)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(cfg["head_drop"])(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inp, out, name="deepfer_cnn")


def build_transfer(base="MobileNetV2", size=96, weights="imagenet", trainable_base=False):
    """Transfer-learning model (ImageNet backbone + new classification head).

    Accepts the same 48x48x1 input as the CNN: images are resized to `size`,
    replicated to 3 channels and fed into the pretrained backbone.
    """
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 1))
    x = augmentation()(inp)
    x = layers.Resizing(size, size)(x)
    x = layers.Concatenate()([x, x, x])
    if base == "MobileNetV2":
        x = keras.applications.mobilenet_v2.preprocess_input(x)   # expects 0-255
        backbone = keras.applications.MobileNetV2(
            input_shape=(size, size, 3), include_top=False, weights=weights)
    else:
        raise ValueError(f"unsupported base: {base}")
    backbone.trainable = trainable_base
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inp, out, name=f"deepfer_{base.lower()}")
