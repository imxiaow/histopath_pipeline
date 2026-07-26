"""
Stage 2/3 - Transfer learning (mirrors "enhanced model accuracy using a
GoogLeNet-Inception V3 CNN with transfer learning" / "adapted pre-trained
InceptionResNetV2 models from Keras" from the original project).

Loads a Keras application backbone, freezes it, and trains a small
classification head on top -- the same transfer-learning recipe as the
original project, just swap `--backbone` to InceptionResNetV2 or
InceptionV3 and `--weights imagenet` when you have normal internet access.
"""
import argparse
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


BACKBONES = {
    "MobileNetV2": tf.keras.applications.MobileNetV2,
    "InceptionV3": tf.keras.applications.InceptionV3,
    "InceptionResNetV2": tf.keras.applications.InceptionResNetV2,
}


def build_model(backbone_name: str, weights: str, image_size: int):
    weights = None if weights == "none" else weights
    backbone_fn = BACKBONES[backbone_name]
    base = backbone_fn(
        include_top=False,
        weights=weights,
        input_shape=(image_size, image_size, 3),
    )
    # Classic transfer learning: freeze the pretrained backbone and only train
    # the new head. If no pretrained weights are available (e.g. offline /
    # network-restricted environment), freezing random weights would just
    # produce random features, so fall back to training the whole network.
    base.trainable = weights is None
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--backbone", default="MobileNetV2")
    p.add_argument("--weights", default="none")
    p.add_argument("--image-size", type=int, default=96)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--model-out", required=True)
    p.add_argument("--history-out", required=True)
    args = p.parse_args()

    train = np.load(args.train)
    val = np.load(args.val)

    model = build_model(args.backbone, args.weights, args.image_size)
    history = model.fit(
        train["X"], train["y"],
        validation_data=(val["X"], val["y"]),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
    )
    model.save(args.model_out)
    with open(args.history_out, "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
    print(f"Saved model -> {args.model_out}")
