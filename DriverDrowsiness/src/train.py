import argparse
import os

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def build_cnn_model(input_shape=(24, 24, 1)):
    """
    CNN architecture:
    Conv -> ReLU -> MaxPool -> Conv -> ReLU -> MaxPool -> Flatten -> Dense -> Output
    """
    model = models.Sequential(
        [
            layers.Conv2D(32, (3, 3), activation="relu", input_shape=input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train(
    dataset_dir: str = "dataset",
    output_model_path: str = "models/eye_state_cnn.keras",
    epochs: int = 15,
    batch_size: int = 32,
):
    train_dir = os.path.join(dataset_dir, "train")
    test_dir = os.path.join(dataset_dir, "test")

    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
    )
    test_gen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_data = train_gen.flow_from_directory(
        train_dir,
        target_size=(24, 24),
        color_mode="grayscale",
        batch_size=batch_size,
        class_mode="binary",
        shuffle=True,
    )
    test_data = test_gen.flow_from_directory(
        test_dir,
        target_size=(24, 24),
        color_mode="grayscale",
        batch_size=batch_size,
        class_mode="binary",
        shuffle=False,
    )

    print("Class indices:", train_data.class_indices)
    model = build_cnn_model(input_shape=(24, 24, 1))
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=output_model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_data,
        validation_data=test_data,
        epochs=epochs,
        callbacks=callbacks,
    )

    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    model.save(output_model_path)
    print(f"Model saved to: {output_model_path}")

    loss, acc = model.evaluate(test_data, verbose=0)
    print(f"Test loss: {loss:.4f} | Test accuracy: {acc:.4f}")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train eye state CNN model")
    parser.add_argument("--dataset_dir", type=str, default="dataset", help="Path to dataset folder")
    parser.add_argument(
        "--output_model_path",
        type=str,
        default="models/eye_state_cnn.keras",
        help="Path to save trained model",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    args = parser.parse_args()

    train(
        dataset_dir=args.dataset_dir,
        output_model_path=args.output_model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
