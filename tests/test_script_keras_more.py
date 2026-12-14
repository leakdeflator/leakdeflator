"""Keras beyond fit(X, y): folders and generators, the old generator methods, training batch by batch."""
from leakdeflator.script import check_text

HEAD = '''import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = keras.Sequential([keras.layers.Dense(10)])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
'''
FOLDERS = ('gen = ImageDataGenerator(rescale=1 / 255)\n'
           'train_gen = gen.flow_from_directory("data/train", target_size=(64, 64))\n'
           'val_gen = gen.flow_from_directory("data/validation", target_size=(64, 64))\n'
           'test_gen = gen.flow_from_directory("data/test", target_size=(64, 64))\n')


def levels(text: str, rule: str = "S11") -> list:
    return sorted({f.level for f in check_text(HEAD + text, strict=True) if f.rule == rule})


def test_validation_folder_watched_and_test_folder_scored_once_is_clean():
    text = FOLDERS + "model.fit(train_gen, validation_data=val_gen, epochs=5, callbacks=[EarlyStopping()])\nprint(model.evaluate(test_gen))\n"
    assert check_text(HEAD + text, strict=True) == []


def test_the_test_folder_given_as_validation_data():
    assert levels(FOLDERS + "model.fit(train_gen, validation_data=test_gen, epochs=5)\n") == ["possible"]
    stopped = FOLDERS + "model.fit(train_gen, validation_data=test_gen, epochs=5, callbacks=[EarlyStopping(monitor='val_loss')])\n"
    assert levels(stopped) == ["found"]


def test_the_old_generator_methods():
    text = FOLDERS + ("model.fit_generator(train_gen, validation_data=test_gen, epochs=5, callbacks=[EarlyStopping()])\n"
                      "print(model.evaluate_generator(test_gen))\n")
    assert levels(text) == ["found"]


def test_folders_read_with_the_dataset_function():
    text = ('train_ds = tf.keras.utils.image_dataset_from_directory("images", validation_split=0.2, subset="training", seed=1)\n'
            'val_ds = tf.keras.utils.image_dataset_from_directory("images", validation_split=0.2, subset="validation", seed=1)\n'
            'test_ds = tf.keras.utils.image_dataset_from_directory("images_test")\n'
            "model.fit(train_ds, validation_data=val_ds, epochs=5, callbacks=[EarlyStopping()])\nprint(model.evaluate(test_ds))\n")
    assert check_text(HEAD + text, strict=True) == []
    assert levels(text.replace("validation_data=val_ds", "validation_data=test_ds")) == ["found"]


def test_only_scored_on_the_generator_it_was_trained_on():
    text = FOLDERS + "model.fit(train_gen, epochs=5)\nprint(model.evaluate(train_gen))\n"
    assert levels(text, "S9") == ["found"]


def test_training_batch_by_batch_with_the_test_rows_scored_every_epoch():
    text = ("(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()\n"
            "for epoch in range(10):\n    for start in range(0, 60000, 32):\n"
            "        model.train_on_batch(x_train[start:start + 32], y_train[start:start + 32])\n"
            "    loss, acc = model.evaluate(x_test, y_test)\n    print(epoch, acc)\n")
    assert levels(text) == ["possible"]
    kept = text + "    if acc > 0.99:\n        break\n"
    assert levels(kept) == ["found"]


def test_scaling_each_row_by_itself_is_silent():
    text = ("(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()\n"
            "x_train = tf.keras.utils.normalize(x_train, axis=1)\nx_test = tf.keras.utils.normalize(x_test, axis=1)\n"
            "x_train = x_train / 255.0\nmodel.fit(x_train, y_train, epochs=5)\nprint(model.evaluate(x_test, y_test))\n")
    assert check_text(HEAD + text, strict=True) == []
