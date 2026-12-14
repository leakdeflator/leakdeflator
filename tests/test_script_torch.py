"""PyTorch: datasets and loaders have a part, backward() trains, a comparison with the labels scores."""
from leakdeflator.script import check_text

HEAD = '''import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split
from torchvision import datasets, transforms


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(10, 2)

    def forward(self, x):
        return self.layer(x)


model = Net().to("cpu")
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
'''
MNIST = ('train_data = datasets.MNIST(root="data", train=True, download=True)\n'
         'test_data = datasets.MNIST(root="data", train=False, download=True)\n'
         "train_loader = DataLoader(train_data, batch_size=64, shuffle=True)\n"
         "test_loader = DataLoader(test_data, batch_size=64)\n")
TRAIN = ("    for images, labels in train_loader:\n        optimizer.zero_grad()\n        outputs = model(images)\n"
         "        loss = criterion(outputs, labels)\n        loss.backward()\n        optimizer.step()\n")
TEST = ("    correct = 0\n    total = 0\n    with torch.no_grad():\n        for images, labels in test_loader:\n"
        "            outputs = model(images)\n            _, predicted = torch.max(outputs, 1)\n"
        "            total += labels.size(0)\n            correct += (predicted == labels).sum().item()\n"
        "    accuracy = 100 * correct / total\n")


def dedent(block: str) -> str:
    return "\n".join(line[4:] for line in block.splitlines()) + "\n"


def levels(text: str, rule: str) -> list:
    return sorted({f.level for f in check_text(HEAD + text, strict=True) if f.rule == rule})


def rules(text: str, level: str = "found") -> set:
    return {f.rule for f in check_text(HEAD + text, strict=True) if f.level == level}


# ---- trained, then tested once: nothing to report

def test_train_then_test_once_is_clean():
    text = MNIST + "for epoch in range(5):\n" + TRAIN + dedent(TEST) + "print(accuracy)\n"
    assert check_text(HEAD + text, strict=True) == []


def test_folders_named_for_their_part_are_clean():
    text = ('train_data = torchvision.datasets.ImageFolder(root="./custom_data/train_data")\n'
            "data_loader = DataLoader(dataset=train_data, batch_size=8, shuffle=True)\n"
            "for epoch in range(5):\n    for num, data in enumerate(data_loader):\n        imgs, labels = data\n"
            "        out = model(imgs)\n        loss = F.cross_entropy(out, labels)\n        loss.backward()\n        optimizer.step()\n"
            'test_data = torchvision.datasets.ImageFolder(root="./custom_data/test_data")\n'
            "test_set = DataLoader(dataset=test_data, batch_size=len(test_data))\n"
            "with torch.no_grad():\n    for num, data in enumerate(test_set):\n        imgs, label = data\n"
            "        prediction = model(imgs)\n        correct_prediction = torch.argmax(prediction, 1) == label\n"
            "        accuracy = correct_prediction.float().mean()\n        print('Accuracy:', accuracy.item())\n")
    assert check_text(HEAD + text, strict=True) == []


def test_a_validation_part_watched_every_epoch_and_the_test_part_once_is_clean():
    text = ('full = datasets.MNIST(root="data", train=True)\ntest_data = datasets.MNIST(root="data", train=False)\n'
            "train_data, val_data = random_split(full, [50000, 10000])\n"
            "train_loader = DataLoader(train_data)\nval_loader = DataLoader(val_data)\ntest_loader = DataLoader(test_data)\n"
            "best = 0\nfor epoch in range(5):\n" + TRAIN + TEST.replace("test_loader", "val_loader")
            + "    if accuracy > best:\n        best = accuracy\n        torch.save(model.state_dict(), 'best.pt')\n"
            + dedent(TEST) + "print(accuracy)\n")
    assert rules(text) == set() and rules(text, "possible") == set()


# ---- the test part inside the epoch loop

def test_the_test_loader_scored_every_epoch_is_possible():
    text = MNIST + "history = []\nfor epoch in range(5):\n" + TRAIN + TEST + "    history.append(accuracy)\n    print(epoch, accuracy)\n"
    assert levels(text, "S11") == ["possible"]


def test_keeping_the_best_epoch_by_test_accuracy_is_found():
    text = MNIST + ("best_acc = 0.0\nfor epoch in range(5):\n" + TRAIN + TEST
                    + "    if accuracy > best_acc:\n        best_acc = accuracy\n"
                      "        torch.save(model.state_dict(), 'best.pth')\nprint('Best accuracy:', best_acc)\n")
    assert levels(text, "S11") == ["found"]


def test_the_best_so_far_taken_with_max_is_found():
    text = MNIST + "best_acc = 0.0\nfor epoch in range(5):\n" + TRAIN + TEST + "    best_acc = max(best_acc, accuracy)\n"
    assert levels(text, "S11") == ["found"]


def test_a_scheduler_stepped_on_the_test_loss_is_found():
    step = ("    test_loss = 0\n    with torch.no_grad():\n        for images, labels in test_loader:\n"
            "            test_loss += criterion(model(images), labels).item()\n    scheduler.step(test_loss)\n")
    text = MNIST + ("scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)\nfor epoch in range(5):\n" + TRAIN + step)
    assert levels(text, "S11") == ["found"]


def test_training_and_testing_in_helpers_called_every_epoch():
    text = MNIST + ("def train(model, loader):\n    model.train()\n    for images, labels in loader:\n"
                    "        loss = criterion(model(images), labels)\n        loss.backward()\n        optimizer.step()\n"
                    "def test(model, loader):\n    model.eval()\n    correct = 0\n    for images, labels in loader:\n"
                    "        correct += (model(images).argmax(dim=1) == labels).sum().item()\n"
                    "    return correct / len(loader.dataset)\n"
                    "for epoch in range(10):\n    train(model, train_loader)\n    acc = test(model, test_loader)\n    print(acc)\n")
    assert levels(text, "S11") == ["possible"]


# ---- trained on the test part, scored on the training part

def test_training_on_the_test_loader_is_found():
    text = MNIST + "for epoch in range(5):\n" + TRAIN.replace("train_loader", "test_loader") + dedent(TEST)
    assert "S9" in rules(text)


def test_only_scored_on_the_loader_it_was_trained_on():
    text = MNIST + "for epoch in range(5):\n" + TRAIN + dedent(TEST.replace("test_loader", "train_loader")) + "print(accuracy)\n"
    assert "S9" in rules(text)


def test_printing_the_training_loss_is_not_a_score():
    text = MNIST + ("for epoch in range(5):\n    running = 0.0\n" + TRAIN + "        running += loss.item()\n    print(running)\n")
    assert check_text(HEAD + text, strict=True) == []


# ---- tables on their way into tensors

TABLE = 'df = pd.read_csv("data.csv")\nX = df.drop(columns=["y"]).values\ny = df["y"].values\n'
TENSORS = ("train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train))\n"
           "test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test))\n"
           "train_loader = DataLoader(train_ds, batch_size=32)\ntest_loader = DataLoader(test_ds, batch_size=32)\n")
SPLIT = "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)\n"


def test_a_scaler_fitted_before_the_split_is_found_on_the_way_to_tensors():
    text = TABLE + "X = StandardScaler().fit_transform(X)\n" + SPLIT + TENSORS + "for epoch in range(5):\n" + TRAIN + dedent(TEST)
    assert "S1" in rules(text)


def test_a_scaler_fitted_on_the_training_rows_is_clean():
    text = TABLE + SPLIT + ("scaler = StandardScaler().fit(X_train)\nX_train = scaler.transform(X_train)\n"
                            "X_test = scaler.transform(X_test)\n") + TENSORS + "for epoch in range(5):\n" + TRAIN + dedent(TEST)
    assert check_text(HEAD + text, strict=True) == []


def test_a_dataset_class_of_the_script_keeps_the_part_of_what_it_is_given():
    text = TABLE + SPLIT + ("class Rows(Dataset):\n    def __init__(self, X, y):\n        self.X = torch.tensor(X)\n        self.y = torch.tensor(y)\n"
                            "    def __len__(self):\n        return len(self.X)\n    def __getitem__(self, i):\n        return self.X[i], self.y[i]\n"
                            "train_loader = DataLoader(Rows(X_train, y_train), batch_size=32)\n"
                            "test_loader = DataLoader(Rows(X_test, y_test), batch_size=32)\n"
                            "for epoch in range(5):\n" + TRAIN + TEST + "    print(accuracy)\n")
    assert levels(text, "S11") == ["possible"]


def test_a_random_split_gives_two_parts():
    text = ('everything = torchvision.datasets.ImageFolder("images")\n'
            "train_data, test_data = torch.utils.data.random_split(everything, (800, 200))\n"
            "train_loader = DataLoader(train_data)\ntest_loader = DataLoader(test_data)\n"
            "for epoch in range(5):\n" + TRAIN + dedent(TEST) + "print(accuracy)\n")
    assert check_text(HEAD + text, strict=True) == []
    assert "S9" in rules(text.replace("for images, labels in train_loader", "for images, labels in test_loader", 1))


# ---- parts that come out of one file by their key, helpers that live in another file, classes on library classes

def test_arrays_taken_from_one_file_by_key_have_the_part_their_key_says():
    text = ('data = np.load("digits.npz")\nx_train = data["x_train"]\ny_train = data["y_train"]\n'
            'x_test = data["x_test"]\ny_test = data["y_test"]\n'
            "class Rows(Dataset):\n    def __init__(self, image, label):\n        self.image = image\n        self.label = label\n"
            "train_loader = DataLoader(Rows(x_train, y_train), batch_size=32)\n"
            "test_loader = DataLoader(Rows(x_test, y_test), batch_size=32)\n"
            "for epoch in range(5):\n" + TRAIN + TEST + "    print(accuracy)\n")
    assert levels(text, "S11") == ["possible"]
    once = text.replace(TEST + "    print(accuracy)\n", dedent(TEST) + "print(accuracy)\n")
    assert check_text(HEAD + once, strict=True) == []


def test_a_column_called_like_a_part_is_still_a_column():
    text = ('df = pd.read_csv("exams.csv")\nX = df[["hours"]]\ny = df["test_score"]\n'
            "X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)\n"
            "from sklearn.linear_model import LinearRegression\n"
            "reg = LinearRegression().fit(X_train, y_train)\nprint(reg.score(X_test, y_test))\n")
    assert check_text(HEAD + text, strict=True) == []


def test_a_helper_from_another_file_given_the_test_loader_and_the_best_kept():
    text = ('from utils import train_val\n' + MNIST + "best_acc = 0.0\nfor epoch in range(1, 11):\n"
            "    train_loss, train_acc = train_val(model, train_loader, optimizer)\n"
            "    test_loss, test_acc = train_val(model, test_loader, None)\n"
            "    if test_acc > best_acc:\n        best_acc = test_acc\nprint('Best accuracy:', best_acc)\n")
    assert levels(text, "S11") == ["found"]


def test_the_same_helper_with_a_validation_loader_is_clean():
    text = ('from utils import train_val\nfull = datasets.MNIST(root="data", train=True)\n'
            "train_data, val_data = random_split(full, [50000, 10000])\n"
            "train_loader = DataLoader(train_data)\nval_loader = DataLoader(val_data)\n"
            "best_acc = 0.0\nfor epoch in range(1, 11):\n"
            "    train_val(model, train_loader, optimizer)\n    val_loss, val_acc = train_val(model, val_loader, None)\n"
            "    if val_acc > best_acc:\n        best_acc = val_acc\n")
    assert levels(text, "S11") == []


def test_a_dataset_class_built_on_a_library_dataset():
    text = ("from torchvision.datasets import CIFAR10\n"
            "class Pairs(CIFAR10):\n    def __getitem__(self, index):\n        return self.data[index], self.targets[index]\n"
            'train_loader = DataLoader(Pairs(root="data", train=True))\ntest_loader = DataLoader(Pairs(root="data", train=False))\n'
            "for epoch in range(5):\n" + TRAIN + TEST + "    print(accuracy)\n")
    assert levels(text, "S11") == ["possible"]
