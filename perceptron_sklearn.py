"""思考题 1：在相同的 MNIST 二分类数据上运行 sklearn 感知机。"""

from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.metrics import confusion_matrix

from perceptron_test import loadData


if __name__ == "__main__":
    start = perf_counter()
    data_dir = Path(__file__).resolve().parent
    train_x, train_y = loadData(data_dir / "mnist_train.csv", "training")
    test_x, test_y = loadData(data_dir / "mnist_test.csv", "test")

    # 沿用手写版的轮数和学习率，固定种子并使用库的打乱策略。
    model = Perceptron(max_iter=30, tol=None, eta0=0.0001, random_state=42)
    train_start = perf_counter()
    model.fit(train_x, train_y)
    train_seconds = perf_counter() - train_start
    predicted = model.predict(test_x)

    correct = int(np.count_nonzero(predicted == test_y))
    print(f"Epochs: {model.n_iter_}, eta={model.eta0:g}, shuffle={model.shuffle}, seed=42")
    print(f"Test accuracy: {correct / len(test_y):.4%} ({correct:,}/{len(test_y):,})")
    print("Confusion matrix (true rows, predicted columns, label order: -1, +1):")
    print(confusion_matrix(test_y, predicted, labels=[-1, 1]))
    print(f"Training time: {train_seconds:.2f} s")
    print(f"Total time: {perf_counter() - start:.2f} s")
