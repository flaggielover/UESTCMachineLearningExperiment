from pathlib import Path
from time import perf_counter

import numpy as np


def loadData(fileName, type=None):
    """读取 MNIST CSV，返回归一化的像素矩阵和 ±1 标签。"""
    samples = np.loadtxt(fileName, delimiter=",", dtype=np.float64, ndmin=2)
    labels = np.where(samples[:, 0] >= 5, 1, -1)
    pixels = samples[:, 1:]
    pixels /= 255.0
    print(f"Loaded {len(labels):,} {type or 'MNIST'} samples, {pixels.shape[1]} features.")
    return pixels, labels


def perceptron_train(dataArray, labelArray, iter=50):
    """顺序遍历训练样本，返回感知机的权重和偏置。"""
    data = np.asarray(dataArray, dtype=np.float64)
    labels = np.asarray(labelArray, dtype=np.float64)
    if data.ndim != 2 or labels.shape != (len(data),) or not len(data):
        raise ValueError("训练数据应为非空二维矩阵，且每行对应一个标签")
    w = np.zeros(data.shape[1], dtype=np.float64)
    b = 0.0
    eta = 0.0001
    print(f"Training for {iter} epochs with eta={eta:g}.")
    for epoch in range(1, iter + 1):
        mistakes = 0
        for x, y in zip(data, labels):
            # 误分点和落在分界面上的点都触发更新。
            if y * (np.dot(w, x) + b) <= 0:
                step = eta * y
                w += step * x
                b += step
                mistakes += 1
        print(f"Epoch {epoch:2d}/{iter}: {mistakes:5d} updates")
    return w, b


def model_test(testDataArray, labelArray, w, b):
    """测试集准确率等于有符号间隔严格大于零的比例。"""
    data = np.asarray(testDataArray, dtype=np.float64)
    labels = np.asarray(labelArray)
    if data.ndim != 2 or labels.shape != (len(data),) or not len(data):
        raise ValueError("测试数据应为非空二维矩阵，且每行对应一个标签")
    margins = labels * (data @ w + b)
    return float(np.mean(margins > 0))


if __name__ == "__main__":
    start = perf_counter()
    data_dir = Path(__file__).resolve().parent
    train_x, train_y = loadData(data_dir / "mnist_train.csv", "training")
    test_x, test_y = loadData(data_dir / "mnist_test.csv", "test")
    train_start = perf_counter()
    weights, bias = perceptron_train(train_x, train_y, iter=30)
    train_seconds = perf_counter() - train_start
    accuracy = model_test(test_x, test_y, weights, bias)
    print(f"Test accuracy: {accuracy:.4%} ({round(accuracy * len(test_y)):,}/{len(test_y):,})")
    print(f"Training time: {train_seconds:.2f} s")
    print(f"Total time: {perf_counter() - start:.2f} s")
