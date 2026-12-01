# 机器学习实验一

使用 NumPy 实现感知机、ID3、C4.5 和 CART，并在相同的 MNIST 二分类数据上对照 scikit-learn 的感知机。贷款样本用于核对决策树的划分指标、树结构和预测结果。

## 实验结果

- 手写感知机在 10,000 条 MNIST 测试样本上正确分类 8,172 条，准确率为 **81.72%**。
- scikit-learn 感知机在同一测试集上正确分类 8,225 条，准确率为 **82.25%**。
- 决策树的 **14 项测试全部通过**。ID3 和 C4.5 先判断申请人是否有房，再对无房申请人判断是否有工作。三个模型均正确分类了用于建树的 15 条贷款样本。

[实验报告](experiment_1_report.docx) · [ID3 树图](DT_test/decision_tree_id3.pdf) · [C4.5 树图](DT_test/decision_tree_c45.pdf) · [CART 树图](DT_test/decision_tree_cart.pdf)

## 在 Windows 上复现

在仓库根目录使用 Python 3.11 创建独立环境并安装依赖。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

将课程提供的 `mnist_train.csv` 与 `mnist_test.csv` 放在仓库根目录。CSV 的第一列为数字标签，后 784 列为灰度像素。脚本将 0–4 映射为 `-1`，5–9 映射为 `+1`。

导出树图需要 Graphviz 的 `dot` 程序。可将课程提供的 Windows 便携版解压至 `Graphviz/`，使 `Graphviz/bin/dot.exe` 存在，或安装 Graphviz 并在当前终端的 `PATH` 中提供 `dot`。 [Graphviz 官方下载](https://graphviz.org/download/)

```powershell
.\.venv\Scripts\python.exe perceptron_test.py
.\.venv\Scripts\python.exe perceptron_sklearn.py
.\.venv\Scripts\python.exe -m unittest -v DT_test.test_DT
.\.venv\Scripts\python.exe DT_test/test_DT.py --viz
```

单元测试使用脚本内的贷款数据，决策树 PDF 写入 `DT_test/`。
