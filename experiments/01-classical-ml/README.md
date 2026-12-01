# Experiment 01 · Classical Machine Learning

[All experiments](../../)

## Perceptron on MNIST

Each 28 × 28 image is flattened to 784 features and scaled to the range 0–1. The models predict whether the digit belongs to 0–4 or 5–9. Both use the same 60,000 training images and 10,000 test images, with 30 passes over the training data.

| Model | Correct test predictions | Test accuracy |
| --- | ---: | ---: |
| NumPy perceptron | 8,172 / 10,000 | **81.72%** |
| scikit-learn perceptron | 8,225 / 10,000 | **82.25%** |

The NumPy model visits samples in file order. The scikit-learn baseline shuffles each epoch with a fixed seed of 42 and classified 53 more test examples correctly in this run.

[NumPy implementation](../../perceptron_test.py) · [scikit-learn baseline](../../perceptron_sklearn.py)

## Decision trees for loan approval

ID3 selects splits by information gain. C4.5 compares gain ratios after filtering on information gain. CART evaluates binary splits using Gini impurity. The three implementations agree on the illustrated rule and classify all 15 examples used to build the trees. This measures training fit on a small teaching dataset.

![English rendering of the shared decision rule](assets/loan-decision-tree.png)

The **14 passing tests** cover split metrics, tree structure, predictions, unseen branches, and the C4.5 attribute filter.

[ID3 and C4.5](../../DT_test/DecisionTree_entropy.py) · [CART](../../DT_test/DecisionTree_CART.py) · [Tests](../../DT_test/test_DT.py)

## Reproduce the experiment

From the repository root on Windows, create a Python 3.11 environment and install the pinned dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the course-provided `mnist_train.csv` and `mnist_test.csv` in the repository root. Each CSV row begins with the digit label followed by 784 pixel values.

```powershell
.\.venv\Scripts\python.exe perceptron_test.py
.\.venv\Scripts\python.exe perceptron_sklearn.py
.\.venv\Scripts\python.exe -m unittest -v DT_test.test_DT
```

To regenerate the tree PDFs, place the portable Graphviz build at `Graphviz/bin/dot.exe` or ensure `dot` is available on `PATH`. [Graphviz downloads](https://graphviz.org/download/)

```powershell
.\.venv\Scripts\python.exe DT_test/test_DT.py --viz
```
