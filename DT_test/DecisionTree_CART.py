"""思考题 2：用基尼不纯度构造离散属性的 CART 二叉分类树。"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

if __package__:
    from .DecisionTree_entropy import DecisionTree, TreeNode
else:
    from DecisionTree_entropy import DecisionTree, TreeNode


@dataclass
class CARTNode(TreeNode):
    """内部节点按指定列的值是否属于 left_values 分成两支。"""

    feature_index: int | None = None
    left_values: tuple[str, ...] = ()


class DecisionTreeCART:
    algorithm = "cart"

    def __init__(self):
        self.root = None
        self.features = []

    @staticmethod
    def _gini(y) -> float:
        """计算基尼不纯度 Gini(D) = 1 - Σ p_k²。"""
        _, counts = np.unique(y, return_counts=True)
        if not counts.size:
            return 0.0
        frequencies = counts / counts.sum()
        return float(1.0 - np.sum(frequencies**2))

    def fit(self, X, y, features):
        """用离散属性训练 CART 分类树。"""
        data = np.asarray(X, dtype=str)
        labels = np.asarray(y, dtype=str)
        names = list(features)
        if data.ndim != 2 or labels.ndim != 1 or data.shape[0] != labels.size:
            raise ValueError("X 应为二维矩阵，且行数应等于一维标签 y 的长度")
        if labels.size == 0:
            raise ValueError("训练集不能为空")
        if data.shape[1] != len(names) or len(set(names)) != len(names):
            raise ValueError("属性名应与 X 的列一一对应且不重复")
        self.features = names
        self.root = self._build(data, labels)
        return self

    def _best_split(self, X, y, parent_gini: float):
        best = None
        best_gini = parent_gini
        for feature in range(X.shape[1]):
            column = X[:, feature]
            values = tuple(dict.fromkeys(column))
            # 固定首个取值属于左组，避免把一个划分及其补集重复评分。
            for size in range(len(values) - 1):
                for group in combinations(values[1:], size):
                    left_values = (values[0], *group)
                    left = np.isin(column, left_values)
                    # 两个子集的基尼值按各自样本数加权。
                    left_weight = np.count_nonzero(left) / y.size
                    impurity = left_weight * self._gini(y[left])
                    impurity += (1.0 - left_weight) * self._gini(y[~left])
                    # 只采用能降低不纯度的划分，并列时保留先找到的划分。
                    if impurity < best_gini - 1e-12:
                        best_gini = impurity
                        best = feature, left_values, left
        return best

    def _build(self, X, y) -> CARTNode:
        majority = DecisionTree._majority_class(y)
        if np.all(y == y[0]):
            return CARTNode(label=majority)
        split = self._best_split(X, y, self._gini(y))
        if split is None:
            return CARTNode(label=majority)

        feature, left_values, left = split
        name = self.features[feature]
        if len(left_values) == 1:
            question = f"{name} = {left_values[0]}？"
        else:
            question = f"{name} ∈ {{{', '.join(left_values)}}}？"
        node = CARTNode(feature=question, feature_index=feature, left_values=left_values)
        # 同一属性仍可在后续节点用于二分，每个非空子集均小于当前数据集。
        node.children["是"] = self._build(X[left], y[left])
        node.children["否"] = self._build(X[~left], y[~left])
        return node

    def predict(self, X) -> np.ndarray:
        """按每个二分条件逐层遍历，返回预测类别。"""
        if self.root is None:
            raise RuntimeError("树尚未训练，请先调用 fit")
        data = np.asarray(X, dtype=str)
        if data.ndim != 2 or data.shape[1] != len(self.features):
            raise ValueError("预测数据的列应与训练数据一致")
        predictions = []
        for row in data:
            node = self.root
            while not node.is_leaf:
                branch = "是" if row[node.feature_index] in node.left_values else "否"
                node = node.children[branch]
            predictions.append(node.label)
        return np.asarray(predictions, dtype=str)
