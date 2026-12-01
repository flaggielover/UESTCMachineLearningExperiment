"""用离散属性构造 ID3 和 C4.5 决策树。"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TreeNode:
    """内部节点保存划分属性和分支，叶节点保存类别。"""

    feature: str | None = None
    children: dict[str, "TreeNode"] = field(default_factory=dict)
    label: str | None = None
    default_label: str | None = None

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTree:
    def __init__(self, algorithm: str = "id3"):
        if algorithm not in ("id3", "c45"):
            raise ValueError("algorithm 应为 'id3' 或 'c45'")
        self.algorithm = algorithm
        self.root = None
        self.features = []
        self.feature_values = []

    @staticmethod
    def _entropy(y) -> float:
        """输入一维标签数组，返回以 2 为底的信息熵。"""
        # $$\text{Ent}(D) = -\sum_{k=1}^{|\mathcal{Y}|} p_k \log_2 p_k$$
        # 统计频数。np.unique 只返回已经出现的类别，不会产生零频数。
        _, counts = np.unique(np.asarray(y), return_counts=True)
        if counts.size <= 1:
            return 0.0
        # 计算概率。
        probabilities = counts / counts.sum()
        # 求熵。每个概率都大于零，因此不会计算 log₂(0)。
        return float(-np.sum(probabilities * np.log2(probabilities)))

    @staticmethod
    def _info_gain(X, y, feature: int) -> float:
        """按 X 的指定列计算信息增益，属性选择由调用方负责。"""
        # $$\text{Gain}(D, a) = \text{Ent}(D) - \sum_{v=1}^{V}
        # \frac{|D^v|}{|D|}\,\text{Ent}(D^v)$$
        labels = np.asarray(y)
        split = np.asarray(X)[:, feature]
        if not labels.size:
            return 0.0
        conditional_entropy = 0.0
        for value in np.unique(split):
            subset = labels[split == value]
            conditional_entropy += (subset.size / labels.size) * DecisionTree._entropy(subset)
        return DecisionTree._entropy(labels) - conditional_entropy

    @staticmethod
    def _gain_ratio(X, y, feature: int) -> float:
        """返回按指定列划分的信息增益率。"""
        # $$\text{Gain\_ratio}(D, a) = \frac{\text{Gain}(D, a)}{\text{IV}(a)}, \qquad
        # \text{IV}(a) = -\sum_{v=1}^{V} \frac{|D^v|}{|D|} \log_2 \frac{|D^v|}{|D|}$$
        intrinsic_value = DecisionTree._entropy(np.asarray(X)[:, feature])
        if intrinsic_value == 0.0:
            # 该属性没有把样本分开，因此没有划分价值。
            return 0.0
        return DecisionTree._info_gain(X, y, feature) / intrinsic_value

    @staticmethod
    def _majority_class(y) -> str:
        """返回多数类，供 ID3 和 C4.5 的属性用尽及空分支使用。"""
        classes, counts = np.unique(y, return_counts=True)
        # 并列时选 np.unique 排序后靠前的类，避免结果依赖样本顺序。
        return str(classes[np.argmax(counts)])

    def fit(self, X, y, features):
        """接受非空二维属性矩阵、一维标签和列名，训练并返回自身。"""
        data = np.asarray(X, dtype=str)
        labels = np.asarray(y, dtype=str)
        names = list(features)
        if data.ndim != 2 or labels.ndim != 1 or data.shape[0] != labels.size:
            raise ValueError("X 应为二维矩阵，且行数应等于一维标签 y 的长度")
        if labels.size == 0:
            raise ValueError("训练集不能为空")
        if data.shape[1] != len(names) or len(set(names)) != len(names):
            raise ValueError("属性名应与 X 的列一一对应且不重复")
        # 递归使用列下标，建节点时再找回属性名。
        self.features = names
        # 递归子集可能缺少某个取值，先按首次出现顺序保存整列的取值。
        self.feature_values = [list(dict.fromkeys(data[:, i])) for i in range(data.shape[1])]
        feature_indices = list(range(data.shape[1]))
        build = self._id3 if self.algorithm == "id3" else self._c45
        self.root = build(data, labels, feature_indices)
        return self

    def _id3(self, X: np.ndarray, y: np.ndarray, feature_indices: list[int]) -> TreeNode:
        """按最大信息增益选属性，纯节点、无法划分的节点及空分支停止递归。"""
        return self._build(X, y, feature_indices, self._choose_id3, self._id3)

    def _c45(self, X: np.ndarray, y: np.ndarray, feature_indices: list[int]) -> TreeNode:
        """先按平均信息增益筛选，再按增益率选属性，沿用 ID3 的终止条件。"""
        return self._build(X, y, feature_indices, self._choose_c45, self._c45)

    def _choose_id3(self, X, y, feature_indices):
        gains = {i: self._info_gain(X, y, i) for i in feature_indices}
        best = feature_indices[0]
        for i in feature_indices[1:]:
            # 只有严格更大才替换，增益并列时保留靠前的属性。
            if gains[i] > gains[best]:
                best = i
        return best

    def _choose_c45(self, X, y, feature_indices):
        # 1. 计算各属性的信息增益。常量属性的信息增益为零。
        gains = {i: self._info_gain(X, y, i) for i in feature_indices}
        # 2. 计算增益率。_gain_ratio 已处理常量属性的零分母。
        gain_ratios = {i: self._gain_ratio(X, y, i) for i in feature_indices}
        # 3. 增益率容易偏向取值少的属性，先排除实际增益偏低的属性。
        # 最大增益不小于平均值，因此候选集非空。
        avg_gain = float(np.mean(list(gains.values())))
        candidates = [i for i in feature_indices if gains[i] >= avg_gain - 1e-12]
        # 4. 取增益率最大者，并列时保留靠前的属性。
        best = candidates[0]
        for i in candidates[1:]:
            if gain_ratios[i] > gain_ratios[best]:
                best = i
        return best

    def _build(self, X, y, feature_indices, choose, recurse):
        # 终止条件 ①：当前子集只含一个类别。
        if np.all(y == y[0]):
            return TreeNode(label=str(y[0]))

        majority = self._majority_class(y)
        # 终止条件 ②：属性已用完，或各列在当前子集中均为常量。
        if all(np.all(X[:, i] == X[0, i]) for i in feature_indices):
            return TreeNode(label=majority)

        best = choose(X, y, feature_indices)
        node = TreeNode(feature=self.features[best], default_label=majority)
        # 新建列表，避免原地操作影响兄弟分支。
        remaining = [i for i in feature_indices if i != best]
        for value in self.feature_values[best]:
            mask = X[:, best] == value
            # 终止条件 ③：空分支采用当前父节点的多数类。
            if np.any(mask):
                child = recurse(X[mask], y[mask], remaining)
            else:
                child = TreeNode(label=majority)
            node.children[str(value)] = child
        return node

    def predict(self, X) -> np.ndarray:
        """返回各行的类别，遇到训练时从未出现的取值时使用当前节点多数类。"""
        if self.root is None:
            raise RuntimeError("树尚未训练，请先调用 fit")
        data = np.asarray(X, dtype=str)
        if data.ndim != 2 or data.shape[1] != len(self.features):
            raise ValueError("预测数据的列应与训练数据一致")
        columns = {feature: i for i, feature in enumerate(self.features)}
        predictions = []
        for row in data:
            node = self.root
            while not node.is_leaf:
                value = row[columns[node.feature]]
                if value not in node.children:
                    break
                node = node.children[value]
            predictions.append(node.label if node.is_leaf else node.default_label)
        return np.asarray(predictions, dtype=str)

    def to_dict(self, node=None):
        """叶节点返回类别，内部节点返回 {属性名: {取值: 子树}}。

        贷款数据示例：{"有自己的房子": {"否": {"有工作": {"否": "否", "是": "是"}},
                                     "是": "是"}}。
        """
        # 只有未传节点才从根开始，避免把其他假值误当成根节点请求。
        if node is None:
            node = self.root
        if node is None:
            raise RuntimeError("树尚未训练，请先调用 fit")
        if node.is_leaf:
            return node.label
        branches = {}
        for value, child in node.children.items():
            branches[value] = self.to_dict(child)
        return {node.feature: branches}

    def tree_to_text(self) -> str:
        """返回保留训练集分支顺序的多行文本。"""
        tree = self.to_dict()
        lines = [f"决策树（{self.algorithm}）"]

        def _walk(subtree, prefix):
            for feature, branches in subtree.items():
                for i, (value, child) in enumerate(branches.items()):
                    last = i == len(branches) - 1
                    connector = "└── " if last else "├── "
                    line = f"{prefix}{connector}{feature} = {value}"
                    if isinstance(child, str):
                        lines.append(f"{line} → 类别: {child}")
                    else:
                        lines.append(line)
                        # 竖线表示下面仍有兄弟分支，最后一个分支下不画竖线。
                        _walk(child, prefix + ("    " if last else "│   "))

        if isinstance(tree, str):
            lines.append(f"类别: {tree}")
        else:
            _walk(tree, "")
        return "\n".join(lines)

    def print_tree(self) -> None:
        print(self.tree_to_text())
