import sys
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from .DecisionTree_CART import DecisionTreeCART
    from .DecisionTree_entropy import DecisionTree
else:
    from DecisionTree_CART import DecisionTreeCART
    from DecisionTree_entropy import DecisionTree

features = ["年龄", "有工作", "有自己的房子", "信贷情况"]
X_train = np.array([
    ["青年", "否", "否", "一般"],
    ["青年", "否", "否", "好"],
    ["青年", "是", "否", "好"],
    ["青年", "是", "是", "一般"],
    ["青年", "否", "否", "一般"],
    ["中年", "否", "否", "一般"],
    ["中年", "否", "否", "好"],
    ["中年", "是", "是", "好"],
    ["中年", "否", "是", "非常好"],
    ["中年", "否", "是", "非常好"],
    ["老年", "否", "是", "非常好"],
    ["老年", "否", "是", "好"],
    ["老年", "是", "否", "好"],
    ["老年", "是", "否", "非常好"],
    ["老年", "否", "否", "一般"]
])
y_train = np.array(["否", "否", "是", "是", "否", "否", "否", "是", "是",
                    "是", "是", "是", "是", "是", "否"])

EXPECTED_ID3 = """决策树（id3）
├── 有自己的房子 = 否
│   ├── 有工作 = 否 → 类别: 否
│   └── 有工作 = 是 → 类别: 是
└── 有自己的房子 = 是 → 类别: 是"""


class TestMetrics(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(DecisionTree._entropy(y_train), 0.971, places=3)
        self.assertEqual(DecisionTree._entropy([]), 0.0)
        self.assertEqual(DecisionTree._entropy([1, 1]), 0.0)

    def test_info_gain(self):
        for feature, expected in enumerate((0.083, 0.324, 0.420, 0.363)):
            with self.subTest(feature=features[feature]):
                self.assertAlmostEqual(
                    DecisionTree._info_gain(X_train, y_train, feature), expected, places=3
                )

    def test_gain_ratio(self):
        for feature, expected in enumerate((0.052, 0.352, 0.433, 0.232)):
            with self.subTest(feature=features[feature]):
                self.assertAlmostEqual(
                    DecisionTree._gain_ratio(X_train, y_train, feature), expected, places=3
                )
        self.assertEqual(DecisionTree._gain_ratio([[1], [1]], [0, 1], 0), 0.0)


class TestID3(unittest.TestCase):
    def test_id3_prediction(self):
        tree = DecisionTree("id3").fit(X_train, y_train, features)
        np.testing.assert_array_equal(tree.predict(X_train), y_train)
        samples = [
            ["青年", "否", "是", "一般"],
            ["中年", "是", "否", "一般"],
            ["老年", "否", "否", "好"],
        ]
        np.testing.assert_array_equal(tree.predict(samples), ["是", "是", "否"])

    def test_id3_text(self):
        tree = DecisionTree("id3").fit(X_train, y_train, features)
        self.assertEqual(tree.tree_to_text(), EXPECTED_ID3)

    def test_id3_empty_and_unknown_branches(self):
        data = [["左", "a"], ["左", "a"], ["左", "b"]]
        data += [["右", "a"]] * 4 + [["右", "b"], ["右", "c"], ["右", "c"]]
        labels = ["否", "否"] + ["是"] * 8
        tree = DecisionTree("id3").fit(data, labels, ["分组", "取值"])
        left = tree.root.children["左"]
        self.assertEqual(list(left.children), ["a", "b", "c"])
        self.assertEqual(left.children["c"].label, "否")
        np.testing.assert_array_equal(tree.predict([["左", "新"], ["未知", "a"]]), ["否", "是"])

    def test_id3_stopping_rules(self):
        self.assertEqual(
            DecisionTree("id3").fit([[1], [2]], ["是", "是"], ["标记"]).to_dict(), "是"
        )
        self.assertEqual(
            DecisionTree("id3").fit([[1], [1]], ["是", "否"], ["标记"]).to_dict(), "否"
        )
        self.assertEqual(
            DecisionTree("id3").fit([[], []], ["是", "否"], []).to_dict(), "否"
        )


class TestC45(unittest.TestCase):
    def test_c45_prediction(self):
        tree = DecisionTree("c45").fit(X_train, y_train, features)
        np.testing.assert_array_equal(tree.predict(X_train), y_train)
        samples = [
            ["青年", "否", "是", "一般"],
            ["中年", "是", "否", "一般"],
            ["老年", "否", "否", "好"],
        ]
        np.testing.assert_array_equal(tree.predict(samples), ["是", "是", "否"])

    def test_c45_text(self):
        tree = DecisionTree("c45").fit(X_train, y_train, features)
        self.assertEqual(tree.tree_to_text(), EXPECTED_ID3.replace("（id3）", "（c45）", 1))

    def test_c45_filters_below_average_gain(self):
        rare = ["罕见"] + ["常见"] * 19
        balanced = ["甲"] * 7 + ["乙"] * 3 + ["甲"] * 3 + ["乙"] * 7
        data = np.column_stack((rare, balanced))
        labels = ["是"] * 10 + ["否"] * 10
        self.assertGreater(
            DecisionTree._gain_ratio(data, labels, 0), DecisionTree._gain_ratio(data, labels, 1)
        )
        self.assertLess(
            DecisionTree._info_gain(data, labels, 0), DecisionTree._info_gain(data, labels, 1)
        )
        tree = DecisionTree("c45").fit(data, labels, ["稀有属性", "均衡属性"])
        self.assertEqual(tree.root.feature, "均衡属性")


class TestCART(unittest.TestCase):
    def test_gini(self):
        self.assertAlmostEqual(DecisionTreeCART._gini(y_train), 0.48)
        self.assertEqual(DecisionTreeCART._gini(["是", "是"]), 0.0)

    def test_cart_loan_prediction(self):
        tree = DecisionTreeCART().fit(X_train, y_train, features)
        self.assertEqual(tree.root.feature, "有自己的房子 = 否？")
        self.assertEqual(set(tree.root.children), {"是", "否"})
        np.testing.assert_array_equal(tree.predict(X_train), y_train)
        samples = [
            ["青年", "否", "是", "一般"],
            ["中年", "是", "否", "一般"],
            ["老年", "否", "否", "好"],
        ]
        np.testing.assert_array_equal(tree.predict(samples), ["是", "是", "否"])

    def test_cart_can_group_categories_on_both_sides(self):
        data = [["a"], ["b"], ["c"], ["d"]]
        labels = ["是", "否", "是", "否"]
        tree = DecisionTreeCART().fit(data, labels, ["取值"])
        self.assertEqual(tree.root.left_values, ("a", "c"))
        self.assertTrue(all(child.is_leaf for child in tree.root.children.values()))
        np.testing.assert_array_equal(tree.predict(data), labels)

    def test_cart_stops_without_impurity_reduction(self):
        data = [["a"], ["a"], ["b"], ["b"]]
        labels = ["否", "是", "否", "是"]
        tree = DecisionTreeCART().fit(data, labels, ["取值"])
        self.assertTrue(tree.root.is_leaf)
        self.assertEqual(tree.root.label, "否")


def viz_tree():
    if __package__:
        from .DT_graphviz import DT_graphviz
    else:
        from DT_graphviz import DT_graphviz

    output_dir = Path(__file__).resolve().parent
    trees = (DecisionTree("id3"), DecisionTree("c45"), DecisionTreeCART())
    for tree in trees:
        tree.fit(X_train, y_train, features)
        if isinstance(tree, DecisionTree):
            tree.print_tree()
        output = DT_graphviz(tree, output_dir / f"decision_tree_{tree.algorithm}.pdf")
        print(f"PDF exported: {output.name}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--viz"]:
        viz_tree()
    else:
        unittest.main()
