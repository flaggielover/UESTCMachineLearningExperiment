"""将训练好的决策树导出为带中文节点和分支标签的 PDF。"""

from pathlib import Path
import subprocess

from graphviz import Digraph


def DT_graphviz(tree, output_path) -> Path:
    """接受已训练模型和输出路径，返回生成的 PDF 路径。"""
    if tree.root is None:
        raise RuntimeError("树尚未训练，请先调用 fit")

    font = "Microsoft YaHei"
    diagram = Digraph(
        name=tree.algorithm,
        graph_attr={"charset": "UTF-8", "pad": "0.16"},
        node_attr={"fontname": font, "style": "filled", "color": "#485866"},
        edge_attr={"fontname": font, "color": "#485866"},
    )

    def add_node(node, node_id):
        if node.is_leaf:
            diagram.node(node_id, f"类别：{node.label}", shape="box", fillcolor="#D9EFE0")
        else:
            diagram.node(node_id, node.feature, shape="ellipse", fillcolor="#D9EBFA")
        for i, (value, child) in enumerate(node.children.items()):
            child_id = f"{node_id}_{i}"
            add_node(child, child_id)
            diagram.edge(node_id, child_id, label=value)

    add_node(tree.root, "root")

    # 优先使用教师提供的 Windows 便携版，也支持 PATH 中的 Graphviz。
    teacher_dot = Path(__file__).resolve().parents[1] / "Graphviz" / "bin" / "dot.exe"
    dot = str(teacher_dot) if teacher_dot.is_file() else "dot"
    result = subprocess.run(
        [dot, "-Tpdf"],
        input=diagram.source.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    output = Path(output_path)
    output.write_bytes(result.stdout)
    return output
