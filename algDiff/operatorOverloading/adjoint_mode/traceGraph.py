
from typing import Sequence
from collections import deque, defaultdict
import numpy as np
from algDiff.operatorOverloading.adjoint_mode.graphNode import (
    GraphNode,
)
from algDiff.operatorOverloading.adjoint_mode.opsReverseMode import (
    Adjoint,
)

"""
NB: nodes in computational graph traced through
    breadth-first-search (BFS) algorithm which is performed 
    with the help of data structured called queue.
    queue uses the concept of first-in-first-out (FIFO) and
    fulfills the requirement of otherwise recursion. 
    with queue.append we are inserting at the end of queue
    and with queue.popleft we are removing from the start 
    of queue, thus each layer of graph is visited completely
    first before moving to next layer (or set of operations).  
"""


def trace_adjoints(endNode: GraphNode) -> defaultdict:
    """
    Trace a scalar-valued result backward through its graph.

    The graph is visited in reverse topological order so adjoints from all
    downstream uses are accumulated before a shared node is processed.
    """
    ordered = []
    seen = set()

    def visit(node):
        if node is None or id(node) in seen:
            return
        seen.add(id(node))
        visit(node.leftOperand)
        visit(node.rightOperand)
        ordered.append(node)

    visit(endNode)
    for node in ordered:
        node.adjoint = np.zeros_like(node.value, dtype=float)
    endNode.adjoint = np.ones_like(endNode.value, dtype=float)

    adjoint_ops = Adjoint()
    adjoints = defaultdict(None)
    for node in reversed(ordered):
        if node.opName is None:
            if not node.nodeName.startswith("const"):
                adjoints[node.nodeName] = node.adjoint
            continue

        operation = getattr(adjoint_ops, node.opName, None)
        if operation is None:
            raise NotImplementedError(
                f"No reverse-mode rule for operation '{node.opName}'."
            )
        left_adjoint, right_adjoint = operation(node)
        for operand, contribution in (
            (node.leftOperand, left_adjoint),
            (node.rightOperand, right_adjoint),
        ):
            if operand is not None and contribution is not None:
                operand.adjoint = operand.adjoint + contribution
    return adjoints


def trace_nodes(endNode: GraphNode) -> Sequence[str]:
    # using breadth-first-traversal
    nodes = list()
    queue = deque([endNode])
    while queue:
        node = queue.popleft()
        print("-" * 35)
        print("Current node: ", node)
        print("GraphNode value: ", node.value)
        print("Right operand: ", node.rightOperand)
        print("Left operand: ", node.leftOperand)
        print("-" * 35)
        nodes.append(node.nodeName)
        if node.rightOperand is not None:
            queue.append(node.rightOperand)
        if node.leftOperand is not None:
            queue.append(node.leftOperand)
    return nodes


if __name__ == "__main__":
    # import numpy as np
    # x = np.random.randint(0, 10, (2, 3))
    x1 = GraphNode(2.0, 'x1')
    x2 = GraphNode(4.0, 'x2')
    x3 = GraphNode(4.0, 'x3')
    node = (4*x1 - x2*x3) * (x1*x2 + x3) # forward-pass
    print("f: " , node.value)
    print("f': ", trace_adjoints(node)) # reverse-pass / adjoint-mode
