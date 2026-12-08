import ast
from typing import Tuple, Union

from algDiff.abstractSyntaxTree.dualNode import DualNode


class TangentModeDerivative(ast.NodeTransformer):
    """
    Description:
        The derivative is computed essentially using chain rule.
        Each node is transformed is into DualNode which possess
        both the actual(primary) node and its derivative.
        At each BinOp, the chain rule is applied on DualNode.
        This is achieved using pre-order traversal to make
        sure each operand of BinOp gets a DualNode to compute
        derivative.
    Limitation:
        1.  considers only the expression and not the assignment.
            expressions that have nested BinOp only.
            the BinOp is expected to possess only ast.Name or ast.Constant.
        2.  once you transform a single ast node into DualNode then you
            have to transform all parent graph into DualNode as well.
    """

    def __init__(self, *wrt_var: Union[str, Tuple[str]]):
        self.wrt_var = {
            name
            for item in wrt_var
            for name in (item if isinstance(item, tuple) else (item,))
        }

    def visit_Name(self, node: ast.Name) -> DualNode:
        """
        Transform every variable (leaf node in ast) into DualNode
        Args:
            node:       ast.Name
        Returns:
            DualNode:   primalNode: node
                        tangentNode: ast.Name(id=1) if node.id in wrt_arg else ast.Name(id=0)
        """
        if node.id in self.wrt_var:
            tangent = ast.Constant(value=1)
        else:
            tangent = ast.Constant(value=0)
        return DualNode(primalNode=node, tangentNode=tangent)

    def visit_Constant(self, node: ast.Constant) -> DualNode:
        """
        Transform every constant (leaf node in ast) into DualNode
        Args:
            node:       ast.Constant
        Returns:
            DualNode:   primalNode: node
                        tangentNode: ast.Constant(0)
        """
        return DualNode(primalNode=node, tangentNode=ast.Constant(value=0))

    def visit_BinOp(self, node: ast.BinOp) -> DualNode:
        """
        Perform chain rule over tangent node and simple
        binOp on the primal node.
        Args:
            node:
        Returns:
            DualNode:
                    primalNode: node.op(node.left.primal, node.right.primal)
                    tangentNode: chain-rule-op(node.left.tangent, node.right.tangent)
        """
        left = self.visit(node.left)
        right = self.visit(node.right)
        if not isinstance(left, DualNode) or not isinstance(right, DualNode):
            raise NotImplementedError(
                "AST tangent mode currently supports names, constants, and "
                "nested binary addition, subtraction, and multiplication."
            )
        primal = ast.BinOp(
            left=left.primalNode,
            op=node.op,
            right=right.primalNode,
        )
        if isinstance(node.op, ast.Add):
            tangent = ast.BinOp(
                left=left.tangentNode,
                op=ast.Add(),
                right=right.tangentNode,
            )
        elif isinstance(node.op, ast.Sub):
            tangent = ast.BinOp(
                left=left.tangentNode,
                op=ast.Sub(),
                right=right.tangentNode,
            )
        elif isinstance(node.op, ast.Mult):
            left_term = ast.BinOp(
                left=left.tangentNode,
                op=ast.Mult(),
                right=right.primalNode,
            )
            right_term = ast.BinOp(
                left=left.primalNode,
                op=ast.Mult(),
                right=right.tangentNode,
            )
            tangent = ast.BinOp(
                left=left_term,
                op=ast.Add(),
                right=right_term,
            )
        else:
            raise NotImplementedError(
                f"AST tangent mode does not support {type(node.op).__name__}."
            )
        return DualNode(primal, tangent)



if __name__ == "__main__":
    expression = "x * x * y + y"
    root = ast.parse(expression, mode="eval").body
    differentiated = TangentModeDerivative("x").visit(root)
    primal_tree = ast.fix_missing_locations(
        ast.Expression(body=differentiated.primalNode)
    )
    tangent_tree = ast.fix_missing_locations(
        ast.Expression(body=differentiated.tangentNode)
    )
    values = {"x": 2.0, "y": 3.0}
    safe_globals = {"__builtins__": {}}
    primal_value = eval(
        compile(primal_tree, "<primal>", "eval"),
        safe_globals,
        values,
    )
    tangent_value = eval(
        compile(tangent_tree, "<tangent>", "eval"),
        safe_globals,
        values,
    )
    print(f"f({values}) = {primal_value}")
    print(f"df/dx = {tangent_value}")
