"""Local reverse-mode derivative rules for graph operations."""

import numpy as np

from algDiff.operatorOverloading.adjoint_mode.graphNode import (
    GraphNode,
)


def _expand_upstream(node: GraphNode) -> np.ndarray:
    """Broadcast a reduction's upstream adjoint back to its input shape."""
    input_shape = node.leftOperand.shape
    upstream = np.asarray(node.adjoint)
    axis = node.axis
    keep_dims = getattr(node, "keep_dims", False)

    if axis is None:
        return np.broadcast_to(upstream, input_shape)

    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    axes = tuple(sorted(item % len(input_shape) for item in axes))
    if not keep_dims:
        for item in axes:
            upstream = np.expand_dims(upstream, axis=item)
    return np.broadcast_to(upstream, input_shape)


def _unbroadcast(gradient, target) -> np.ndarray:
    """Sum broadcast dimensions so a local gradient matches its operand."""
    gradient = np.asarray(gradient)
    target_shape = np.shape(target)
    while gradient.ndim > len(target_shape):
        gradient = np.sum(gradient, axis=0)
    for axis, (gradient_size, target_size) in enumerate(
        zip(gradient.shape, target_shape)
    ):
        if target_size == 1 and gradient_size != 1:
            gradient = np.sum(gradient, axis=axis, keepdims=True)
    return gradient


class Adjoint:
    """Compute each node's local contribution to its operand adjoints."""

    @staticmethod
    def add(node: GraphNode):
        return [
            _unbroadcast(node.adjoint, node.leftOperand.value),
            _unbroadcast(node.adjoint, node.rightOperand.value),
        ]

    @staticmethod
    def sub(node: GraphNode):
        return [
            _unbroadcast(node.adjoint, node.leftOperand.value),
            _unbroadcast(-node.adjoint, node.rightOperand.value),
        ]

    @staticmethod
    def mul(node: GraphNode):
        return [
            _unbroadcast(
                node.adjoint * node.rightOperand.value,
                node.leftOperand.value,
            ),
            _unbroadcast(
                node.adjoint * node.leftOperand.value,
                node.rightOperand.value,
            ),
        ]

    @staticmethod
    def div(node: GraphNode):
        left = node.leftOperand.value
        right = node.rightOperand.value
        return [
            _unbroadcast(node.adjoint / right, left),
            _unbroadcast(-node.adjoint * left / (right ** 2), right),
        ]

    @staticmethod
    def pow(node: GraphNode):
        base = node.leftOperand.value
        exponent = node.rightOperand.value
        left = node.adjoint * exponent * (base ** (exponent - 1))
        right = node.adjoint * node.value * np.log(base)
        return [
            _unbroadcast(left, base),
            _unbroadcast(right, exponent),
        ]

    @staticmethod
    def exp(node: GraphNode):
        return [node.adjoint * node.value, None]

    @staticmethod
    def log(node: GraphNode):
        return [node.adjoint / node.leftOperand.value, None]

    @staticmethod
    def sin(node: GraphNode):
        return [node.adjoint * np.cos(node.leftOperand.value), None]

    @staticmethod
    def cos(node: GraphNode):
        return [-node.adjoint * np.sin(node.leftOperand.value), None]

    @staticmethod
    def transpose(node: GraphNode):
        return [node.adjoint.T, None]

    @staticmethod
    def sum(node: GraphNode):
        return [_expand_upstream(node), None]

    @staticmethod
    def mean(node: GraphNode):
        input_value = node.leftOperand.value
        axis = node.axis
        if axis is None:
            count = input_value.size
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            count = int(np.prod([input_value.shape[item] for item in axes]))
        return [_expand_upstream(node) / count, None]

    @staticmethod
    def max(node: GraphNode):
        input_value = node.leftOperand.value
        maxima = np.where(input_value == node.with_keepdims, 1.0, 0.0)
        tie_count = np.sum(maxima, axis=node.axis, keepdims=True)
        local_gradient = maxima / tie_count
        upstream = _expand_upstream(node)
        return [local_gradient * upstream, None]

    @staticmethod
    def squeeze(node: GraphNode):
        return [np.reshape(node.adjoint, node.leftOperand.shape), None]

    @staticmethod
    def reshape(node: GraphNode):
        return [np.reshape(node.adjoint, node.leftOperand.shape), None]

    @staticmethod
    def where(node: GraphNode):
        return [
            np.where(node.condition, node.adjoint, 0),
            np.where(node.condition, 0, node.adjoint),
        ]
