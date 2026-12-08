# User Manual: APIs and Running Examples

This manual documents the public examples and the constraints of the current
learning implementation. Run commands from the repository root unless noted.

## Requirements

- Python 3.10 or later is recommended.
- The scalar forward-mode example and its tests use the standard library.
- Reverse-mode graph operations require NumPy.
- Some preliminary AST experiments import `astunparse` or `astor`; the core
  tangent-mode AST example uses the standard library.

## Forward-mode API

### `DualNumber(primal, tangent)`

Create a dual value. `primal` is the value used by the original computation;
`tangent` is the derivative seed for the chosen input direction.

```python
from algDiff.operatorOverloading.tangent_mode.dualNumber import (
    DualNumber,
)

x = DualNumber(2.0, 1)
y = DualNumber(3.0, 0)
result = x * x * y
print(result.primal, result.tangent)  # 12.0, 12.0
```

The class currently implements scalar addition, subtraction, and
multiplication. It does not implement division, power, matrix products, or
arbitrary Python operators.

### `sin(value)` and `cos(value)`

Import these from
`algDiff.operatorOverloading.tangent_mode.ops`.
They accept ordinary scalar numbers or `DualNumber` values and apply the
corresponding chain-rule derivative.

### `directional_derivative(function)(wrt_arg, args)`

Returns the derivative of `function(*args)` in a seed direction.

- `args`: input values, for example `[2.0, 3.0]`.
- `wrt_arg`: equally sized sequence of `0` and `1` seeds.
- Result: one directional derivative.

The lengths must match. `[1, 0]` selects the first partial; `[1, 1]` combines
both input directions.

### `gradient_vector(function)(args)`

Returns a list of partial derivatives. It performs one forward-mode pass per
input, seeding one input at a time.

### `total_derivative(function)(args)`

Returns the sum of the gradient components. This equals the directional
derivative for the all-ones direction.

## Finite-difference checking API

### `forward_difference(function, args, wrt_arg=None, h=1e-6)`

Returns a dictionary with:

- `"primal"`: `function(*args)`.
- `"derivative"`: forward-difference estimate along `wrt_arg`.

If `wrt_arg` is omitted, every input is shifted (the all-ones direction).
Entries must be 0 or 1 and its length must equal the number of inputs. `h`
must be a positive finite number.

`froward_difference` remains as a deprecated compatibility alias for older
callers; use the correctly spelled `forward_difference` for new code.

## Reverse-mode API

### Building a graph

Use `GraphNode(value, name)` for differentiable inputs and compose supported
operators/functions to produce an output node. The
[`learning_example.py`](./operatorOverloading/adjoint_mode/learning_example.py)
script shows a complete scalar example.

### `trace_adjoints(output_node)`

Seeds a scalar output with adjoint 1, traverses the graph backward, and returns
a mapping from variable names to accumulated adjoints. It resets adjoints on
the traversed graph before each trace.

The current reverse-mode rules include basic arithmetic, selected elementary
functions, reductions, and shape operations. The learning example exercises
addition, multiplication, and sine. `dot` and `softmax_cross_entropy` do not
currently have reverse rules; tracing those operations raises
`NotImplementedError`. Treat other array/broadcasting combinations as
experimental until covered by tests.

Run:

```powershell
python -m algDiff.operatorOverloading.adjoint_mode.learning_example
```

## AST tangent-mode prototype

### `TangentModeDerivative(*wrt_var)`

Pass one or more variable names, parse an expression in `eval` mode, and visit
its expression root. The result is a `DualNode` with:

- `primalNode`: AST for the original expression.
- `tangentNode`: AST for the derivative expression.

Currently supported: nested binary names/constants with `+`, `-`, and `*`.
Function calls, assignments, powers, divisions, control flow, and general
Python code are not supported. Unsupported syntax raises
`NotImplementedError`.

Run the included expression:

```powershell
python -m algDiff.abstractSyntaxTree.tangentMode
```

## Source layout

- `operatorOverloading/tangent_mode/` — scalar dual numbers, functions,
  seeded derivative/gradient wrappers, and a gradient-descent experiment.
- `operatorOverloading/adjoint_mode/` — graph nodes, forward recording
  operations, reverse rules, and graph traversal.
- `operatorOverloading/verify_grad.py` — numerical derivative check.
- `abstractSyntaxTree/preliminary_ast/` — parsing, traversal,
  transformation, and compilation demonstrations.
- `abstractSyntaxTree/tangentMode.py` — limited AST primal/tangent
  transformation.

## Tests

From the repository root:

```powershell
python -m unittest discover -s tests -p "test_algorithmic_differentiation.py" -v
```

The reverse-mode tests are skipped if NumPy is unavailable. The passing
forward-mode and AST tests do not require NumPy.
