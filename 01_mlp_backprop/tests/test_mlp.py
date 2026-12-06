import numpy as np
from mlp import relu, relu_grad, softmax


def test_relu_basic():
    out = relu(np.array([-2.0, 0.0, 3.0]))
    assert np.allclose(out, [0.0, 0.0, 3.0])

def test_relu_grad_basic():
    out = relu_grad(relu(np.array([-2.0, 0.0, 3.0])))
    assert np.allclose(out, relu_grad([0.0, 0.0, 3.0]))

def test_softmax_basic():
    out = softmax([[1.0, 1.0, 1.0]])
    assert np.allclose(out, [[1/3, 1/3, 1/3]])