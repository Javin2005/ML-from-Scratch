import numpy as np
from mlp import relu, relu_grad, softmax, cross_entropy


def test_relu_basic():
    out = relu(np.array([-2.0, 0.0, 3.0]))
    assert np.allclose(out, [0.0, 0.0, 3.0])

def test_relu_grad_basic():
    out = relu_grad(np.array([-2.0, 0.0, 3.0]))
    assert np.allclose(out, [0.0, 0.0, 1.0])

def test_softmax_basic():
    out = softmax([[1.0, 1.0, 1.0]])
    assert np.allclose(out, [[1/3, 1/3, 1/3]])

def test_softmax_medium():
    out = softmax([[1000.0, 1000.0, 1000.0]])
    assert np.allclose(out, [1/3, 1/3, 1/3])

def test_cross_entropy_basic():
    P = np.array([[0.25, 0.75]])
    labels = [1]
   
    assert np.allclose(cross_entropy(P, labels), -np.log(0.75))

def test_cross_entropy_medium():
    P = np.array([[0.25, 0.75], [0.25, 0.75]])
    labels = [1, 0] 
    assert np.allclose(cross_entropy(P, labels),np.mean([-np.log(0.75), -np.log(0.25)]))
def test_cross_entropy_hard():
    P = np.array([[0.0, 1.0]])
    labels = [0]
    assert np.allclose(cross_entropy(P, labels), -np.log(1e-12))