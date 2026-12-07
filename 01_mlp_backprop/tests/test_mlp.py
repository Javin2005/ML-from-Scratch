import numpy as np
from common.data import load_mnist
from mlp import relu, relu_grad, softmax, cross_entropy, MLP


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

def test_MLP_forward_basic():
    mlp = MLP(5, 4, 3)
    x = np.random.default_rng(seed=0).normal(size=(2,5))
    p = mlp.forward(x)
    assert p.shape == (2,3)

def test_MLP_forward_rows_sum1():
    mlp = MLP(5, 4, 3)
    x = np.random.default_rng(seed=0).normal(size=(2,5))
    Rsum = mlp.forward(x).sum(axis=1)
    assert np.allclose(Rsum, 1)

def test_MLP_forward_saved_values():
    mlp = MLP(5, 4, 3)
    x = np.random.default_rng(seed=0).normal(size=(2,5))
    mlp.forward(x)
    assert mlp.X.shape ==(2,5)
    assert mlp.Z1.shape == (2,4)
    assert mlp.A1.shape == (2,4)
    assert mlp.P.shape ==(2,3)

    

def test_MLP_sensible_loss():
    images, labels, _, _, _, _ = load_mnist()
    images = images[:100]
    labels = labels[:100]
    mlp=MLP()
    result = mlp.forward(images)
    loss = cross_entropy(result, labels)
    assert 2.0 < loss < 2.8

