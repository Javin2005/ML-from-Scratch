import numpy as np

def relu(xxs):
    return np.maximum(0, xxs)

def relu_grad(xxs):
    return np.where(np.array(xxs) > 0, 1.0, 0.0)

def softmax(xxs):
    xxs = np.array(xxs)
    shifted = xxs - xxs.max(axis=1, keepdims=True)
    exps =  np.exp(shifted)
    totals = exps.sum(axis=1, keepdims=True)

    return exps / totals

def cross_entropy(output, labels):
    prob = output[np.arange(output.shape[0]),labels]
    return np.mean(-np.log(np.maximum(1e-12, prob)))