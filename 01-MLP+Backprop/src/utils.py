import numpy as np

def relu(value):
    if value > 0:
        return value
    else:
        return 0

def reluPrim(value):
    if value > 0:
        return 1
    else:
        return 0

def reluArr(values):
    f = np.vectorize(lambda x: relu(x))
    res = (lambda x: f(x))(values)
    return res

def softmax(values):
    sum = 0.0
    for value in values:
        sum += np.exp(value)
    res = (lambda x: np.exp(x) / sum)(values)
    return res