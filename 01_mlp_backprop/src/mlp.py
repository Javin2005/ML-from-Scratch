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

class MLP:
    
    def __init__(self, n_in=784, n_hidden=128, n_out=10, seed=0):
        rng = np.random.default_rng(seed)

        self.weight1 = rng.normal(size=(n_in,n_hidden), loc=0, scale=np.sqrt(2/n_in))
        self.bias1 = np.zeros((n_hidden))
        self.weight2 = rng.normal(size=(n_hidden, n_out), loc=0, scale=np.sqrt(2/n_hidden))
        self.bias2 = np.zeros((n_out))
        
    
  
    def forward(self, X):
        self.X = X
        self.Z1 = self.X @ self.weight1 + self.bias1
        self.A1 = relu(self.Z1)
        self.Z2 = self.A1 @ self.weight2 + self.bias2
        self.P = softmax(self.Z2)
        return self.P