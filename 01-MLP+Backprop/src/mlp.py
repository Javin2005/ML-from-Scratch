import numpy as np

class MLP:

    def __init__(self):
        self.input = np.zeros(784, dtype=np.float32)
        self.h1 = np.zeros(32, dtype=np.float32)
        self.h2 = np.zeros(16, dtype=np.float32)
        self.output = np.zeros(10, dtype=np.float32)

        self.weight1 = np.random.uniform(-1,1, size=(32, 784)).astype(np.float32)
        self.bias1 = np.random.uniform(0,3, size=(32, 784)).astype(np.float32)

        self.weight2 = np.random.uniform(-1,1, size=(16, 32)).astype(np.float32)
        self.bias2 = np.random.uniform(0,3, size=(16, 32)).astype(np.float32)

        self.weight3 = np.random.uniform(-1,1, size=(10, 16)).astype(np.float32)
        self.bias3 = np.random.uniform(0,3, size=(10, 16)).astype(np.float32)

    
    def testInput(self, input):
        self.h1 = (self.weight1 @ input)
        self.h2 = (self.weight2 @ self.h1)
        self.output = (self.weight3 @ self.h2)
        print(self.output)