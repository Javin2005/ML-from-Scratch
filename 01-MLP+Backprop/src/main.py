import numpy as np
from mlp import *

def main():
    m = MLP()
    m.testInput(np.random.uniform(0,1,size=(784,1)).astype(np.float32))
    m.calcGradient(np.ones(10))
    print(m.gradients[2])


main()