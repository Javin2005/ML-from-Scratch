import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from mlp import *


inputs = np.load("../../data/mnist/testingData.npy")
outputs = np.load("../../data/mnist/testingLabel.npy")

def main():
    mlp = MLP()
    mlp.importWeights()
    for i in range(len(outputs)):
        image = inputs[i].reshape(28,28)
        plt.imshow(image,cmap="gray")
        plt.axis("off")
        plt.show(block=False)
        input()
        plt.close()
        mlp.applyInput(inputs[i])
        print("MLP guesses: " + str(mlp.getOutput()))
        print("Correct answer: " + str(outputs[i]))



def acc():
    mlp = MLP()
    mlp.importWeights()
    nbrCorr = 0
    for i in range(len(outputs)):
        mlp.applyInput(inputs[i])
        if (mlp.getOutput() == outputs[i]):
            nbrCorr += 1
    print(nbrCorr / len(outputs))


main()