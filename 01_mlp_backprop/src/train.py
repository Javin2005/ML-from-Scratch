import numpy as np
from mlp import *

def train():
    inputs = np.load("../../data/mnist/allData.npy")
    labels = np.load("../../data/mnist/allLabels.npy")
    mlp = MLP()

    mlp.importWeights()

    totalCost = 0.0

    nbrCorrect = 0

    for i in range(len(labels)):
        mlp.applyInput(inputs[i])
        expected = np.zeros(10)
        expected[labels[i]] = 1
        totalCost += mlp.calcCost(expected)
        mlp.calcGradient(expected)
        mlp.applyGradient()
        if mlp.getOutput() == labels[i]:
            nbrCorrect += 1
        if i % 1000 == 0:
            print(i)


    averageCost = totalCost / len(labels)
    accuracy = nbrCorrect / len(labels)
    mlp.exportWeights()

    with open("../results/costAndAcc.txt", "a") as file:
        file.write(str(averageCost) + " " + str(accuracy) + "\n")



train()