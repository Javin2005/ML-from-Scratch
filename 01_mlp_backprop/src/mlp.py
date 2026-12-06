import numpy as np

from utils import *

class MLP:

    learning_speed = 0.01

    def __init__(self):
        self.input = np.zeros(784)
        self.h1 = np.zeros(32)
        self.h2 = np.zeros(16)
        self.output = np.zeros(10)

        weight1 = np.random.uniform(-1,1, size=(32, 785))*np.sqrt(2/784)

        weight2 = np.random.uniform(-1,1, size=(16, 33))*np.sqrt(2/32)

        weight3 = np.random.uniform(-1,1, size=(10, 17))*np.sqrt(2/16)

        grad1 = np.zeros((32, 785))
        grad2 = np.zeros((16, 33))
        grad3 = np.zeros((10, 17))

        self.weights = [weight1, weight2, weight3]

        self.gradients = [grad1, grad2, grad3]

    def applyInput(self, input):
        self.input = input
        self.h1 = reluArr((self.weights[0] @ np.append(input, 1)))
        self.h2 = reluArr(self.weights[1] @ np.append(self.h1, 1))
        self.output = softmax(self.weights[2] @ np.append(self.h2,1))

    def getOutput(self):
        return np.argmax(self.output)
    
    def applyGradient(self):
        for i in range(3):
            self.weights[i] += self.gradients[i]

    def importWeights(self):
        for i in range(3):
            self.weights[i] = np.load("../results/weights/weight" + str(i+1) + ".npy")


    def exportWeights(self):
        for i in range(3):
            np.save("../results/weights/weight" + str(i+1) + ".npy", self.weights[i])


    def calcGradient(self, expected):

        delta3 = 2*self.output*(self.output-expected - np.sum(self.output*(self.output-expected)))
        
        #grad3
        for i in range(0, 10):
            aLs = np.append(self.h2, 1)
            for j in range(0, 17):
                 self.gradients[2][(i,j)] = -1*self.learning_speed*aLs[j]*delta3[i]
                  
        delta2 = [reluPrim(self.h2[i])*sum([self.weights[2][(k,i)]*delta3[k] for k in range(10)]) for i in range(16)]

        #grad2
        for i in range(0, 16):
            aLs = np.append(self.h1, 1)
            for j in range(0, 33):
                self.gradients[1][(i,j)] = -1*self.learning_speed*aLs[j]*delta2[i]

                
        delta1 = [reluPrim(self.h1[i])*sum([self.weights[1][(k,i)]*delta2[k] for k in range(16)]) for i in range(32)]


        #grad1
        for i in range(0, 32):
            aLs = np.append(self.input, 1)
            for j in range(0, 785):
                self.gradients[0][(i,j)] = -1*self.learning_speed*aLs[j]*delta1[i]


    def calcCost(self, expected):
        return sum([(self.output[i]-expected[i])**2 for i in range(10)])

             



#z(L) = w(L)*(a(L-1))+b(L)

#dC/dW(L-1) = a(L-2)*relu'(z(L-1))*w(L)*relu'(z(L))*2(a(L)-y)
#dC/dW(L) = a(L-1)*relu'(z(L))*2(a(L)-y)