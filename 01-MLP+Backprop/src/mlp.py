import numpy as np

from utils import *

class MLP:

    learning_speed = 1

    def __init__(self):
        self.input = np.zeros(784)
        self.h1 = np.zeros(32)
        self.h2 = np.zeros(16)
        self.output = np.zeros(10)

        weight1 = np.concat((np.random.uniform(-1,1, size=(32, 784))*np.sqrt(2/784), np.random.uniform(-1,1, size=(32, 1))*np.sqrt(2/784)), axis=1)

        weight2 = np.concat((np.random.uniform(-1,1, size=(16, 32))*np.sqrt(2/32), np.random.uniform(-1,1, size=(16, 1))*np.sqrt(2/32)), axis=1)

        weight3 = np.concat((np.random.uniform(-1,1, size=(10, 16))*np.sqrt(2/16), np.random.uniform(-1,1, size=(10, 1))*np.sqrt(2/16)), axis=1)

        grad1 = np.zeros((32, 785))
        grad2 = np.zeros((16, 33))
        grad3 = np.zeros((10, 17))

        self.weights = [weight1, weight2, weight3]

        self.gradients = [grad1, grad2, grad3]
    
    def testInput(self, input):
        self.h1 = reluArr((self.weights[0] @ np.append(input, 1)))
        self.h2 = reluArr(self.weights[1] @ np.append(self.h1, 1))
        self.output = softmax(self.weights[2] @ np.append(self.h2,1))
        print(self.output)


    def calcGradient(self, expected):

        delta = 2*self.output*(self.output-expected - np.sum(self.output*(self.output-expected)))
        
        #grad3
        for i in range(0, 10):
            aLs = np.append(self.h2, 1)
            for j in range(0, 17):
                 self.gradients[2][(i,j)] = -1*self.learning_speed*aLs[j]*delta[i]
                  


        #grad2
        #for i, j in np.ndindex(self.gradients[1].shape):
             



#z(L) = w(L)*(a(L-1))+b(L)

#dC/dW(L-1) = a(L-2)*relu'(z(L-1))*w(L)*relu'(z(L))*2(a(L)-y)
#dC/dW(L) = a(L-1)*relu'(z(L))*2(a(L)-y)