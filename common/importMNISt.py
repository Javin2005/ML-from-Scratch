import numpy as np

from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.reshape(60000, 784)
X_test = X_test.reshape(10000, 784)

X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

np.save("../data/mnist/allData.npy", X_train)
np.save("../data/mnist/allLabels.npy", y_train)

np.save("../data/mnist/testingData.npy", X_test)
np.save("../data/mnist/testingLabel.npy", y_test)