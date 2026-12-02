import numpy as np

from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.reshape(60000, 784)
X_test = X_test.reshape(10000, 784)

X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

np.save("allData.npy", X_train)
np.save("allLabels.npy", y_train)

#np.save("firstTrainingData.npy", X_train[0:10000])
#np.save("secondTrainingData.npy", X_train[10000:20000])
#np.save("thirdTrainingData.npy", X_train[20000:30000])
#np.save("fourthTrainingData.npy", X_train[30000:40000])
#np.save("fifthTrainingData.npy", X_train[40000:50000])
#np.save("sixthTrainingData.npy", X_train[50000:60000])
#
#np.save("firstTrainingLabel.npy", y_train[0:10000])
#np.save("secondTrainingLabel.npy", y_train[10000:20000])
#np.save("thirdTrainingLabel.npy", y_train[20000:30000])
#np.save("fourthTrainingLabel.npy", y_train[30000:40000])
#np.save("fifthrainingLabel.npy", y_train[40000:50000])
#np.save("sixthTrainingLabel.npy", y_train[50000:60000])
#
#np.save("testingData.npy", X_test)
#np.save("testingLabel.npy", y_test)