import gzip
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
DATA_Images_10K = ROOT / "data" / "mnist" / "t10k-images-idx3-ubyte.gz"
DATA_Labels_10K = ROOT / "data" / "mnist" / "t10k-labels-idx1-ubyte.gz"

DATA_Images_60K = ROOT / "data" / "mnist" / "train-images-idx3-ubyte.gz"
DATA_Labels_60K = ROOT / "data" / "mnist" / "train-labels-idx1-ubyte.gz"



def readFileHeader(path, n):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    
    return np.frombuffer(raw, dtype=">i4", count=n)
    
    
    
 
def readFromFile(path, n):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    
    return np.frombuffer(raw, dtype=np.uint8, offset=n*4) 


def readData(path, exp, n): 
    data_header = readFileHeader(path, n)
    assert data_header[0] == exp, f"Header file is incorrect {data_header[0]}"
    print("Header is correct; Reading data")
    count = data_header[1]

    data_data = readFromFile(path, n)
    if(exp == 2051):
        data_data = data_data.reshape(count,-1)
    print(data_data.shape)
    return data_data

def load_mnist():


    labels_Data_10K = readData(DATA_Labels_10K, 2049, 2)
    image_Data_10K = readData(DATA_Images_10K, 2051, 4).astype(np.float32) / 255 

    lables_Data_60K = readData(DATA_Labels_60K, 2049, 2)
    image_Data_60K = readData(DATA_Images_60K, 2051, 4).astype(np.float32) / 255 
    perm = np.random.default_rng(0).permutation(60000)

    train_Labels_50K = lables_Data_60K[perm[:50000]]
    valid_Labels_10K = lables_Data_60K[perm[50000:]]
    train_Images_50K = image_Data_60K[perm[:50000]]
    valid_Images_10K = image_Data_60K[perm[50000:]]

    def __repl__(self):
        return("Images then labels for each split in the order train, validation, test")
    
    return train_Images_50K, train_Labels_50K, valid_Images_10K, valid_Labels_10K, image_Data_10K, labels_Data_10K

    





if __name__ == "__main__":
    

    train_images, train_labels, val_images, val_labels, data_images, data_labels = load_mnist()
    plt.imshow(data_images[0].reshape((28,28)), cmap="gray")
    print(data_labels[0])
    plt.show()
    








