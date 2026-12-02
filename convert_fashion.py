import h5py
import numpy as np

with h5py.File("datasets/fashion-mnist-784-euclidean.hdf5", "r") as f:
    train = np.array(f["train"], dtype=np.float32)

with open("datasets/fashion.fbin", "wb") as f:
    np.array(
        [train.shape[0], train.shape[1]],
        dtype=np.uint32
    ).tofile(f)

    train.tofile(f)

print("Puntos:", train.shape[0])
print("Dimensiones:", train.shape[1])
print("Guardado en datasets/fashion.fbin")
