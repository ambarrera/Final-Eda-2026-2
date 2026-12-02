import h5py, numpy as np

# Carga tu HDF5
with h5py.File("datasets/sift-128-euclidean.hdf5", "r") as f:
    train = np.array(f["train"], dtype=np.float32)

# Guarda en formato binario plano .fbin (Filas, Columnas, Datos)
with open("datasets/sift.fbin", "wb") as f:
    np.array([train.shape[0], train.shape[1]], dtype=np.uint32).tofile(f)
    train.tofile(f)

print("¡Convertido con éxito a datasets/sift.fbin!")