import h5py
import numpy as np

archivos = [
    ("datasets/lastfm-64-dot.hdf5", "datasets/lastfm_normalizado.fbin"),
    ("datasets/nytimes-256-angular.hdf5", "datasets/nytimes_normalizado.fbin")
]

for entrada, salida in archivos:
    with h5py.File(entrada, "r") as archivo:
        datos = np.array(archivo["train"], dtype=np.float32)

    if not np.isfinite(datos).all():
        raise ValueError("Hay valores no finitos en " + entrada)

    normas = np.linalg.norm(datos, axis=1)

    validos = normas > 0
    omitidos = int((~validos).sum())

    datos = datos[validos]
    normas = normas[validos]

    datos /= normas[:, None]

    with open(salida, "wb") as archivo:
        np.array(datos.shape, dtype="<u4").tofile(archivo)
        datos.astype("<f4").tofile(archivo)

    print("Guardado:", salida)
    print("Puntos:", datos.shape[0])
    print("Dimensiones:", datos.shape[1])
    print("Vectores nulos omitidos:", omitidos)
