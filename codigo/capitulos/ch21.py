# %% [md] El perceptrón
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); y = np.array([-1, 1, 1, 1])   # OR
w = np.zeros(2); b = 0.0; eta = 1.0
for epoca in range(1, 11):
    print(f"época {epoca}")
    cambios = 0
    for xi, yi in zip(X, y):
        s = w @ xi + b
        error = yi * s <= 0
        if error:
            w = w + eta * yi * xi; b = b + eta * yi; cambios += 1
        print(f"  x={xi} y={yi:2d}  w·x+b={s:4.1f}  {'actualiza' if error else 'correcto ':9s} -> w={w}, b={b}")
    if cambios == 0: break
# %% [md] Lectura estadística
# %% estadistica
# ¿Cuántas épocas tarda el perceptrón? Depende del orden de los datos.
epocas = []
rng = np.random.default_rng(0)
for rep in range(1000):
    w = np.zeros(2); b = 0.0
    for epoca in range(1, 51):
        cambios = 0
        for i in rng.permutation(4):
            if y[i] * (w @ X[i] + b) <= 0:
                w = w + y[i] * X[i]; b = b + y[i]; cambios += 1
        if cambios == 0: break
    epocas.append(epoca)
epocas = np.array(epocas)
print(f"media={epocas.mean():.2f}  desv. estándar={epocas.std(ddof=1):.2f}  "
      f"mediana={np.median(epocas):.0f}  mín={epocas.min()}  máx={epocas.max()}")
v, f = np.unique(epocas, return_counts=True); print("frecuencias:", dict(zip(v.tolist(), f.tolist())))
# %% [md] Ejemplo con datos reales
# %% perceptron
import numpy as np
class Perceptron:
    def __init__(self, eta=0.1, epocas=50, semilla=0):
        self.eta, self.epocas, self.semilla = eta, epocas, semilla
    def fit(self, X, y):                      # y en {-1, +1}
        rng = np.random.default_rng(self.semilla)
        self.w = np.zeros(X.shape[1]); self.b = 0.0; self.errores = []
        for _ in range(self.epocas):
            errores = 0
            for i in rng.permutation(len(X)):
                if y[i] * (X[i] @ self.w + self.b) <= 0:     # mal clasificado
                    self.w += self.eta * y[i] * X[i]          # regla de Rosenblatt
                    self.b += self.eta * y[i]
                    errores += 1
            self.errores.append(errores)
            if errores == 0: break
        return self
    def predict(self, X):
        return np.where(X @ self.w + self.b > 0, 1, -1)
# %% and
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for nombre, y in [("AND", np.array([-1, -1, -1, 1])), ("XOR", np.array([-1, 1, 1, -1]))]:
    p = Perceptron(epocas=100).fit(X, y)
    print(f"{nombre}: épocas={len(p.errores):3d}  errores última época={p.errores[-1]}  "
          f"predicción={p.predict(X)}  w={p.w.round(2)}  b={p.b:.2f}")
# %% iris
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
Xi, yi = load_iris(return_X_y=True)
mask = yi < 2                                  # setosa vs versicolor: separables
Xs = StandardScaler().fit_transform(Xi[mask][:, [0, 2]])
ys = np.where(yi[mask] == 0, -1, 1)
p = Perceptron(eta=0.1).fit(Xs, ys)
print("Errores por época:", p.errores, " exactitud:", (p.predict(Xs) == ys).mean())
# %% [nb]
import matplotlib.pyplot as plt
plt.plot(range(1, len(p.errores) + 1), p.errores, "o-"); plt.xlabel("Época"); plt.ylabel("Actualizaciones"); plt.show()
