# %% [md] Funciones de activación y retropropagación
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
x, y = 2.0, 1.0                     # un ejemplo
w1, w2, b1, b2 = 0.5, -1.0, 0.0, 0.0
eta = 0.5
for paso in range(2):
    z1 = w1 * x + b1; h = max(0.0, z1)          # neurona oculta ReLU
    z2 = w2 * h + b2; p = 1 / (1 + np.exp(-z2))  # salida sigmoide
    L = -np.log(p)                               # y = 1
    dz2 = p - y; dw2 = dz2 * h; db2 = dz2
    dh = dz2 * w2; dz1 = dh * (z1 > 0); dw1 = dz1 * x; db1 = dz1
    print(f"paso {paso}: z1={z1:.3f} h={h:.3f} z2={z2:.3f} p={p:.4f} L={L:.4f}")
    print(f"   dL/dz2={dz2:.4f} dL/dw2={dw2:.4f} dL/dh={dh:.4f} dL/dw1={dw1:.4f}")
    w1 -= eta * dw1; b1 -= eta * db1; w2 -= eta * dw2; b2 -= eta * db2
    print(f"   nuevos: w1={w1:.4f} b1={b1:.4f} w2={w2:.4f} b2={b2:.4f}")
# %% [md] Lectura estadística
# %% estadistica
# La entropía cruzada es menos la log-verosimilitud de una Bernoulli
ys = np.array([1, 0, 1, 1]); ps = np.array([0.9, 0.2, 0.6, 0.7])
verosimilitud = np.prod(ps ** ys * (1 - ps) ** (1 - ys))
print(f"verosimilitud={verosimilitud:.4f}  -log(verosimilitud)/n={-np.log(verosimilitud) / 4:.4f}")
print(f"entropía cruzada media={-np.mean(ys * np.log(ps) + (1 - ys) * np.log(1 - ps)):.4f}")
# %% [md] Ejemplo con datos reales
# %% activaciones
import numpy as np
z = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
sig = 1 / (1 + np.exp(-z))
print("sigmoide  :", sig.round(3), " derivada:", (sig * (1 - sig)).round(3))
print("tanh      :", np.tanh(z).round(3), " derivada:", (1 - np.tanh(z) ** 2).round(3))
print("ReLU      :", np.maximum(0, z), " derivada:", (z > 0).astype(float))
# %% red
from sklearn.datasets import make_moons
X, y = make_moons(n_samples=500, noise=0.2, random_state=0)
Y = y.reshape(-1, 1)
rng = np.random.default_rng(0)
h = 16                                                     # neuronas ocultas
W1 = rng.normal(0, np.sqrt(2 / 2), (2, h)); b1 = np.zeros(h)       # inicialización He
W2 = rng.normal(0, np.sqrt(1 / h), (h, 1)); b2 = np.zeros(1)
def adelante(X):
    Z1 = X @ W1 + b1; A1 = np.maximum(0, Z1)               # capa oculta ReLU
    Z2 = A1 @ W2 + b2; A2 = 1 / (1 + np.exp(-Z2))           # salida sigmoide
    return Z1, A1, A2
eta, n = 0.5, len(X)
for epoca in range(2001):
    Z1, A1, A2 = adelante(X)
    perdida = -np.mean(Y * np.log(A2 + 1e-12) + (1 - Y) * np.log(1 - A2 + 1e-12))
    dZ2 = (A2 - Y) / n                                      # dL/dZ2 (sigmoide + entropía cruzada)
    dW2 = A1.T @ dZ2; db2 = dZ2.sum(0)
    dZ1 = (dZ2 @ W2.T) * (Z1 > 0)                           # regla de la cadena
    dW1 = X.T @ dZ1; db1 = dZ1.sum(0)
    W1 -= eta * dW1; b1 -= eta * db1; W2 -= eta * dW2; b2 -= eta * db2
    if epoca % 500 == 0:
        print(f"época {epoca:4d}  pérdida={perdida:.4f}  exactitud={((A2 > .5) == Y).mean():.3f}")
# %% gradcheck
# Verificación numérica del gradiente de un peso: (L(w+e) - L(w-e)) / 2e
def perdida_total():
    _, _, A2 = adelante(X)
    return -np.mean(Y * np.log(A2) + (1 - Y) * np.log(1 - A2))
Z1, A1, A2 = adelante(X); dZ2 = (A2 - Y) / n
analitico = ((dZ2 @ W2.T) * (Z1 > 0))[:, 3] @ X[:, 0]       # dL/dW1[0, 3]
e = 1e-5; W1[0, 3] += e; Lmas = perdida_total(); W1[0, 3] -= 2 * e; Lmenos = perdida_total(); W1[0, 3] += e
print(f"analítico={analitico:.8f}  numérico={(Lmas - Lmenos) / (2 * e):.8f}")
