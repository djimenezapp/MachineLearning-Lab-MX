# %% [md] Fuzzy C-Means
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
x = np.array([1.5, 2.0, 3.0, 4.0, 6.0]); v = np.array([1.0, 5.0]); m = 2
d = np.abs(x[:, None] - v[None])
U = 1 / ((d[:, :, None] / d[:, None, :]) ** (2 / (m - 1))).sum(2)
for xi, di, ui in zip(x, d, U):
    print(f"x={xi}  distancias={di}  pertenencias={ui.round(3)}")
Um = U ** m
print("Centros actualizados:", ((Um * x[:, None]).sum(0) / Um.sum(0)).round(3))
# %% [md] Lectura estadística
# %% estadistica
# Mezcla de dos normales con medias 1 y 5, desviación 1 y pesos iguales:
# responsabilidad = probabilidad posterior de pertenecer a cada componente
from scipy import stats
f1, f2 = stats.norm.pdf(x, 1, 1), stats.norm.pdf(x, 5, 1)
resp = f1 / (f1 + f2)
for xi, r in zip(x, resp):
    print(f"x={xi}  P(componente 1 | x)={r:.3f}")
# %% [md] Ejemplo con datos reales
# %% fcm
import numpy as np
def fuzzy_cmeans(X, c, m=2.0, iters=300, tol=1e-6, semilla=0):
    rng = np.random.default_rng(semilla)
    U = rng.random((len(X), c)); U /= U.sum(axis=1, keepdims=True)   # pertenencias
    for it in range(iters):
        Um = U ** m
        V = (Um.T @ X) / Um.sum(axis=0)[:, None]                      # centros
        D = np.linalg.norm(X[:, None, :] - V[None], axis=2) + 1e-12
        U_nueva = 1 / ((D[:, :, None] / D[:, None, :]) ** (2 / (m - 1))).sum(axis=2)
        if np.abs(U_nueva - U).max() < tol:
            U = U_nueva; break
        U = U_nueva
    J = np.sum((U ** m) * D ** 2)
    return U, V, J, it + 1
# %% ejemplo
from sklearn.datasets import make_blobs
X, y = make_blobs(n_samples=300, centers=[[0, 0], [3, 0], [1.5, 2.5]],
                  cluster_std=0.8, random_state=3)
U, V, J, n = fuzzy_cmeans(X, 3)
print(f"Iteraciones: {n}  J_m = {J:.1f}")
print("Centros:\n", V.round(2))
print("Suma de pertenencias por punto (debe ser 1):", U.sum(axis=1)[:3].round(6))
# %% ambiguos
maximo = U.max(axis=1)
print("Puntos con pertenencia máxima < 0.6:", np.sum(maximo < 0.6))
i = maximo.argmin()
print("Punto más ambiguo:", X[i].round(2), " pertenencias:", U[i].round(3))
# %% m
for m in [1.5, 2.0, 3.0]:
    U, V, J, n = fuzzy_cmeans(X, 3, m=m)
    print(f"m={m}  pertenencia máxima media={U.max(axis=1).mean():.3f}")
# %% [nb]
import matplotlib.pyplot as plt
plt.scatter(X[:, 0], X[:, 1], c=U.max(axis=1), cmap="viridis", s=15); plt.colorbar(label="pertenencia máxima"); plt.show()
