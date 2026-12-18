# %% [md] K-Means
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
P = np.array([[1, 1], [1.5, 2], [3, 4], [5, 7], [3.5, 5], [4.5, 5]])
C = np.array([[1, 1], [5, 7]], dtype=float)          # centroides iniciales: puntos 1 y 4
for it in range(1, 4):
    d2 = ((P[:, None] - C[None]) ** 2).sum(2)
    g = d2.argmin(1)
    print(f"iteración {it}: grupos {(g + 1).tolist()}  SSE={d2[np.arange(6), g].sum():.2f}")
    nuevo = np.array([P[g == j].mean(0) for j in range(2)])
    print("   nuevos centroides:", nuevo.round(3).tolist())
    if np.allclose(nuevo, C): break
    C = nuevo
# %% [md] Lectura estadística
# %% estadistica
# Descomposición de la variación: SCT = SC dentro (SSE) + SC entre grupos
media = P.mean(0)
SCT = ((P - media) ** 2).sum()
SCD = sum(((P[g == j] - P[g == j].mean(0)) ** 2).sum() for j in range(2))
SCE = sum((g == j).sum() * ((P[g == j].mean(0) - media) ** 2).sum() for j in range(2))
n, k = len(P), 2
F = (SCE / (k - 1)) / (SCD / (n - k))
print(f"SCT={SCT:.2f}  SC dentro={SCD:.2f}  SC entre={SCE:.2f}  R2={SCE / SCT:.3f}")
print(f"F (Calinski-Harabasz)={F:.2f}")
from sklearn.metrics import calinski_harabasz_score
print("sklearn:", round(calinski_harabasz_score(P, g), 2))
# %% [md] Ejemplo con datos reales
# %% desde_cero
import numpy as np
from sklearn.datasets import make_blobs
X, y_real = make_blobs(n_samples=300, centers=3, cluster_std=0.9, random_state=7)

def kmeans(X, k, iters=100, semilla=0):
    rng = np.random.default_rng(semilla)
    C = X[rng.choice(len(X), k, replace=False)]           # centroides iniciales
    for it in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        etiquetas = d.argmin(axis=1)                       # paso de asignación
        nuevos = np.array([X[etiquetas == j].mean(axis=0) for j in range(k)])
        if np.allclose(nuevos, C):                         # convergencia
            break
        C = nuevos                                         # paso de actualización
    sse = ((X - C[etiquetas]) ** 2).sum()
    return etiquetas, C, sse, it + 1

et, C, sse, n_it = kmeans(X, 3)
print(f"Iteraciones: {n_it}   SSE: {sse:.1f}")
print("Centroides:\n", C.round(2))
# %% codo
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"k={k}  SSE={km.inertia_:8.1f}  silueta={silhouette_score(X, km.labels_):.3f}")
# %% iris
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
Xi, yi = load_iris(return_X_y=True)
for nombre, Z in [("original", Xi), ("estandarizado", StandardScaler().fit_transform(Xi))]:
    km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Z)
    print(f"Iris {nombre:13s} ARI respecto a especies = {adjusted_rand_score(yi, km.labels_):.3f}")
# %% [nb]
import matplotlib.pyplot as plt
plt.scatter(X[:, 0], X[:, 1], c=et, s=15); plt.scatter(C[:, 0], C[:, 1], c="r", marker="x", s=100); plt.show()
