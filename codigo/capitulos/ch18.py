# %% [md] DBSCAN
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
from sklearn.cluster import DBSCAN
x = np.array([1.0, 1.5, 2.0, 2.2, 3.1, 6.0, 8.0, 8.3, 8.5, 8.9])
eps, minpts = 1.0, 3
vecinos = [(np.abs(x - xi) <= eps).sum() for xi in x]
db = DBSCAN(eps=eps, min_samples=minpts).fit(x.reshape(-1, 1))
nucleo = np.zeros(len(x), bool); nucleo[db.core_sample_indices_] = True
for xi, v, n, l in zip(x, vecinos, nucleo, db.labels_):
    tipo = "núcleo" if n else ("ruido" if l == -1 else "frontera")
    print(f"x={xi:4.1f}  vecinos(con él)={v}  {tipo:8s}  grupo={l}")
# %% [md] Lectura estadística
# %% estadistica
# Regla del rango intercuartílico (diagrama de caja) frente a DBSCAN
q1, q3 = np.percentile(x, [25, 75]); riq = q3 - q1
print(f"Q1={q1:.3f}  Q3={q3:.3f}  RIQ={riq:.3f}  límites=[{q1 - 1.5 * riq:.2f}, {q3 + 1.5 * riq:.2f}]")
print("Atípicos según el RIQ:", x[(x < q1 - 1.5 * riq) | (x > q3 + 1.5 * riq)])
# %% [md] Ejemplo con datos reales
# %% comparacion
import numpy as np
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
X, y = make_moons(n_samples=400, noise=0.07, random_state=0)
rng = np.random.default_rng(1)
X = np.vstack([X, rng.uniform([-1.5, -1], [2.5, 1.5], (20, 2))])   # 20 puntos de ruido
y = np.r_[y, -np.ones(20, int)]
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
db = DBSCAN(eps=0.15, min_samples=5).fit(X)
print("ARI K-Means:", round(adjusted_rand_score(y[:400], km.labels_[:400]), 3))
print("ARI DBSCAN :", round(adjusted_rand_score(y[:400], db.labels_[:400]), 3))
# %% tipos
nucleo = np.zeros(len(X), bool); nucleo[db.core_sample_indices_] = True
ruido = db.labels_ == -1
print("Grupos:", len(set(db.labels_) - {-1}), " núcleo:", nucleo.sum(),
      " frontera:", (~nucleo & ~ruido).sum(), " ruido:", ruido.sum())
print("De los 20 puntos añadidos, marcados como ruido:", ruido[400:].sum())
# %% kdist
from sklearn.neighbors import NearestNeighbors
d, _ = NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)
k_dist = np.sort(d[:, -1])          # distancia al 4.º vecino (el 1.º es el propio punto)
print("Percentiles 50, 90, 95, 98 de la 4-distancia:",
      np.percentile(k_dist, [50, 90, 95, 98]).round(3))
for eps in [0.05, 0.10, 0.15, 0.25, 0.40]:
    l = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"eps={eps:.2f}  grupos={len(set(l) - {-1})}  ruido={np.sum(l == -1)}")
# %% [nb]
import matplotlib.pyplot as plt
plt.scatter(X[:, 0], X[:, 1], c=db.labels_, s=12, cmap="tab10"); plt.show()
