# %% [md] Agrupamiento jerárquico
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
from scipy.cluster.hierarchy import linkage
x = np.array([[1], [2], [4], [7], [11]])
for metodo in ["single", "complete"]:
    Z = linkage(x, method=metodo)
    print(metodo, [(int(a) + 1, int(b) + 1, float(d)) for a, b, d, _ in Z])
# %% [md] Lectura estadística
# %% estadistica
# Distancia de Gower entre dos registros con variables mixtas
# edad (rango 18-60), ingreso (rango 5-50 mil), sexo, fuma
a = {"edad": 25, "ingreso": 12, "sexo": "M", "fuma": "no"}
b = {"edad": 46, "ingreso": 30, "sexo": "M", "fuma": "sí"}
rangos = {"edad": 60 - 18, "ingreso": 50 - 5}
partes = {}
for v in ["edad", "ingreso"]:
    partes[v] = abs(a[v] - b[v]) / rangos[v]
for v in ["sexo", "fuma"]:
    partes[v] = 0.0 if a[v] == b[v] else 1.0
print({k: round(v, 3) for k, v in partes.items()}, " Gower =", round(np.mean(list(partes.values())), 3))
# %% [md] Ejemplo con datos reales
# %% pequeno
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
P = np.array([[0.40, 0.53], [0.22, 0.38], [0.35, 0.32],
              [0.26, 0.19], [0.08, 0.41], [0.45, 0.30]])   # seis puntos
print(squareform(pdist(P)).round(2))
for metodo in ["single", "complete", "average"]:
    Z = linkage(P, method=metodo)
    print(metodo, "-> fusiones:", [(int(a) + 1, int(b) + 1, round(float(d), 3)) for a, b, d, _ in Z])
# %% iris
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
X, y = load_iris(return_X_y=True)
Xs = StandardScaler().fit_transform(X)
for enlace in ["single", "complete", "average", "ward"]:
    et = AgglomerativeClustering(n_clusters=3, linkage=enlace).fit_predict(Xs)
    tam = np.bincount(et)
    print(f"{enlace:8s} tamaños={tam}  silueta={silhouette_score(Xs, et):.3f}  "
          f"ARI={adjusted_rand_score(y, et):.3f}")
# %% corte
Z = linkage(Xs, method="ward")
for h in [5, 10, 20]:
    print(f"corte a altura {h:2d}: {len(np.unique(fcluster(Z, h, criterion='distance')))} grupos")
# %% [nb]
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
dendrogram(Z, truncate_mode="lastp", p=20); plt.ylabel("Distancia (Ward)"); plt.show()
