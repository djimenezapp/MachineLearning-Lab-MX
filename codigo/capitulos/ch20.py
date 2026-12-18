# %% [md] Reducción de dimensionalidad y PCA
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
X = np.array([[2, 3], [3, 4], [4, 6], [5, 6], [6, 8]], dtype=float)  # horas de estudio, calificación
Z = X - X.mean(0)
S = Z.T @ Z / (len(X) - 1)
print("Medias:", X.mean(0), "\nCovarianza:\n", S)
tr, det = np.trace(S), np.linalg.det(S)
l1 = tr / 2 + np.sqrt(tr ** 2 / 4 - det); l2 = tr / 2 - np.sqrt(tr ** 2 / 4 - det)
print(f"traza={tr:.2f}  det={det:.3f}  lambda1={l1:.4f}  lambda2={l2:.4f}")
print(f"varianza explicada por PC1 = {l1 / tr:.3f}")
val, vec = np.linalg.eigh(S)
print("vector propio de PC1:", vec[:, -1].round(4), " puntuaciones PC1:", (Z @ vec[:, -1]).round(3))
# %% [md] Lectura estadística
# %% estadistica
r = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])
print(f"correlación r = 3 / sqrt(2.5 x 3.8) = {r:.4f}")
R = np.corrcoef(X, rowvar=False)
lr = np.linalg.eigvalsh(R)[::-1]
print("valores propios de la matriz de correlación:", lr.round(4),
      " varianza explicada por PC1:", round(lr[0] / 2, 4))
# %% [md] Ejemplo con datos reales
# %% manual
import numpy as np
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
X, y = load_wine(return_X_y=True)
Z = StandardScaler().fit_transform(X)
S = np.cov(Z, rowvar=False)                       # matriz de covarianza 13x13
valores, vectores = np.linalg.eigh(S)
orden = valores.argsort()[::-1]
valores, vectores = valores[orden], vectores[:, orden]
print("Primeros valores propios:", valores[:4].round(3))
print("Varianza explicada:", (valores / valores.sum())[:4].round(3))
# %% sklearn
from sklearn.decomposition import PCA
pca = PCA().fit(Z)
print("sklearn:", pca.explained_variance_ratio_[:4].round(3))
acum = np.cumsum(pca.explained_variance_ratio_)
print("Componentes para 80 % y 95 %:", np.argmax(acum >= 0.80) + 1, np.argmax(acum >= 0.95) + 1)
# %% escala
pca_sin = PCA().fit(X)
print("Sin estandarizar, PC1 explica:", round(pca_sin.explained_variance_ratio_[0], 3),
      "(dominada por 'proline', varianza", round(X[:, 12].var(), 0), ")")
# %% digits
from sklearn.datasets import load_digits
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
Xd, yd = load_digits(return_X_y=True)             # 1797 imágenes de 8x8 = 64 variables
for k in [2, 10, 20, 40, 64]:
    m = make_pipeline(StandardScaler(), PCA(n_components=k), LogisticRegression(max_iter=3000))
    print(f"componentes={k:2d}  exactitud CV={cross_val_score(m, Xd, yd, cv=5).mean():.3f}")
# %% [nb]
import matplotlib.pyplot as plt
P = PCA(2).fit_transform(Z); plt.scatter(P[:, 0], P[:, 1], c=y); plt.xlabel("PC1"); plt.ylabel("PC2"); plt.show()
