# %% [md] K vecinos más cercanos (KNN)
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
# peso (g), diámetro (cm) -> fruta
X = np.array([[70, 5.0], [80, 5.5], [90, 5.8], [150, 7.0], [170, 7.5], [160, 7.8]])
fruta = np.array(["limón", "limón", "limón", "naranja", "naranja", "naranja"])
nuevo = np.array([115, 7.3])
d = np.sqrt(((X - nuevo) ** 2).sum(axis=1))
for xi, f, di in zip(X, fruta, d):
    print(f"{str(xi):12s} {f:8s} d={di:6.2f}")
orden = d.argsort()
for k in [1, 3]:
    v = fruta[orden[:k]]; print(f"k={k}: vecinos {v.tolist()}")
# Estandarizando con media y desviación de los seis ejemplos
mu, s = X.mean(0), X.std(0)
dz = np.sqrt((((X - mu) / s - (nuevo - mu) / s) ** 2).sum(axis=1))
print("Distancias estandarizadas:", dz.round(2), " k=3 ->", fruta[dz.argsort()[:3]].tolist())
# %% [md] Lectura estadística
# %% estadistica
from scipy import stats
z_peso = (115 - X[:, 0].mean()) / X[:, 0].std()
z_diam = (7.3 - X[:, 1].mean()) / X[:, 1].std()
print(f"puntuaciones z de la fruta nueva: peso={z_peso:.2f}  diámetro={z_diam:.2f}")
# Intervalo de confianza para una exactitud: 53 aciertos de 54 en prueba (cap. 10, k=15)
aciertos, m = 53, 54
ic = stats.binomtest(aciertos, m).proportion_ci(method="wilson")
print(f"exactitud={aciertos / m:.3f}  IC95 (Wilson)=[{ic.low:.3f}, {ic.high:.3f}]")
# %% [md] Ejemplo con datos reales
# %% datos
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
X, y = load_wine(return_X_y=True, as_frame=True)
print(X.shape, "clases:", np.bincount(y))
print(X[["alcohol", "magnesium", "proline"]].describe().loc[["min", "max"]].round(1))
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)
# %% escala
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sin_escala = KNeighborsClassifier(n_neighbors=5)
con_escala = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
for nombre, m in [("Sin escalar", sin_escala), ("Estandarizado", con_escala)]:
    s = cross_val_score(m, X_tr, y_tr, cv=5)
    print(f"{nombre:14s} exactitud CV = {s.mean():.3f} ± {s.std():.3f}")
# %% k
for k in [1, 3, 5, 9, 15, 25, 41]:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    print(f"k={k:2d}  exactitud CV = {cross_val_score(m, X_tr, y_tr, cv=5).mean():.3f}")
# %% final
final = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
final.fit(X_tr, y_tr)
print("Exactitud en prueba (k=15):", round(final.score(X_te, y_te), 3))
# %% [nb]
import matplotlib.pyplot as plt
ks = range(1, 60, 2)
plt.plot(ks, [cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)),
                              X_tr, y_tr, cv=5).mean() for k in ks], "o-")
plt.xlabel("k"); plt.ylabel("Exactitud CV"); plt.show()
