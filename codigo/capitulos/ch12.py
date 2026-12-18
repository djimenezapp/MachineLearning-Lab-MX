# %% [md] Random Forest y otros ensambles
# %% [md] Ejemplo básico (a mano)
# %% basico
from math import comb
p = 0.7                      # exactitud de cada clasificador independiente
for B in [1, 3, 5, 11, 25]:
    mayoria = sum(comb(B, k) * p ** k * (1 - p) ** (B - k) for k in range(B // 2 + 1, B + 1))
    print(f"{B:2d} clasificadores: P(acierta la mayoría) = {mayoria:.3f}")
import numpy as np
rng = np.random.default_rng(3)
muestra = rng.integers(1, 9, 8)          # bootstrap de las filas 1..8
print("Muestra bootstrap:", sorted(muestra.tolist()), " fuera de la bolsa (OOB):",
      sorted(set(range(1, 9)) - set(muestra.tolist())))
# %% [md] Lectura estadística
# %% estadistica
# Bootstrap: intervalo de confianza para la exactitud media de 5 pliegues
exactitudes = np.array([0.95, 0.93, 0.97, 0.94, 0.96])
rng = np.random.default_rng(0)
medias = [rng.choice(exactitudes, 5, replace=True).mean() for _ in range(10000)]
print(f"media={exactitudes.mean():.3f}  EE bootstrap={np.std(medias, ddof=1):.4f}  "
      f"IC95 percentil=[{np.percentile(medias, 2.5):.3f}, {np.percentile(medias, 97.5):.3f}]")
print(f"EE clásico s/sqrt(n) = {exactitudes.std(ddof=1) / np.sqrt(5):.4f}")
# %% [md] Ejemplo con datos reales
# %% datos
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
datos = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(
    datos.data, datos.target, test_size=0.25, stratify=datos.target, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
# %% comparacion
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (BaggingClassifier, RandomForestClassifier,
                              AdaBoostClassifier, GradientBoostingClassifier)
modelos = {
    "Árbol": DecisionTreeClassifier(random_state=0),
    "Bagging (100 árboles)": BaggingClassifier(DecisionTreeClassifier(),
                                               n_estimators=100, random_state=0),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=0),
    "AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=0),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
}
for nombre, m in modelos.items():
    s = cross_val_score(m, X_tr, y_tr, cv=cv)
    print(f"{nombre:22s} exactitud CV = {s.mean():.3f} ± {s.std():.3f}")
# %% oob
rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0)
rf.fit(X_tr, y_tr)
print("Exactitud OOB:", round(rf.oob_score_, 3), " prueba:", round(rf.score(X_te, y_te), 3))
imp = sorted(zip(rf.feature_importances_, datos.feature_names), reverse=True)[:5]
for v, n in imp:
    print(f"{n:22s} {v:.3f}")
# %% permutacion
from sklearn.inspection import permutation_importance
r = permutation_importance(rf, X_te, y_te, n_repeats=20, random_state=0)
orden = r.importances_mean.argsort()[::-1][:5]
for i in orden:
    print(f"{datos.feature_names[i]:22s} {r.importances_mean[i]:.4f}")
# %% arboles
for n in [1, 10, 50, 300]:
    m = RandomForestClassifier(n_estimators=n, random_state=0)
    print(f"n_estimators={n:3d}  CV={cross_val_score(m, X_tr, y_tr, cv=cv).mean():.3f}")
# %% [nb]
import matplotlib.pyplot as plt
v, n = zip(*imp); plt.barh(n[::-1], v[::-1]); plt.xlabel("Importancia (impureza)"); plt.show()
