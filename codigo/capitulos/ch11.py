# %% [md] Árboles de decisión
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np, pandas as pd
datos = pd.DataFrame({
    "asistencia": ["alta", "alta", "alta", "alta", "alta", "baja", "baja", "baja", "baja", "baja"],
    "tareas":     ["sí", "sí", "sí", "sí", "no", "sí", "no", "no", "no", "sí"],
    "aprueba":    ["sí", "sí", "sí", "sí", "no", "sí", "no", "no", "no", "no"]})
def gini(s):
    p = s.value_counts(normalize=True); return 1 - (p ** 2).sum()
print("Gini del nodo raíz:", round(gini(datos.aprueba), 3))
for var in ["asistencia", "tareas"]:
    total = 0
    for valor, grupo in datos.groupby(var):
        g = gini(grupo.aprueba); total += len(grupo) / len(datos) * g
        print(f"  {var}={valor}: {grupo.aprueba.value_counts().to_dict()}  Gini={g:.3f}")
    print(f"{var}: Gini ponderado={total:.3f}  reducción={gini(datos.aprueba) - total:.3f}")
# %% [md] Lectura estadística
# %% estadistica
from scipy import stats
tabla = pd.crosstab(datos.tareas, datos.aprueba)
print(tabla)
chi2, p, gl, esperadas = stats.chi2_contingency(tabla, correction=False)
print("Frecuencias esperadas si fueran independientes:\n", esperadas.round(2))
print(f"chi2={chi2:.3f}  gl={gl}  p={p:.4f}")
print(f"Prueba exacta de Fisher: p={stats.fisher_exact(tabla).pvalue:.4f}")
# %% [md] Ejemplo con datos reales
# %% impureza
import numpy as np
def gini(conteos):
    p = np.asarray(conteos) / np.sum(conteos)
    return 1 - np.sum(p ** 2)
def entropia(conteos):
    p = np.asarray(conteos) / np.sum(conteos); p = p[p > 0]
    return -np.sum(p * np.log2(p))
# Nodo padre: 10 positivos y 10 negativos. División A: (8,2) y (2,8).
# División B: (10,6) y (0,4).
padre = [10, 10]
for nombre, hijos in [("A", [[8, 2], [2, 8]]), ("B", [[10, 6], [0, 4]])]:
    n = sum(map(sum, hijos))
    g = sum(sum(h) / n * gini(h) for h in hijos)
    e = sum(sum(h) / n * entropia(h) for h in hijos)
    print(f"División {nombre}: Gini ponderado={g:.3f}  ganancia de información="
          f"{entropia(padre) - e:.3f}")
# %% arbol
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
datos = load_breast_cancer()
X_tr, X_te, y_tr, y_te = train_test_split(
    datos.data, datos.target, test_size=0.25, stratify=datos.target, random_state=42)
arbol = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X_tr, y_tr)
print(export_text(arbol, feature_names=list(datos.feature_names), decimals=2))
# %% profundidad
from sklearn.model_selection import cross_val_score
for d in [1, 2, 3, 4, 6, 8, None]:
    a = DecisionTreeClassifier(max_depth=d, random_state=0)
    cv = cross_val_score(a, X_tr, y_tr, cv=5).mean()
    a.fit(X_tr, y_tr)
    print(f"max_depth={str(d):4s} hojas={a.get_n_leaves():2d}  "
          f"exactitud entrenamiento={a.score(X_tr, y_tr):.3f}  CV={cv:.3f}")
# %% poda
ruta = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(X_tr, y_tr)
mejor = max(ruta.ccp_alphas[:-1], key=lambda a: cross_val_score(
    DecisionTreeClassifier(ccp_alpha=a, random_state=0), X_tr, y_tr, cv=5).mean())
podado = DecisionTreeClassifier(ccp_alpha=mejor, random_state=0).fit(X_tr, y_tr)
print(f"ccp_alpha={mejor:.4f}  hojas={podado.get_n_leaves()}  "
      f"exactitud prueba={podado.score(X_te, y_te):.3f}")
# %% [nb]
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree
plt.figure(figsize=(12, 6)); plot_tree(arbol, feature_names=datos.feature_names,
    class_names=["maligno", "benigno"], filled=True); plt.show()
