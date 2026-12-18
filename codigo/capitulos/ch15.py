# %% [md] Evaluación y optimización de modelos
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
real = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
pred = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])
print(confusion_matrix(real, pred))
print(f"exactitud={accuracy_score(real, pred):.2f}  precisión={precision_score(real, pred):.2f}  "
      f"sensibilidad={recall_score(real, pred):.2f}  F1={f1_score(real, pred):.2f}")
from sklearn.model_selection import KFold
for i, (tr, va) in enumerate(KFold(5).split(np.arange(10)), 1):
    print(f"pliegue {i}: validación={(va + 1).tolist()}  entrenamiento={(tr + 1).tolist()}")
# %% [md] Lectura estadística
# %% estadistica
from scipy import stats
from math import comb
# 1) Intervalo de confianza de la exactitud del ejemplo básico (8 de 10)
ic = stats.binomtest(8, 10).proportion_ci(method="wilson")
print(f"exactitud 0.80  IC95 Wilson=[{ic.low:.3f}, {ic.high:.3f}]")
# 2) Prueba de McNemar: dos modelos sobre los mismos 200 casos
#    b = casos que solo acierta A, c = casos que solo acierta B
b, c = 15, 5
p = sum(comb(b + c, k) for k in range(0, min(b, c) + 1)) * 2 / 2 ** (b + c)
print(f"McNemar exacta: b={b}, c={c}, p={min(p, 1):.4f}")
# 3) Pruebas múltiples: probar 20 configuraciones al azar con alfa=0.05
alfa, m = 0.05, 20
print(f"P(al menos un falso positivo) = 1-(1-{alfa})^{m} = {1 - (1 - alfa) ** m:.3f}  "
      f"umbral de Bonferroni = {alfa / m:.4f}")
# 4) Tamaño de prueba para estimar una exactitud de ~0.90 con margen ±0.02 (95 %)
p0, e = 0.90, 0.02
print(f"n necesario = 1.96^2 p(1-p)/e^2 = {1.96 ** 2 * p0 * (1 - p0) / e ** 2:.0f} casos")
# %% [md] Ejemplo con datos reales
# %% fuga
# Fuga de información: seleccionar variables ANTES de la validación cruzada
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
rng = np.random.default_rng(0)
X = rng.normal(size=(100, 5000))             # ruido puro
y = rng.integers(0, 2, 100)                  # etiquetas al azar
cv = StratifiedKFold(5, shuffle=True, random_state=0)
X_sel = SelectKBest(f_classif, k=20).fit_transform(X, y)      # ¡incorrecto!
mal = cross_val_score(LogisticRegression(max_iter=1000), X_sel, y, cv=cv).mean()
bien = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20),
                       LogisticRegression(max_iter=1000)), X, y, cv=cv).mean()
print(f"Selección fuera del pipeline: {mal:.3f}   dentro del pipeline: {bien:.3f}")
# %% anidada
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
pipe = make_pipeline(StandardScaler(), SVC())
malla = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.001, 0.01, 0.1]}
interna = GridSearchCV(pipe, malla, cv=StratifiedKFold(5, shuffle=True, random_state=1))
externa = cross_val_score(interna, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=2))
interna.fit(X_tr, y_tr)
print("Mejor CV interna:", round(interna.best_score_, 3), interna.best_params_)
print("Estimación anidada:", externa.round(3), "media", round(externa.mean(), 3))
print("Prueba final:", round(interna.score(X_te, y_te), 3))
# %% desbalance
from sklearn.datasets import make_classification
from sklearn.metrics import balanced_accuracy_score, f1_score, average_precision_score
Xd, yd = make_classification(n_samples=4000, weights=[0.97], flip_y=0, class_sep=0.8,
                             random_state=0)
Xa, Xb, ya, yb = train_test_split(Xd, yd, test_size=0.3, stratify=yd, random_state=0)
for nombre, m in [("sin pesos", LogisticRegression(max_iter=1000)),
                  ("class_weight='balanced'", LogisticRegression(max_iter=1000,
                                                              class_weight="balanced"))]:
    m.fit(Xa, ya); pr = m.predict(Xb)
    print(f"{nombre:24s} exactitud={m.score(Xb, yb):.3f}  "
          f"exactitud balanceada={balanced_accuracy_score(yb, pr):.3f}  "
          f"F1={f1_score(yb, pr):.3f}  AP={average_precision_score(yb, m.decision_function(Xb)):.3f}")
print("Proporción de la clase minoritaria:", round(yb.mean(), 3))
# %% curva
from sklearn.model_selection import learning_curve
tam, tr, va = learning_curve(make_pipeline(StandardScaler(), SVC()), X_tr, y_tr,
                             train_sizes=[0.1, 0.25, 0.5, 1.0], cv=5)
for n, a, b in zip(tam, tr.mean(1), va.mean(1)):
    print(f"n={n:3d}  entrenamiento={a:.3f}  validación={b:.3f}")
