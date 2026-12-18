# %% [md] Regresión logística
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
horas = np.array([1, 2, 3, 4, 5, 6, 7, 8])
aprobo = np.array([0, 0, 0, 1, 0, 1, 1, 1])
w, b = 1.0, -4.5                                     # parámetros propuestos
z = w * horas + b; p = 1 / (1 + np.exp(-z))
for h, zz, pp, yy in zip(horas, z, p, aprobo):
    print(f"horas={h}  z={zz:5.1f}  p={pp:.3f}  y={yy}")
ll = -np.mean(aprobo * np.log(p) + (1 - aprobo) * np.log(1 - p))
print(f"log-loss con w=1, b=-4.5: {ll:.4f}")
from sklearn.linear_model import LogisticRegression
m = LogisticRegression(C=1e6).fit(horas.reshape(-1, 1), aprobo)    # casi sin regularizar
w2, b2 = m.coef_[0, 0], m.intercept_[0]
print(f"Ajuste: w={w2:.3f}  b={b2:.3f}  p=0.5 en horas={-b2 / w2:.2f}")
print("P(aprobar | 6 horas) =", round(m.predict_proba([[6]])[0, 1], 3))
# %% [md] Lectura estadística
# %% estadistica
import statsmodels.api as sm
logit = sm.Logit(aprobo, sm.add_constant(horas.astype(float))).fit(disp=0)
w_, ee = logit.params[1], logit.bse[1]
print(f"w={w_:.3f}  EE={ee:.3f}  z={w_ / ee:.2f}  p={logit.pvalues[1]:.3f}")
print(f"Razón de momios por hora: {np.exp(w_):.2f}  IC95: [{np.exp(w_ - 1.96 * ee):.2f}, "
      f"{np.exp(w_ + 1.96 * ee):.2f}]")
print(f"Devianza del modelo={-2 * logit.llf:.3f}  del modelo nulo={-2 * logit.llnull:.3f}  "
      f"prueba de razón de verosimilitud p={logit.llr_pvalue:.4f}")
# %% [md] Ejemplo con datos reales
# %% datos
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
X, y = load_breast_cancer(return_X_y=True)   # y=1: benigno, y=0: maligno
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
print("Casos:", X.shape, " proporción benignos:", round(y.mean(), 3))
# %% modelo
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
modelo.fit(X_tr, y_tr)
p = modelo.predict_proba(X_te)[:, 1]          # P(y = 1 | x)
pred = (p >= 0.5).astype(int)
print("Primeras probabilidades:", p[:5].round(3))
# %% metricas
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, log_loss)
print(confusion_matrix(y_te, pred))
print(f"Exactitud={accuracy_score(y_te, pred):.3f}  "
      f"Precisión={precision_score(y_te, pred):.3f}  "
      f"Sensibilidad={recall_score(y_te, pred):.3f}  F1={f1_score(y_te, pred):.3f}")
print(f"AUC-ROC={roc_auc_score(y_te, p):.3f}  Log-loss={log_loss(y_te, p):.3f}")
# %% umbral
# Si el costo de no detectar un tumor maligno (clase 0) es alto, se exige más
# certeza para declarar 'benigno'.
for u in [0.5, 0.8, 0.95]:
    pr = (p >= u).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pr).ravel()
    print(f"umbral {u:.2f}: malignos clasificados como benignos = {fp:2d}, "
          f"benignos enviados a revisión = {fn:2d}")
# %% [nb]
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay
RocCurveDisplay.from_predictions(y_te, p); plt.show()
