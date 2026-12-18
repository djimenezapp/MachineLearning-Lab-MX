# %% [md] Máquinas de soporte vectorial
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
from sklearn.svm import SVC
x = np.array([[1.], [2.], [4.], [5.]]); y = np.array([-1, -1, 1, 1])
svm = SVC(kernel="linear", C=1e6).fit(x, y)
w, b = svm.coef_[0, 0], svm.intercept_[0]
print(f"w={w:.3f}  b={b:.3f}  frontera x={-b / w:.2f}  margen=2/|w|={2 / abs(w):.2f}")
print("Vectores de soporte:", svm.support_vectors_.ravel())
print("y_i (w x_i + b):", (y * (w * x.ravel() + b)).round(3))
# %% [md] Lectura estadística
# %% estadistica
# Comparar dos modelos en los MISMOS pliegues: prueba t pareada y prueba de permutación
from scipy import stats
from sklearn.datasets import make_moons
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
Xm, ym = make_moons(n_samples=400, noise=0.25, random_state=42)
cv = StratifiedKFold(10, shuffle=True, random_state=0)
a = cross_val_score(make_pipeline(StandardScaler(), SVC(kernel="linear")), Xm, ym, cv=cv)
r = cross_val_score(make_pipeline(StandardScaler(), SVC(kernel="rbf")), Xm, ym, cv=cv)
d = r - a
print("diferencias RBF - lineal por pliegue:", d.round(3))
t, p = stats.ttest_rel(r, a)
print(f"media={d.mean():.4f}  t={t:.2f}  p={p:.5f}")
rng = np.random.default_rng(0)
perm = [np.mean(d * rng.choice([-1, 1], d.size)) for _ in range(10000)]
print(f"p de permutación (signos al azar) = {np.mean(np.abs(perm) >= abs(d.mean())):.4f}")
# %% [md] Ejemplo con datos reales
# %% datos
import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split, GridSearchCV
X, y = make_moons(n_samples=400, noise=0.25, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
# %% kernels
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
for kernel in ["linear", "poly", "rbf"]:
    m = make_pipeline(StandardScaler(), SVC(kernel=kernel, C=1, degree=3))
    m.fit(X_tr, y_tr)
    print(f"kernel={kernel:6s} vectores de soporte={m[-1].n_support_.sum():3d}  "
          f"exactitud prueba={m.score(X_te, y_te):.3f}")
# %% malla
malla = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1, 10]}
busq = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")), malla, cv=5)
busq.fit(X_tr, y_tr)
print("Mejor combinación:", busq.best_params_, " CV:", round(busq.best_score_, 3))
print("Exactitud en prueba:", round(busq.score(X_te, y_te), 3))
# %% tabla
import pandas as pd
r = pd.DataFrame(busq.cv_results_).pivot(index="param_svc__C",
        columns="param_svc__gamma", values="mean_test_score")
print(r.round(3))
# %% [nb]
import matplotlib.pyplot as plt
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
Z = busq.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.contourf(xx, yy, Z, alpha=0.3); plt.scatter(X_te[:, 0], X_te[:, 1], c=y_te, s=15); plt.show()
