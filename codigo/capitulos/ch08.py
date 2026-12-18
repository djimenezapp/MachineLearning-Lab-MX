# %% [md] Regresión polinomial y regularización
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
x = np.array([-2., -1., 0., 1., 2.])
y = np.array([4.2, 0.8, 0.1, 1.1, 3.8])
for g in [1, 2]:
    c = np.polyfit(x, y, g)
    print(f"grado {g}: coeficientes {c.round(3)}  SCR={np.sum((y - np.polyval(c, x)) ** 2):.3f}")
# Ridge con una variable centrada, sin intercepto: b = Sxy / (Sxx + lambda)
xc, yc = x - x.mean(), y - y.mean()
z = x ** 2; zc = z - z.mean()
Sxy, Sxx = np.sum(zc * yc), np.sum(zc ** 2)
for lam in [0, 1, 10, 100]:
    print(f"lambda={lam:3d}: b = {Sxy:.2f} / ({Sxx:.0f} + {lam}) = {Sxy / (Sxx + lam):.4f}")
# %% [md] Lectura estadística
# %% estadistica
from scipy import stats
scr1 = np.sum((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2)   # modelo reducido (recta)
scr2 = np.sum((y - np.polyval(np.polyfit(x, y, 2), x)) ** 2)   # modelo completo (parábola)
gl1, gl2 = 1, len(x) - 3
F = ((scr1 - scr2) / gl1) / (scr2 / gl2)
print(f"F = (({scr1:.3f} - {scr2:.3f}) / {gl1}) / ({scr2:.3f} / {gl2}) = {F:.1f}")
print(f"p = {stats.f.sf(F, gl1, gl2):.4f}")
# %% [md] Ejemplo con datos reales
# %% datos
import numpy as np
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 1, 40))
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.25, x.size)   # datos simulados
x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.5, random_state=1)
# %% grados
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

for grado in [1, 3, 9, 15]:
    m = make_pipeline(PolynomialFeatures(grado), LinearRegression())
    m.fit(x_tr[:, None], y_tr)
    ecm_tr = mean_squared_error(y_tr, m.predict(x_tr[:, None]))
    ecm_te = mean_squared_error(y_te, m.predict(x_te[:, None]))
    print(f"grado {grado:2d}: ECM entrenamiento={ecm_tr:7.3f}  prueba={ecm_te:9.3f}")
# %% ridge
for alpha in [1e-6, 1e-3, 1e-1, 10]:
    m = make_pipeline(PolynomialFeatures(15), StandardScaler(), Ridge(alpha=alpha))
    m.fit(x_tr[:, None], y_tr)
    ecm_te = mean_squared_error(y_te, m.predict(x_te[:, None]))
    norma = np.linalg.norm(m[-1].coef_)
    print(f"alpha={alpha:8.0e}  ECM prueba={ecm_te:7.3f}  ||w||={norma:9.2f}")
# %% lasso
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LassoCV, RidgeCV
X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, Y_tr, Y_te = train_test_split(X, y, test_size=0.25, random_state=42)
alphas = np.logspace(-3, 2, 60)
lasso = make_pipeline(StandardScaler(), LassoCV(alphas=alphas, cv=5)).fit(X_tr, Y_tr)
ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas, cv=5)).fit(X_tr, Y_tr)
print("Lasso alpha:", round(lasso[-1].alpha_, 3), " Ridge alpha:", round(ridge[-1].alpha_, 3))
print("Coeficientes en cero (Lasso):", list(X.columns[lasso[-1].coef_ == 0]))
for n, m in [("Lasso", lasso), ("Ridge", ridge)]:
    print(n, "R2 prueba:", round(m.score(X_te, Y_te), 3))
# %% [nb]
import matplotlib.pyplot as plt
xs = np.linspace(0, 1, 200)
for g in [1, 3, 15]:
    m = make_pipeline(PolynomialFeatures(g), LinearRegression()).fit(x_tr[:, None], y_tr)
    plt.plot(xs, m.predict(xs[:, None]), label=f"grado {g}")
plt.scatter(x_tr, y_tr, c="k", s=15); plt.ylim(-2, 2); plt.legend(); plt.show()
