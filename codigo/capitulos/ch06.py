# %% [md] Regresión lineal simple
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
m2 = np.array([45, 60, 70, 85, 100, 120])          # superficie (m²)
precio = np.array([2.4, 2.5, 3.2, 3.3, 4.3, 4.6])  # precio (millones de pesos)
x_bar, y_bar = m2.mean(), precio.mean()
Sxy = np.sum((m2 - x_bar) * (precio - y_bar))
Sxx = np.sum((m2 - x_bar) ** 2)
b1 = Sxy / Sxx; b0 = y_bar - b1 * x_bar
print(f"x_media={x_bar:.2f}  y_media={y_bar:.4f}  Sxy={Sxy:.3f}  Sxx={Sxx:.2f}")
print(f"b1={b1:.5f}  b0={b0:.4f}")
pred = b0 + b1 * m2
print("residuos:", (precio - pred).round(3))
r2 = 1 - np.sum((precio - pred) ** 2) / np.sum((precio - y_bar) ** 2)
print(f"R2={r2:.4f}   predicción para 90 m²: {b0 + b1 * 90:.2f} millones")
# %% [md] Lectura estadística
# %% estadistica
from scipy import stats
n = len(m2)
res = precio - (b0 + b1 * m2)
s = np.sqrt(np.sum(res ** 2) / (n - 2))          # error estándar de la regresión
ee_b1 = s / np.sqrt(Sxx)                          # error estándar de la pendiente
t = b1 / ee_b1; gl = n - 2
p = 2 * stats.t.sf(abs(t), gl)
tc = stats.t.ppf(0.975, gl)
print(f"s={s:.4f}  EE(b1)={ee_b1:.5f}  t={t:.2f}  gl={gl}  p={p:.5f}")
print(f"t crítico (95 %)={tc:.3f}  IC95 b1: [{b1 - tc * ee_b1:.5f}, {b1 + tc * ee_b1:.5f}]")
x0 = 90; y0 = b0 + b1 * x0
ee_media = s * np.sqrt(1 / n + (x0 - x_bar) ** 2 / Sxx)
ee_pred = s * np.sqrt(1 + 1 / n + (x0 - x_bar) ** 2 / Sxx)
print(f"90 m²: IC95 de la media [{y0 - tc * ee_media:.2f}, {y0 + tc * ee_media:.2f}]  "
      f"intervalo de predicción [{y0 - tc * ee_pred:.2f}, {y0 + tc * ee_pred:.2f}]")
# %% [md] Ejemplo con datos reales
# %% datos
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

datos = load_diabetes(as_frame=True)
df = datos.frame                      # 442 pacientes, 10 variables + target
x = df["bmi"].to_numpy()              # índice de masa corporal (estandarizado)
y = df["target"].to_numpy()           # progresión de la enfermedad a un año
x_tr, x_te, y_tr, y_te = train_test_split(
    x, y, test_size=0.25, random_state=42)
print("Entrenamiento:", x_tr.shape[0], " Prueba:", x_te.shape[0])
print("Correlación bmi-target:", round(np.corrcoef(x, y)[0, 1], 3))
# %% formulas
# Estimadores de mínimos cuadrados (fórmulas cerradas)
x_bar, y_bar = x_tr.mean(), y_tr.mean()
b1 = np.sum((x_tr - x_bar) * (y_tr - y_bar)) / np.sum((x_tr - x_bar) ** 2)
b0 = y_bar - b1 * x_bar
print(f"b0 = {b0:.2f}   b1 = {b1:.2f}")
# %% sklearn
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

modelo = LinearRegression().fit(x_tr.reshape(-1, 1), y_tr)
print(f"sklearn: b0 = {modelo.intercept_:.2f}   b1 = {modelo.coef_[0]:.2f}")

for nombre, est in [("Referencia (media)", DummyRegressor()), ("Regresión", modelo)]:
    est.fit(x_tr.reshape(-1, 1), y_tr)
    pred = est.predict(x_te.reshape(-1, 1))
    print(f"{nombre:20s} MAE={mean_absolute_error(y_te, pred):6.2f} "
          f"RMSE={mean_squared_error(y_te, pred) ** 0.5:6.2f} "
          f"R2={r2_score(y_te, pred):6.3f}")
# %% residuos
pred = modelo.predict(x_te.reshape(-1, 1))
residuos = y_te - pred
print("Media de residuos:", round(residuos.mean(), 2))
print("Desv. estándar de residuos:", round(residuos.std(ddof=1), 2))
# %% [nb]
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(x_te, y_te, s=15); xs = np.linspace(x.min(), x.max(), 50)
ax[0].plot(xs, b0 + b1 * xs, "k"); ax[0].set_xlabel("bmi"); ax[0].set_ylabel("target")
ax[1].scatter(pred, residuos, s=15); ax[1].axhline(0, color="k")
ax[1].set_xlabel("Predicción"); ax[1].set_ylabel("Residuo"); plt.show()
