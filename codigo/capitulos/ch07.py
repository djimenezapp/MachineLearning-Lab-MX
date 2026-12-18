# %% [md] Regresión lineal múltiple
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
# m², antigüedad (años) -> precio (millones)
X = np.array([[50, 20], [60, 5], [75, 15], [90, 2], [110, 10]])
y = np.array([2.2, 3.0, 3.1, 4.3, 4.6])
A = np.column_stack([np.ones(len(X)), X])          # columna de unos
print("X^T X =\n", A.T @ A)
print("X^T y =", (A.T @ y).round(2))
beta = np.linalg.solve(A.T @ A, A.T @ y)
print("beta (b0, b_m2, b_antig) =", beta.round(4))
print("Predicción: 80 m², 8 años ->", round(beta @ [1, 80, 8], 2), "millones")
# %% [md] Lectura estadística
# %% estadistica
import statsmodels.api as sm
ols = sm.OLS(y, sm.add_constant(X)).fit()
print(ols.summary(xname=["const", "m2", "antig"], yname="precio").tables[1])
print(f"R2={ols.rsquared:.4f}  R2 ajustado={ols.rsquared_adj:.4f}  gl residuales={int(ols.df_resid)}")
# %% [md] Ejemplo con datos reales
# %% datos
import numpy as np, pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42)
print(X.columns.tolist())
# %% normales
# Ecuaciones normales: (X^T X) beta = X^T y, con columna de unos
A = np.column_stack([np.ones(len(X_tr)), X_tr.to_numpy()])
beta = np.linalg.solve(A.T @ A, A.T @ y_tr.to_numpy())
print("Intercepto:", round(beta[0], 2))
print(pd.Series(beta[1:], index=X.columns).round(1).to_string())
# %% evaluacion
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import cross_val_score

modelo = LinearRegression().fit(X_tr, y_tr)
print("¿Coinciden?", np.allclose(modelo.coef_, beta[1:]))
pred = modelo.predict(X_te)
print(f"Prueba: R2 = {r2_score(y_te, pred):.3f}  "
      f"RMSE = {mean_squared_error(y_te, pred) ** 0.5:.2f}")
cv = cross_val_score(LinearRegression(), X_tr, y_tr, cv=5, scoring="r2")
print("R2 en validación cruzada (5):", cv.round(3), "media", round(cv.mean(), 3))
# %% colinealidad
# Factor de inflación de la varianza: VIF_j = 1 / (1 - R2_j)
vif = {}
for col in X.columns:
    otras = X_tr.drop(columns=col)
    r2 = LinearRegression().fit(otras, X_tr[col]).score(otras, X_tr[col])
    vif[col] = 1 / (1 - r2)
print(pd.Series(vif).round(1).sort_values(ascending=False).head(4).to_string())
# %% [nb]
import matplotlib.pyplot as plt
plt.scatter(y_te, pred, s=15); plt.plot([25, 350], [25, 350], "k--")
plt.xlabel("Valor real"); plt.ylabel("Predicción"); plt.show()
