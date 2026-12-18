# %% [md] Redes neuronales multicapa
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
escalon = lambda z: (z > 0).astype(int)
W1 = np.array([[1, 1], [1, 1]]); b1 = np.array([-0.5, -1.5])    # h1 = OR, h2 = AND
W2 = np.array([1, -1]); b2 = -0.5                                 # y = h1 AND NOT h2
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for x in X:
    z1 = W1 @ x + b1; h = escalon(z1); z2 = W2 @ h + b2
    print(f"x={x}  z1={z1}  h={h}  z2={z2:4.1f}  salida={int(z2 > 0)}")
# %% [md] Lectura estadística
# %% estadistica
# Variabilidad por la semilla: 10 entrenamientos del mismo MLP en el problema XOR ruidoso
from scipy import stats
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(0)
Xr = rng.integers(0, 2, (200, 2)) + rng.normal(0, 0.15, (200, 2))
yr = (np.round(Xr[:, 0]).astype(int) ^ np.round(Xr[:, 1]).astype(int))
Xa, Xb, ya, yb = train_test_split(Xr, yr, test_size=0.5, random_state=0)
acc = np.array([MLPClassifier((4,), max_iter=3000, random_state=s).fit(Xa, ya).score(Xb, yb)
                for s in range(10)])
m, s = acc.mean(), acc.std(ddof=1); tc = stats.t.ppf(0.975, 9)
print("exactitudes:", acc.round(2))
print(f"media={m:.3f}  desv={s:.3f}  IC95 t=[{m - tc * s / np.sqrt(10):.3f}, {m + tc * s / np.sqrt(10):.3f}]")
# %% [md] Ejemplo con datos reales
# %% xor
import numpy as np
from sklearn.neural_network import MLPClassifier
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); y = np.array([0, 1, 1, 0])
red = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh", solver="lbfgs",
                    random_state=1, max_iter=2000).fit(X, y)
print("XOR con 4 neuronas ocultas:", red.predict(X), " probabilidades:",
      red.predict_proba(X)[:, 1].round(3))
print("Parámetros:", sum(w.size for w in red.coefs_) + sum(b.size for b in red.intercepts_))
# %% digits
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
Xd, yd = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(Xd, yd, test_size=0.25, stratify=yd, random_state=42)
modelos = {
    "Logística": LogisticRegression(max_iter=3000),
    "MLP (64)": MLPClassifier((64,), max_iter=500, early_stopping=True, random_state=0),
    "MLP (128, 64)": MLPClassifier((128, 64), max_iter=500, early_stopping=True, random_state=0),
}
for nombre, m in modelos.items():
    p = make_pipeline(StandardScaler(), m).fit(X_tr, y_tr)
    print(f"{nombre:14s} exactitud prueba = {p.score(X_te, y_te):.3f}")
# %% regularizacion
for alpha in [1e-4, 1e-2, 1, 10]:
    p = make_pipeline(StandardScaler(), MLPClassifier((128, 64), alpha=alpha, max_iter=500,
                      early_stopping=True, random_state=0)).fit(X_tr, y_tr)
    print(f"alpha={alpha:7.4f}  entrenamiento={p.score(X_tr, y_tr):.3f}  prueba={p.score(X_te, y_te):.3f}  "
          f"épocas={p[-1].n_iter_}")
# %% [nb]
import matplotlib.pyplot as plt
m = make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=500, early_stopping=True, random_state=0)).fit(X_tr, y_tr)
plt.plot(m[-1].loss_curve_, label="pérdida"); plt.plot(m[-1].validation_scores_, label="exactitud validación"); plt.legend(); plt.show()
