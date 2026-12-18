# %% [md] Redes neuronales convolucionales
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
img = np.array([[0, 0, 1, 1, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 1, 1, 0],
                [0, 0, 1, 1, 0]])
K = np.array([[-1, 1], [-1, 1]])          # detecta paso de oscuro (izq.) a claro (der.)
S = np.array([[np.sum(img[i:i + 2, j:j + 2] * K) for j in range(4)] for i in range(4)])
print("Mapa 4x4:\n", S)
R = np.maximum(S, 0); print("ReLU:\n", R)
P = R.reshape(2, 2, 2, 2).max(axis=(1, 3)); print("Max-pooling 2x2:\n", P)
# %% [md] Lectura estadística
# %% estadistica
from scipy import stats
# Intervalos de Wilson para las exactitudes del capítulo (450 imágenes de prueba)
for nombre, acc in [("CNN", 0.971), ("Logística", 0.962)]:
    k = round(acc * 450); ic = stats.binomtest(k, 450).proportion_ci(method="wilson")
    print(f"{nombre:9s} {k}/450  IC95=[{ic.low:.3f}, {ic.high:.3f}]")
# %% [md] Ejemplo con datos reales
# %% convolucion
import numpy as np
from sklearn.datasets import load_digits
digitos = load_digits()
img = digitos.images[0] / 16                               # un "0" de 8x8
borde_v = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])   # detector de bordes verticales
def conv2d(x, k):                                          # correlación 'valid', paso 1
    H, W = x.shape; kh, kw = k.shape
    return np.array([[np.sum(x[i:i + kh, j:j + kw] * k) for j in range(W - kw + 1)]
                     for i in range(H - kh + 1)])
mapa = conv2d(img, borde_v)
print("Tamaño de entrada:", img.shape, " mapa de activación:", mapa.shape)
print(mapa.round(1))
# %% cnn
# CNN mínima en NumPy: conv(16 filtros 3x3) -> ReLU -> max-pool 2x2 -> densa(10) -> softmax
from sklearn.model_selection import train_test_split
X = digitos.images / 16.0; y = digitos.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
rng = np.random.default_rng(0)
F = 16
K = rng.normal(0, np.sqrt(2 / 9), (F, 3, 3)); bk = np.zeros(F)
W = rng.normal(0, np.sqrt(1 / (F * 9)), (F * 9, 10)); b = np.zeros(10)
def parches(X):                                   # (n, 6, 6, 9): ventanas 3x3
    return np.stack([X[:, i:i + 6, j:j + 6] for i in range(3) for j in range(3)], axis=-1)
def adelante(X):
    P = parches(X)
    Z = np.einsum("nhwk,fk->nhwf", P, K.reshape(F, 9)) + bk          # (n,6,6,F)
    A = np.maximum(0, Z)
    Ar = A.reshape(len(X), 3, 2, 3, 2, F)
    M = Ar.max(axis=(2, 4))                                          # max-pool -> (n,3,3,F)
    S = M.reshape(len(X), -1) @ W + b
    S = S - S.max(1, keepdims=True); Pr = np.exp(S); Pr /= Pr.sum(1, keepdims=True)
    return P, Z, Ar, M, Pr
eta, lote = 0.05, 32
for epoca in range(1, 31):
    orden = rng.permutation(len(X_tr))
    for ini in range(0, len(orden), lote):
        idx = orden[ini:ini + lote]; xb, yb = X_tr[idx], y_tr[idx]; n = len(idx)
        P, Z, Ar, M, Pr = adelante(xb)
        dS = Pr.copy(); dS[np.arange(n), yb] -= 1; dS /= n
        dW = M.reshape(n, -1).T @ dS; db = dS.sum(0)
        dM = (dS @ W.T).reshape(M.shape)
        masc = (Ar == M[:, :, None, :, None, :])                      # dónde estuvo el máximo
        dA = (masc * dM[:, :, None, :, None, :]).reshape(Z.shape)
        dZ = dA * (Z > 0)
        dK = np.einsum("nhwf,nhwk->fk", dZ, P).reshape(F, 3, 3); dbk = dZ.sum((0, 1, 2))
        K -= eta * dK; bk -= eta * dbk; W -= eta * dW; b -= eta * db
    if epoca % 10 == 0:                    # seguimiento solo con entrenamiento
        acc = (adelante(X_tr)[-1].argmax(1) == y_tr).mean()
        print(f"época {epoca:2d}  exactitud entrenamiento={acc:.3f}")
print("Exactitud en prueba (una sola vez, al final):",
      round((adelante(X_te)[-1].argmax(1) == y_te).mean(), 3))
print("Parámetros de la CNN:", K.size + bk.size + W.size + b.size)
# %% comparacion
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression(max_iter=3000).fit(X_tr.reshape(len(X_tr), -1), y_tr)
print("Regresión logística (65 x 10 = 650 parámetros):",
      round(lr.score(X_te.reshape(len(X_te), -1), y_te), 3))
# %% pytorch
# La misma arquitectura con PyTorch (preinstalado en Google Colab)
try:
    import torch, torch.nn as nn
    torch.manual_seed(0)
    red = nn.Sequential(nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(16 * 3 * 3, 10))
    Xt = torch.tensor(X_tr, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y_tr)
    opt = torch.optim.SGD(red.parameters(), lr=0.05)
    for epoca in range(30):
        for idx in torch.randperm(len(Xt)).split(32):
            opt.zero_grad()
            nn.functional.cross_entropy(red(Xt[idx]), yt[idx]).backward()
            opt.step()
    with torch.no_grad():
        pred = red(torch.tensor(X_te, dtype=torch.float32).unsqueeze(1)).argmax(1)
    print("Exactitud PyTorch:", (pred.numpy() == y_te).mean().round(3))
except ImportError:
    print("PyTorch no está instalado en este entorno; ejecute esta celda en Google Colab.")
