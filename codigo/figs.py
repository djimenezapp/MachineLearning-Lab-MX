import os, numpy as np, matplotlib
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # raíz del repositorio
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
N, S, L, A = "#17394D", "#5E8196", "#A9BFCC", "#C8893A"
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#444",
    "axes.prop_cycle": matplotlib.cycler(color=[N, A, S, L]), "savefig.bbox": "tight",
    "legend.frameon": False})
from matplotlib.colors import ListedColormap
CM = ListedColormap(["#DCE6EC", "#F3E3CC"]); CM3 = ListedColormap([N, A, S])
def save(f, n): f.savefig(f"libro/figuras/{n}.pdf"); plt.close(f)
def frontera(ax, m, X, pad=0.5, n=300):
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min()-pad, X[:, 0].max()+pad, n),
                         np.linspace(X[:, 1].min()-pad, X[:, 1].max()+pad, n))
    ax.contourf(xx, yy, m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape), cmap=CM, alpha=1)
from sklearn.datasets import *
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
# 1.1 IA
f, ax = plt.subplots(figsize=(4.6, 2.8))
for (w, h, y0, t, c) in [(4.4, 2.6, 0, "Inteligencia artificial", "#E8EEF2"),
                         (3.0, 1.75, -0.38, "Machine learning", "#C9D6DE"),
                         (1.6, 0.9, -0.73, "Aprendizaje\nprofundo", "#8FA8B8")]:
    ax.add_patch(Ellipse((0, y0), w, h, fc=c, ec=N, lw=1))
ax.text(0, 1.0, "Inteligencia artificial", ha="center", color=N, weight="bold")
ax.text(0, 0.25, "Machine learning", ha="center", color=N, weight="bold")
ax.text(0, -0.75, "Aprendizaje\nprofundo", ha="center", va="center", color="white", weight="bold")
ax.set_xlim(-2.3, 2.3); ax.set_ylim(-1.35, 1.35); ax.axis("off"); save(f, "f01_ia")
# 1.2 lunas
X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
m = LogisticRegression(max_iter=1000).fit(Xa, ya)
f, ax = plt.subplots(figsize=(5, 3.2)); frontera(ax, m, X)
ax.scatter(*Xb[yb == 0].T, c=N, s=18, label="Clase real 0"); ax.scatter(*Xb[yb == 1].T, c=A, marker="^", s=20, label="Clase real 1")
ax.set_xlabel("Característica 1"); ax.set_ylabel("Característica 2"); ax.legend(loc="upper right"); save(f, "f01_lunas")
# 6 regresión simple
d = load_diabetes(as_frame=True).frame; x, yv = d["bmi"].values, d["target"].values
xa, xb, ya, yb = train_test_split(x, yv, test_size=0.25, random_state=42)
lr = LinearRegression().fit(xa[:, None], ya); pr = lr.predict(xb[:, None])
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
ax[0].scatter(xa, ya, s=8, c=L, label="entrenamiento"); ax[0].scatter(xb, yb, s=10, c=N, label="prueba")
xs = np.linspace(x.min(), x.max(), 10); ax[0].plot(xs, lr.predict(xs[:, None]), c=A, lw=2)
ax[0].set_xlabel("bmi (estandarizado)"); ax[0].set_ylabel("Progresión (target)"); ax[0].legend(fontsize=7)
ax[1].scatter(pr, yb - pr, s=10, c=N); ax[1].axhline(0, c=A); ax[1].set_xlabel("Predicción"); ax[1].set_ylabel("Residuo")
save(f, "f06_simple")
# 7 múltiple
Xd, yd = load_diabetes(return_X_y=True, as_frame=True)
Xa, Xb, ya, yb = train_test_split(Xd, yd, test_size=0.25, random_state=42)
m = LinearRegression().fit(Xa, ya)
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
ax[0].scatter(yb, m.predict(Xb), s=10, c=N); ax[0].plot([25, 340], [25, 340], "--", c=A)
ax[0].set_xlabel("Valor real"); ax[0].set_ylabel("Predicción")
C = np.corrcoef(Xd.values, rowvar=False); im = ax[1].imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax[1].set_xticks(range(10), Xd.columns, rotation=90, fontsize=7); ax[1].set_yticks(range(10), Xd.columns, fontsize=7)
f.colorbar(im, ax=ax[1], shrink=0.8); ax[1].set_title("Correlaciones", fontsize=9); save(f, "f07_multiple")
# 8 polinomial + lasso path
rng = np.random.default_rng(0); xx = np.sort(rng.uniform(0, 1, 40)); yy = np.sin(2*np.pi*xx) + rng.normal(0, .25, 40)
xa, xb, ya, yb = train_test_split(xx, yy, test_size=0.5, random_state=1)
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6)); xs = np.linspace(0, 1, 300)
for g, c in [(1, S), (3, N), (15, A)]:
    mm = make_pipeline(PolynomialFeatures(g), LinearRegression()).fit(xa[:, None], ya)
    ax[0].plot(xs, mm.predict(xs[:, None]), c=c, label=f"grado {g}")
ax[0].scatter(xa, ya, s=12, c="k", zorder=3); ax[0].set_ylim(-2, 2); ax[0].legend(fontsize=7); ax[0].set_xlabel("x"); ax[0].set_ylabel("y")
Z = StandardScaler().fit_transform(Xa); al = np.logspace(-2, 1.6, 60)
co = np.array([Lasso(alpha=a, max_iter=10000).fit(Z, ya.values if hasattr(ya,'values') else ya).coef_ for a in al]) if False else None
Xa2, Xb2, ya2, yb2 = train_test_split(Xd, yd, test_size=0.25, random_state=42); Z = StandardScaler().fit_transform(Xa2)
co = np.array([Lasso(alpha=a, max_iter=10000).fit(Z, ya2).coef_ for a in al])
for j in range(10): ax[1].plot(al, co[:, j], lw=1, c=[N, A, S, L][j % 4])
ax[1].set_xscale("log"); ax[1].set_xlabel(r"$\lambda$ (alpha)"); ax[1].set_ylabel("Coeficiente"); ax[1].set_title("Trayectoria Lasso", fontsize=9)
save(f, "f08_poly")
# 9 logística
from sklearn.metrics import roc_curve, roc_auc_score
Xc, yc = load_breast_cancer(return_X_y=True)
Xa, Xb, ya, yb = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=42)
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xa, ya); p = m.predict_proba(Xb)[:, 1]
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6)); z = np.linspace(-6, 6, 200)
ax[0].plot(z, 1/(1+np.exp(-z)), c=N, lw=2); ax[0].axhline(.5, ls=":", c=S); ax[0].set_xlabel(r"$z=\mathbf{w}^\top\mathbf{x}+b$"); ax[0].set_ylabel(r"$\sigma(z)$")
fp, tp, _ = roc_curve(yb, p); ax[1].plot(fp, tp, c=N, lw=2, label=f"AUC = {roc_auc_score(yb, p):.3f}"); ax[1].plot([0, 1], [0, 1], "--", c=L)
ax[1].set_xlabel("Tasa de falsos positivos"); ax[1].set_ylabel("Sensibilidad"); ax[1].legend(loc="lower right"); save(f, "f09_logistica")
# 10 KNN
from sklearn.neighbors import KNeighborsClassifier
Xw, yw = load_wine(return_X_y=True); Xa, Xb, ya, yb = train_test_split(Xw, yw, test_size=0.3, stratify=yw, random_state=42)
ks = list(range(1, 62, 2)); tr, cv = [], []
for k in ks:
    mm = make_pipeline(StandardScaler(), KNeighborsClassifier(k)); cv.append(cross_val_score(mm, Xa, ya, cv=5).mean()); tr.append(mm.fit(Xa, ya).score(Xa, ya))
f, ax = plt.subplots(figsize=(5, 2.5)); ax.plot(ks, tr, "o-", ms=3, c=L, label="entrenamiento"); ax.plot(ks, cv, "o-", ms=3, c=N, label="validación cruzada")
ax.set_xlabel("k (número de vecinos)"); ax.set_ylabel("Exactitud"); ax.legend(); save(f, "f10_knn")
# 11 impureza y profundidad
from sklearn.tree import DecisionTreeClassifier
pp = np.linspace(1e-6, 1-1e-6, 200)
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
ax[0].plot(pp, 1-pp**2-(1-pp)**2, c=N, label="Gini"); ax[0].plot(pp, -(pp*np.log2(pp)+(1-pp)*np.log2(1-pp)), c=A, label="Entropía")
ax[0].plot(pp, 1-np.maximum(pp, 1-pp), c=S, label="Error de clasificación"); ax[0].set_xlabel("p (proporción de la clase 1)"); ax[0].legend(fontsize=7)
Xa, Xb, ya, yb = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=42); ds = range(1, 11); tr, cv = [], []
for dd in ds:
    a = DecisionTreeClassifier(max_depth=dd, random_state=0); cv.append(cross_val_score(a, Xa, ya, cv=5).mean()); tr.append(a.fit(Xa, ya).score(Xa, ya))
ax[1].plot(ds, tr, "o-", ms=3, c=L, label="entrenamiento"); ax[1].plot(ds, cv, "o-", ms=3, c=N, label="validación cruzada"); ax[1].set_xlabel("max_depth"); ax[1].set_ylabel("Exactitud"); ax[1].legend(fontsize=7)
save(f, "f11_arbol")
# 12 RF importancias
from sklearn.ensemble import RandomForestClassifier
dat = load_breast_cancer(); rf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xa, ya)
o = rf.feature_importances_.argsort()[::-1][:10]
f, ax = plt.subplots(figsize=(5, 2.8)); ax.barh([dat.feature_names[i] for i in o][::-1], rf.feature_importances_[o][::-1], color=N)
ax.set_xlabel("Importancia por disminución de impureza"); save(f, "f12_rf")
# 13 SVM
from sklearn.svm import SVC
Xm, ym = make_moons(n_samples=400, noise=0.25, random_state=42); Xa, Xb, ya, yb = train_test_split(Xm, ym, test_size=0.25, stratify=ym, random_state=42)
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
for a_, k in zip(ax, ["linear", "rbf"]):
    mm = make_pipeline(StandardScaler(), SVC(kernel=k, C=1)).fit(Xa, ya); frontera(a_, mm, Xm)
    a_.scatter(*Xa[ya == 0].T, s=8, c=N); a_.scatter(*Xa[ya == 1].T, s=8, c=A, marker="^")
    sv = Xa[mm[-1].support_]; a_.scatter(*sv.T, s=30, facecolors="none", edgecolors="k", lw=.5)
    a_.set_title(f"kernel = {k}", fontsize=9)
save(f, "f13_svm")
# 14 NB densidades
from scipy.stats import norm
f, ax = plt.subplots(figsize=(5, 2.4)); xs = np.linspace(10.5, 15.2, 300)
for c, col in zip(range(3), [N, A, S]):
    v = Xw[yw == c, 0]; ax.hist(v, bins=12, density=True, alpha=.25, color=col); ax.plot(xs, norm.pdf(xs, v.mean(), v.std()), c=col, lw=2, label=f"clase {c}")
ax.set_xlabel("alcohol"); ax.set_ylabel(r"$P(x\mid y)$"); ax.legend(); save(f, "f14_nb")
# 15 curva de validación
from sklearn.model_selection import validation_curve
Xa, Xb, ya, yb = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=42)
Cs = np.logspace(-3, 3, 13); tr, va = validation_curve(make_pipeline(StandardScaler(), SVC(gamma=0.01)), Xa, ya, param_name="svc__C", param_range=Cs, cv=5)
f, ax = plt.subplots(figsize=(5, 2.5)); ax.semilogx(Cs, tr.mean(1), "o-", ms=3, c=L, label="entrenamiento"); ax.semilogx(Cs, va.mean(1), "o-", ms=3, c=N, label="validación")
ax.fill_between(Cs, va.mean(1)-va.std(1), va.mean(1)+va.std(1), color=N, alpha=.12); ax.set_xlabel("C (SVM, gamma = 0.01)"); ax.set_ylabel("Exactitud"); ax.legend(); save(f, "f15_validacion")
# 16 kmeans
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
Xb_, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.9, random_state=7)
km = KMeans(3, n_init=10, random_state=0).fit(Xb_)
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6)); ax[0].scatter(*Xb_.T, c=km.labels_, cmap=CM3, s=8); ax[0].scatter(*km.cluster_centers_.T, marker="X", s=80, c="white", edgecolors="k")
ks = range(1, 8); sse = [KMeans(k, n_init=10, random_state=0).fit(Xb_).inertia_ for k in ks]
ax[1].plot(ks, sse, "o-", c=N); ax[1].set_xlabel("k"); ax[1].set_ylabel("SSE", color=N); a2 = ax[1].twinx()
a2.plot(range(2, 8), [silhouette_score(Xb_, KMeans(k, n_init=10, random_state=0).fit_predict(Xb_)) for k in range(2, 8)], "s--", c=A); a2.set_ylabel("Silueta", color=A); a2.spines["right"].set_visible(True)
save(f, "f16_kmeans")
# 17 dendrogramas
from scipy.cluster.hierarchy import linkage, dendrogram
P = np.array([[0.40, 0.53], [0.22, 0.38], [0.35, 0.32], [0.26, 0.19], [0.08, 0.41], [0.45, 0.30]])
f, ax = plt.subplots(1, 3, figsize=(6.6, 2.3))
ax[0].scatter(*P.T, c=N); [ax[0].annotate(str(i+1), P[i]+.012) for i in range(6)]; ax[0].set_title("Puntos", fontsize=9)
for a_, mt, t in [(ax[1], "single", "MIN (single)"), (ax[2], "complete", "MAX (complete)")]:
    dendrogram(linkage(P, mt), labels=[str(i) for i in range(1, 7)], ax=a_, color_threshold=0, above_threshold_color=N, link_color_func=lambda k: N); a_.set_title(t, fontsize=9)
save(f, "f17_dendro")
# 18 DBSCAN
Xm, _ = make_moons(n_samples=400, noise=0.07, random_state=0); r = np.random.default_rng(1); Xm = np.vstack([Xm, r.uniform([-1.5, -1], [2.5, 1.5], (20, 2))])
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.5)); km = KMeans(2, n_init=10, random_state=0).fit(Xm); db = DBSCAN(eps=0.15, min_samples=5).fit(Xm)
ax[0].scatter(*Xm.T, c=km.labels_, cmap=ListedColormap([N, A]), s=7); ax[0].set_title("K-Means (k = 2)", fontsize=9)
lab = db.labels_; ax[1].scatter(*Xm[lab >= 0].T, c=lab[lab >= 0], cmap=ListedColormap([N, A]), s=7); ax[1].scatter(*Xm[lab < 0].T, c="red", marker="x", s=18, label="ruido")
ax[1].set_title("DBSCAN (eps = 0.15, MinPts = 5)", fontsize=9); ax[1].legend(fontsize=7, loc="lower left"); save(f, "f18_dbscan")
# 19 FCM
import importlib.util, sys
src = open("codigo/capitulos/ch19.py").read(); g = {}; exec(src.split("# %% ejemplo")[0], g)
Xf, _ = make_blobs(n_samples=300, centers=[[0, 0], [3, 0], [1.5, 2.5]], cluster_std=0.8, random_state=3)
U, V, J, n = g["fuzzy_cmeans"](Xf, 3)
f, ax = plt.subplots(figsize=(4.6, 3)); sc = ax.scatter(*Xf.T, c=U.max(1), cmap="cividis", s=12); ax.scatter(*V.T, marker="X", c="white", edgecolors="k", s=90)
f.colorbar(sc, label="pertenencia máxima"); save(f, "f19_fcm")
# 20 PCA
from sklearn.decomposition import PCA
Zw = StandardScaler().fit_transform(Xw); pca = PCA().fit(Zw)
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.6)); ax[0].bar(range(1, 14), pca.explained_variance_ratio_, color=N); ax[0].plot(range(1, 14), np.cumsum(pca.explained_variance_ratio_), "o-", c=A, ms=3)
ax[0].set_xlabel("Componente"); ax[0].set_ylabel("Proporción de varianza"); T = pca.transform(Zw)
for c, col, mk in zip(range(3), [N, A, S], "o^s"): ax[1].scatter(T[yw == c, 0], T[yw == c, 1], c=col, s=10, marker=mk, label=f"clase {c}")
ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].legend(fontsize=7); save(f, "f20_pca")
# 21 perceptrón
f, ax = plt.subplots(1, 2, figsize=(5.6, 2.5)); Xl = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
for a_, yl, t in [(ax[0], [0, 0, 0, 1], "AND: linealmente separable"), (ax[1], [0, 1, 1, 0], "XOR: no separable")]:
    for p_, c in zip(Xl, yl): a_.scatter(*p_, s=90, c=A if c else N, marker="^" if c else "o")
    a_.set_xlim(-.4, 1.4); a_.set_ylim(-.4, 1.4); a_.set_title(t, fontsize=9); a_.set_xlabel("$x_1$"); a_.set_ylabel("$x_2$")
xs = np.linspace(-.4, 1.4, 10); ax[0].plot(xs, 2 - xs - 0.0, c=S, ls="--"); ax[0].plot(xs, (0.4 - 0.2*xs)/0.2, c=S)
save(f, "f21_perceptron")
# 22 MLP fronteras
from sklearn.neural_network import MLPClassifier
Xm, ym = make_moons(n_samples=300, noise=0.2, random_state=0)
f, ax = plt.subplots(1, 3, figsize=(6.6, 2.2))
for a_, h in zip(ax, [(2,), (8,), (64, 64)]):
    mm = MLPClassifier(h, max_iter=3000, random_state=0).fit(Xm, ym); frontera(a_, mm, Xm)
    a_.scatter(*Xm.T, c=ym, cmap=ListedColormap([N, A]), s=5); a_.set_title(f"capas ocultas = {h}", fontsize=8); a_.set_xticks([]); a_.set_yticks([])
save(f, "f22_mlp")
# 23 activaciones
z = np.linspace(-5, 5, 300); s = 1/(1+np.exp(-z))
f, ax = plt.subplots(1, 2, figsize=(6.4, 2.4))
for fn, d, c, n in [(s, s*(1-s), N, "sigmoide"), (np.tanh(z), 1-np.tanh(z)**2, A, "tanh"), (np.maximum(0, z), (z > 0)*1., S, "ReLU")]:
    ax[0].plot(z, fn, c=c, label=n); ax[1].plot(z, d, c=c, label=n)
ax[0].set_ylim(-1.2, 2.5); ax[0].set_title("Función", fontsize=9); ax[1].set_title("Derivada", fontsize=9); ax[0].legend(fontsize=7); ax[0].set_xlabel("z"); ax[1].set_xlabel("z")
save(f, "f23_activ")
# 24 convolución
dg = load_digits(); img = dg.images[0]/16; k = np.array([[1, 0, -1]]*3)
mp = np.array([[np.sum(img[i:i+3, j:j+3]*k) for j in range(6)] for i in range(6)])
f, ax = plt.subplots(1, 3, figsize=(6.2, 2.2))
for a_, M, t, cm in [(ax[0], img, "Entrada 8×8", "Greys"), (ax[1], k, "Filtro 3×3", "RdBu_r"), (ax[2], mp, "Mapa de activación 6×6", "RdBu_r")]:
    a_.imshow(M, cmap=cm); a_.set_xticks([]); a_.set_yticks([]); a_.set_title(t, fontsize=9)
save(f, "f24_conv")
print("figuras OK")
