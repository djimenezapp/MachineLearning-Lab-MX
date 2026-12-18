# %% [md] Naive Bayes
# %% [md] Ejemplo básico (a mano)
# %% basico
import numpy as np
from sklearn.naive_bayes import BernoulliNB
# columnas: contiene "gratis", contiene "reunión"
X = np.array([[1, 0], [1, 0], [1, 1], [0, 0],     # spam
              [0, 1], [0, 1], [1, 1], [0, 0]])    # no spam
y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
nuevo = [1, 0]                                    # "gratis" sí, "reunión" no
for c, nombre in [(1, "spam"), (0, "no spam")]:
    Xc = X[y == c]; n = len(Xc)
    pg = (Xc[:, 0].sum() + 1) / (n + 2)           # Laplace en variables binarias
    pr = (Xc[:, 1].sum() + 1) / (n + 2)
    print(f"{nombre:8s} P(gratis=1)={pg:.3f}  P(reunión=1)={pr:.3f}  "
          f"puntaje = 0.5 x {pg:.3f} x {1 - pr:.3f} = {0.5 * pg * (1 - pr):.4f}")
print("BernoulliNB:", BernoulliNB(alpha=1).fit(X, y).predict_proba([nuevo]).round(4), "(no spam, spam)")
# %% [md] Lectura estadística
# %% estadistica
from scipy import stats
# Densidad normal: P(alcohol = 13.5 | clase) con medias y desviaciones de cada clase
from sklearn.datasets import load_wine
Xw, yw = load_wine(return_X_y=True)
for c in range(3):
    mu, sd = Xw[yw == c, 0].mean(), Xw[yw == c, 0].std()
    print(f"clase {c}: media={mu:.2f}  desv={sd:.3f}  f(13.5)={stats.norm.pdf(13.5, mu, sd):.4f}")
# %% [md] Ejemplo con datos reales
# %% bayes
# Ejemplo trabajado: prevalencia 1 %, sensibilidad 90 %, especificidad 95 %
p_e = 0.01; sens = 0.90; espec = 0.95
p_pos = sens * p_e + (1 - espec) * (1 - p_e)
print("P(positivo) =", round(p_pos, 4))
print("P(enfermedad | positivo) =", round(sens * p_e / p_pos, 3))
# %% gauss
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
X, y = load_wine(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
nb = GaussianNB().fit(X_tr, y_tr)
print("Probabilidades a priori:", nb.class_prior_.round(3))
print("Exactitud CV:", round(cross_val_score(GaussianNB(), X_tr, y_tr, cv=5).mean(), 3),
      " prueba:", round(nb.score(X_te, y_te), 3))
print("P(clase | x) del primer caso de prueba:", nb.predict_proba(X_te[:1]).round(4))
# %% texto
# Corpus mínimo ilustrativo (inventado): opiniones sobre un servicio
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
textos = ["excelente atención y rápido", "muy buen servicio, rápido", "me encantó la atención",
          "buen trato del personal", "pésimo servicio, muy lento", "lento y caro",
          "mala atención, no regreso", "caro y malo"]
etiquetas = [1, 1, 1, 1, 0, 0, 0, 0]          # 1 = positivo, 0 = negativo
vec = CountVectorizer()
M = vec.fit_transform(textos)
clf = MultinomialNB(alpha=1.0).fit(M, etiquetas)    # suavizado de Laplace
nuevos = ["servicio rápido y buen trato", "atención lenta y cara"]
print(clf.predict_proba(vec.transform(nuevos)).round(3))
print("Términos que el modelo ignora en la segunda frase:",
      [w for w in "atención lenta y cara".split() if w not in vec.vocabulary_])
