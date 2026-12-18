# %% [md] Introducción a la inteligencia artificial
# %% lunas
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

X, y = make_moons(n_samples=300, noise=0.2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
baseline = DummyClassifier(strategy="most_frequent")
modelo = LogisticRegression(max_iter=1000)
for nombre, estimador in [
    ("Referencia", baseline), ("Modelo", modelo)
]:
    estimador.fit(X_train, y_train)
    pred = estimador.predict(X_test)
    print(nombre, round(accuracy_score(y_test, pred), 3))
    print(confusion_matrix(y_test, pred))
