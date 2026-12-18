import numpy as np, math
from math import comb, exp, log, sqrt
from scipy import stats
from scipy.cluster.hierarchy import linkage
E = {}   # cap -> (titulo, [ (enunciado, respuesta) ], [enunciado_codigo])
f = lambda v, d=3: f"{v:.{d}f}"

# ---------------- Capítulo 6
x = np.array([1,2,3,4,5.]); y = np.array([2,4,5,4,5.])
b1 = np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2); b0 = y.mean()-b1*x.mean()
res = y-(b0+b1*x); scr = np.sum(res**2); r2 = 1-scr/np.sum((y-y.mean())**2)
s = sqrt(scr/3); ee = s/sqrt(np.sum((x-x.mean())**2)); t = b1/ee
H6 = [
 (r"Con los datos $x=(1,2,3,4,5)$ y $y=(2,4,5,4,5)$, construya la tabla de cálculos intermedios y obtenga $\hat\beta_0$ y $\hat\beta_1$.",
  f"$\\bar x=3$, $\\bar y=4$, $S_{{xy}}=6$, $S_{{xx}}=10$; $\\hat\\beta_1={f(b1,1)}$, $\\hat\\beta_0={f(b0,1)}$."),
 (r"Con el modelo del ejercicio anterior, calcule los cinco residuos, la SCR y el $R^2$.",
  f"Residuos: {', '.join(f(v,1) for v in res)}; SCR $={f(scr,1)}$; $R^2={f(r2,2)}$."),
 (r"Use el mismo modelo para predecir $y$ en $x=6$ y en $x=20$. ¿Cuál de las dos predicciones es una extrapolación riesgosa y por qué?",
  f"$\\hat y(6)={f(b0+b1*6,1)}$ y $\\hat y(20)={f(b0+b1*20,1)}$; la segunda está muy lejos del rango observado (1 a 5)."),
 (r"Una muestra tiene $r_{xy}=0.8$, $s_x=2$, $s_y=5$, $\bar x=10$ y $\bar y=30$. Obtenga la recta de regresión sin usar los datos originales.",
  r"$\hat\beta_1=0.8(5/2)=2$; $\hat\beta_0=30-2(10)=10$; $\hat y=10+2x$."),
 (r"Para $y=(3,5,7)$ y $\hat y=(2,5,9)$, calcule MAE y RMSE. ¿Por qué el RMSE es mayor?",
  f"MAE $=1$; RMSE $=\\sqrt{{5/3}}={f(sqrt(5/3))}$. El RMSE pesa más el error de 2 unidades."),
 (r"Con los datos del ejercicio 1, calcule $s$, $\mathrm{EE}(\hat\beta_1)$ y el estadístico $t$. Con $t_{0.975,3}=3.182$, ¿se rechaza $H_0:\beta_1=0$ al 5\,\%?",
  f"$s={f(s)}$, $\\mathrm{{EE}}={f(ee)}$, $t={f(t,2)}<3.182$: no se rechaza; con cinco datos la evidencia es insuficiente."),
]
C6 = [r"Verifique los ejercicios 1 y 2 con NumPy y con \texttt{LinearRegression}.",
 r"Repita el ejemplo de \texttt{diabetes} con la variable \texttt{s5} y compare MAE, RMSE y $R^2$ de prueba con los de \texttt{bmi}.",
 r"Agregue al entrenamiento un punto con \texttt{bmi}$=0.15$ y respuesta 25 y mida cuánto cambia $\hat\beta_1$.",
 r"Simule 1000 muestras de tamaño 30 de $y=2+0.5x+\varepsilon$, $\varepsilon\sim\mathcal N(0,1)$; grafique la distribución de $\hat\beta_1$ y compare su desviación estándar con el error estándar teórico.",
 r"Grafique los residuos del modelo con \texttt{bmi}: contra la predicción, en un histograma y en un diagrama QQ (\texttt{scipy.stats.probplot}). Comente si se cumplen los supuestos.",
 r"Escriba una función \texttt{regresion\_simple(x, y)} que devuelva $\hat\beta_0$, $\hat\beta_1$, $R^2$ y el intervalo de confianza de la pendiente, y pruébela con el ejemplo de los departamentos."]
E['06'] = (H6, C6)

# ---------------- Capítulo 7
XtX = np.array([[2,1],[1,2.]]); Xty = np.array([5,6.]); bb = np.linalg.solve(XtX, Xty)
H7 = [
 (r"Un modelo es $\widehat{\text{precio}}=1.2+0.03\,\text{m²}-0.04\,\text{antigüedad}$ (millones). Prediga el precio de un departamento de 70 m² y 10 años.",
  r"$1.2+2.1-0.4=2.9$ millones."),
 (r"Para la matriz de diseño (con columna de unos) de las observaciones $(x_1,x_2)=(1,2),(2,0),(3,1)$, calcule $\vec X^\top\vec X$.",
  r"$\begin{psmallmatrix}3&6&3\\6&14&5\\3&5&5\end{psmallmatrix}$."),
 (r"Con $\vec X=\begin{psmallmatrix}1&0\\0&1\\1&1\end{psmallmatrix}$ (sin intercepto) y $\vec y=(1,2,4)$, resuelva las ecuaciones normales.",
  f"$\\vec X^\\top\\vec X=\\begin{{psmallmatrix}}2&1\\\\1&2\\end{{psmallmatrix}}$, $\\vec X^\\top\\vec y=(5,6)$; $\\hat\\beta_1=4/3\\approx{f(bb[0])}$, $\\hat\\beta_2=7/3\\approx{f(bb[1])}$."),
 (r"Un modelo con $p=4$ variables y $n=30$ observaciones tiene $R^2=0.80$. Calcule el $R^2$ ajustado.",
  f"$1-0.2(29/25)={f(1-0.2*29/25)}$."),
 (r"Al regresar $x_j$ sobre las demás variables se obtiene $R_j^2=0.9$; para otra variable, $R_k^2=0.5$. Calcule ambos VIF e interprételos.",
  r"$\mathrm{VIF}_j=10$ (colinealidad alta); $\mathrm{VIF}_k=2$ (aceptable)."),
 (r"La correlación simple entre antigüedad y precio es positiva, pero en el modelo múltiple su coeficiente es negativo. Explique cómo puede ocurrir.",
  r"Los departamentos antiguos pueden ser más grandes; al controlar por superficie, el efecto propio de la antigüedad es negativo (variable de confusión)."),
]
C7 = [r"Verifique el ejercicio 3 con \texttt{np.linalg.lstsq} y con \texttt{LinearRegression(fit\_intercept=False)}.",
 r"Elimine \texttt{s1} de \texttt{diabetes}, vuelva a calcular coeficientes y VIF, y compare.",
 r"Obtenga con \texttt{statsmodels.OLS} la tabla de coeficientes de \texttt{diabetes} e identifique las variables con $p<0.05$.",
 r"Agregue 1, 5 y 20 columnas de ruido normal y compare el $R^2$ de entrenamiento, el $R^2$ ajustado y el $R^2$ de validación cruzada.",
 r"Estandarice las variables y compare la magnitud de los coeficientes con y sin estandarizar.",
 r"Implemente la regresión múltiple con descenso de gradiente y compare con la solución de las ecuaciones normales."]
E['07'] = (H7, C7)

# ---------------- Capítulo 8
H8 = [
 (r"Escriba las variables que genera \texttt{PolynomialFeatures(degree=2)} para $(x_1,x_2)=(2,3)$.",
  r"$(1,\,2,\,3,\,4,\,6,\,9)$: constante, $x_1$, $x_2$, $x_1^2$, $x_1x_2$, $x_2^2$."),
 (r"¿Cuántas columnas (incluida la constante) produce un polinomio de grado 2 con $p=10$ variables?",
  r"$\binom{12}{2}=66$."),
 (r"Para $\vec\beta=(3,-4)$ calcule las penalizaciones $\lVert\vec\beta\rVert_2^2$ y $\lVert\vec\beta\rVert_1$.",
  r"25 y 7."),
 (r"Con una variable centrada, $\sum z_cy_c=20$ y $\sum z_c^2=10$. Calcule $\hat\beta$ de Ridge para $\lambda=0,10,30$.",
  r"2, 1 y 0.5."),
 (r"Un modelo reducido tiene SCR $=50$ y uno completo, con $q=2$ parámetros más, SCR $=30$; el completo tiene $n-p-1=20$ grados de libertad. Calcule $F$.",
  f"$F=(20/2)/(30/20)={f(10/1.5,2)}$; con $F_{{0.95;2,20}}=3.49$ se rechaza el modelo reducido."),
 (r"Si en un punto $\text{sesgo}^2=0.04$, $\mathrm{Var}=0.09$ y $\sigma^2=0.25$, ¿cuál es el error esperado? ¿Qué término no puede reducir ningún modelo?",
  r"0.38; el ruido $\sigma^2=0.25$."),
]
C8 = [r"Grafique el ECM de validación cruzada contra el grado (1 a 15) con los datos simulados del capítulo.",
 r"Use \texttt{ElasticNetCV} en \texttt{diabetes} y compare el número de coeficientes nulos con Lasso.",
 r"Implemente la solución cerrada de Ridge y compárela con \texttt{Ridge(fit\_intercept=False)}.",
 r"Repita el experimento polinomial con 200 puntos. ¿Qué pasa con el sobreajuste de grado 15?",
 r"Grafique la trayectoria de Ridge (coeficientes contra $\lambda$) y compárela con la de Lasso.",
 r"Simule 200 conjuntos de entrenamiento y estime por separado el sesgo y la varianza de los polinomios de grado 1, 3 y 15 en $x=0.5$."]
E['08'] = (H8, C8)

# ---------------- Capítulo 9
sig = lambda z: 1/(1+exp(-z))
ll = -np.mean([log(.9), log(.7), log(.6)])
H9 = [
 (r"Calcule $\sigma(0)$, $\sigma(2)$ y $\sigma(-1)$.", f"0.5, {f(sig(2))} y {f(sig(-1))}."),
 (r"Con $w=0.8$ y $b=-4$, ¿cuál es la probabilidad de aprobar con 6 horas de estudio? ¿Con cuántas horas la probabilidad es 0.5?",
  f"$z=0.8$, $p={f(sig(0.8))}$; $p=0.5$ en $x=5$ horas."),
 (r"Calcule la entropía cruzada media para $y=(1,0,1)$ y $p=(0.9,0.3,0.6)$.", f"${f(ll,4)}$."),
 (r"Si $p=0.75$, calcule los momios y su logaritmo. Si un coeficiente vale $w=0.5$, ¿por cuánto se multiplican los momios al aumentar la variable una unidad?",
  f"Momios $=3$, logit $={f(log(3))}$; factor $e^{{0.5}}={f(exp(.5))}$."),
 (r"Con VN $=50$, FP $=10$, FN $=5$ y VP $=35$, calcule exactitud, precisión, sensibilidad, especificidad y $F_1$.",
  f"0.85, {f(35/45)}, {f(35/40)}, {f(50/60)} y {f(2*35/(2*35+15))}."),
 (r"Con $\vec w=(2,-1)$ y $b=1$, escriba la ecuación de la frontera y clasifique el punto $(1,1)$ con su probabilidad.",
  f"$2x_1-x_2+1=0$; $z=2$, $p={f(sig(2))}$: clase 1."),
]
C9 = [r"Implemente el descenso de gradiente para la entropía cruzada y compare los coeficientes con \texttt{LogisticRegression(C=1e6)}.",
 r"Recodifique Breast Cancer para que maligno $=1$ y recalcule precisión, sensibilidad y la tabla de umbrales.",
 r"Elija con \texttt{cross\_val\_predict} el umbral que garantice sensibilidad $\ge0.99$ para tumores malignos.",
 r"Grafique la curva de calibración (\texttt{CalibrationDisplay}) del modelo.",
 r"Ajuste \texttt{statsmodels.Logit} con tres variables de Breast Cancer y reporte razones de momios con IC 95\,\%.",
 r"Compare L1 y L2 (\texttt{penalty}) y cuente cuántos coeficientes quedan en cero con L1."]
E['09'] = (H9, C9)

# ---------------- Capítulo 10
P10 = np.array([[1,1],[2,2],[3,1],[6,5],[7,7],[5,6]]); lab = np.array(list("AAABBB")); new = np.array([4,4])
d10 = np.sqrt(((P10-new)**2).sum(1)); o = d10.argsort()[:3]
H10 = [
 (r"Calcule las distancias euclidiana y de Manhattan entre $(1,2)$ y $(4,6)$.", r"5 y 7."),
 (r"Puntos de entrenamiento: A en $(1,1),(2,2),(3,1)$ y B en $(6,5),(7,7),(5,6)$. Clasifique $(4,4)$ con $k=1$ y $k=3$.",
  f"Distancias: {', '.join(f(v,2) for v in d10)}. Los tres más cercanos: {', '.join(lab[o])}; $k=1$: {lab[o[0]]}; $k=3$: {'A' if (lab[o]=='A').sum()>1 else 'B'}."),
 (r"Para los valores $10,20,30$ (desviación poblacional), calcule la puntuación $z$ de 30 y la normalización min-max de 15.",
  f"$\\sigma={f(np.std([10,20,30]))}$, $z={f(10/np.std([10,20,30]))}$; min-max: $(15-10)/20=0.25$."),
 (r"KNN de regresión con $k=2$: los vecinos más cercanos tienen respuestas 12 y 18. ¿Predicción? ¿Y si se pondera por $1/d$ con distancias 1 y 3?",
  f"15; ponderada: $(12+18/3)/(1+1/3)={f((12+6)/(4/3),1)}$."),
 (r"Tres vecinos: A a distancia 1, B a distancia 2 y B a distancia 3. ¿Qué clase gana con votación simple y con pesos $1/d$?",
  f"Simple: B (2 contra 1). Ponderada: A $=1$, B $={f(0.5+1/3)}$: gana A."),
 (r"Explique qué ocurre con la predicción de KNN cuando $k=n$ (todo el entrenamiento).",
  r"Siempre predice la clase mayoritaria (o la media): máximo sesgo."),
]
C10 = [r"Compare las distancias euclidiana y de Manhattan en \texttt{wine} con validación cruzada.",
 r"Use \texttt{weights=\"distance\"} y compare con la votación simple para varios $k$.",
 r"Agregue 20 columnas de ruido y grafique la exactitud contra el número de columnas añadidas.",
 r"Implemente KNN con NumPy y verifique que coincide con scikit-learn para $k=5$.",
 r"Use \texttt{KNeighborsRegressor} en \texttt{diabetes} y elija $k$ por validación cruzada.",
 r"Mida el tiempo de predicción de KNN para $n=10^3,10^4,10^5$ con \texttt{algorithm=\"brute\"} y \texttt{\"kd\_tree\"}."]
E['10'] = (H10, C10)

# ---------------- Capítulo 11
def gini(c): c=np.array(c,float); p=c/c.sum(); return 1-(p**2).sum()
def ent(c): c=np.array(c,float); p=c/c.sum(); p=p[p>0]; return -(p*np.log2(p)).sum()
xs=np.array([1,2,3,4,5,6]); ys=np.array([0,0,1,0,1,1])
def wg(t):
    L=ys[xs<=t]; R=ys[xs>t]
    return (len(L)*gini(np.bincount(L,minlength=2))+len(R)*gini(np.bincount(R,minlength=2)))/6
ig = ent([6,6]) - (5/12*ent([4,1])+7/12*ent([2,5]))
H11 = [
 (r"Calcule Gini y entropía de un nodo con 3 casos positivos y 7 negativos.", f"Gini $={f(gini([3,7]),2)}$; entropía $={f(ent([3,7]))}$."),
 (r"Un nodo (6, 6) se divide en (4, 1) y (2, 5). Calcule la ganancia de información.", f"${f(ent([6,6]),0)}-{f(5/12*ent([4,1])+7/12*ent([2,5]))}={f(ig)}$."),
 (r"Calcule el error de clasificación de un nodo (8, 2) y diga qué clase predice.", r"0.2; predice la clase mayoritaria."),
 (r"Con $x=(1,2,3,4,5,6)$ y $y=(0,0,1,0,1,1)$, compare el Gini ponderado de los umbrales $x\le2.5$, $x\le3.5$ y $x\le4.5$. ¿Cuál elige el árbol?",
  f"{f(wg(2.5))}, {f(wg(3.5))} y {f(wg(4.5))}. Empatan $x\\le2.5$ y $x\\le4.5$; el árbol toma cualquiera de los dos (scikit-learn, el primero que encuentra)."),
 (r"¿Cuántas hojas puede tener como máximo un árbol binario de profundidad 3? ¿Y de profundidad $d$?", r"8; $2^d$."),
 (r"Un nodo (10, 10) se divide en (6, 4) y (4, 6). Calcule el Gini ponderado y la ganancia de información.",
  f"Gini ponderado $={f(gini([6,4]),2)}$; ganancia $={f(1-ent([6,4]))}$."),
]
C11 = [r"Entrene con \texttt{criterion=\"entropy\"} y compare el árbol con el de Gini.",
 r"Ajuste \texttt{DecisionTreeRegressor} a \texttt{diabetes} y compare su $R^2$ con la regresión múltiple.",
 r"Entrene diez árboles con particiones distintas y registre la variable de la raíz en cada uno.",
 r"Grafique la exactitud de validación contra \texttt{ccp\_alpha} usando \texttt{cost\_complexity\_pruning\_path}.",
 r"Implemente la búsqueda del mejor umbral para una variable numérica y verifique el ejercicio 4.",
 r"Entrene un árbol en Iris, expórtelo con \texttt{export\_text} y escriba las reglas en lenguaje natural."]
E['11'] = (H11, C11)

# ---------------- Capítulo 12
maj = lambda B,p: sum(comb(B,k)*p**k*(1-p)**(B-k) for k in range(B//2+1,B+1))
y12=np.array([3,5,8.]); F0=y12.mean(); r12=y12-F0
H12 = [
 (r"Cinco clasificadores independientes aciertan cada uno con $p=0.6$. ¿Con qué probabilidad acierta la mayoría?", f"${f(maj(5,0.6))}$."),
 (r"En una muestra bootstrap de $n=10$, ¿cuál es la probabilidad de que una observación concreta quede fuera? Compare con $e^{-1}$.", f"$0.9^{{10}}={f(0.9**10)}$ frente a {f(exp(-1))}."),
 (r"Árboles con $\sigma^2=1$ y correlación $\rho=0.3$: calcule la varianza del promedio con $B=10$ y cuando $B\to\infty$.", f"${f(0.3+0.7/10,2)}$ y 0.3."),
 (r"En AdaBoost, un clasificador tiene error ponderado $\varepsilon=0.2$. Calcule su peso $\alpha=\tfrac12\ln\frac{1-\varepsilon}{\varepsilon}$.", f"${f(0.5*log(4))}$."),
 (r"Gradient boosting con $y=(3,5,8)$: el modelo inicial es la media. Calcule los residuos y el nuevo modelo si el primer árbol los ajusta exactamente y $\nu=0.1$.",
  f"$F_0={f(F0)}$; residuos $({', '.join(f(v) for v in r12)})$; $F_1=F_0+0.1\\,r=({', '.join(f(v) for v in F0+0.1*r12)})$."),
 (r"Siete árboles votan A, B, A, A, B, A, B. ¿Qué predice el bosque y con qué proporción de votos?", r"A, con $4/7\approx0.571$."),
]
C12 = [r"Varíe \texttt{max\_features} (1, 5, $\sqrt p$, $p$) en Random Forest y explique el resultado con la fórmula de la varianza.",
 r"Ajuste \texttt{learning\_rate} y \texttt{n\_estimators} de gradient boosting con búsqueda en malla.",
 r"Instale \texttt{xgboost} en Colab y compárelo con \texttt{GradientBoostingClassifier}.",
 r"Compruebe empíricamente que una muestra bootstrap contiene cerca del 63.2\,\% de observaciones distintas.",
 r"Compare el error OOB con la validación cruzada para 50, 200 y 500 árboles.",
 r"Calcule un intervalo bootstrap (1000 remuestras) para la exactitud de prueba del Random Forest."]
E['12'] = (H12, C12)

# ---------------- Capítulo 13
H13 = [
 (r"Calcule el margen $2/\lVert\vec w\rVert$ para $\vec w=(3,4)$.", r"$2/5=0.4$."),
 (r"Calcule la pérdida bisagra $\max(0,1-yf)$ para $(y,f)=(1,0.3)$, $(-1,0.5)$ y $(1,2)$.", r"0.7, 1.5 y 0."),
 (r"Calcule el kernel RBF entre $(1,2)$ y $(2,4)$ con $\gamma=0.5$.", f"$e^{{-2.5}}={f(exp(-2.5))}$."),
 (r"Calcule el kernel polinomial $(\vec x^\top\vec x'+1)^2$ entre $(1,2)$ y $(3,1)$.", r"$(5+1)^2=36$."),
 (r"En una dimensión, la clase $-1$ está en $x=-3,-1$ y la $+1$ en $x=2,4$. Obtenga $w$, $b$, la frontera y el margen de la SVM de margen máximo.",
  r"$w=2/3$, $b=-1/3$; frontera $x=0.5$; margen $3$; vectores de soporte $-1$ y $2$."),
 (r"Con $\vec w=(1,-1)$ y $b=0.5$, clasifique $(2,1)$ y $(0,2)$ e indique si están dentro del margen.",
  r"$f=1.5$: clase $+1$, fuera del margen; $f=-1.5$: clase $-1$, fuera del margen."),
]
C13 = [r"Verifique el ejercicio 5 con \texttt{SVC(kernel=\"linear\", C=1e6)}.",
 r"Repita la búsqueda de $C$ y $\gamma$ con una malla logarítmica más fina y \texttt{RepeatedStratifiedKFold}.",
 r"Aplique \texttt{SVC} a Breast Cancer y compárela con la regresión logística mediante una prueba $t$ pareada.",
 r"Grafique la frontera para $\gamma=0.01$, 1 y 100 y relaciónela con sesgo y varianza.",
 r"Implemente una SVM lineal con descenso de gradiente sobre la pérdida bisagra.",
 r"Use \texttt{SVR} en \texttt{diabetes} y compare su $R^2$ con la regresión lineal."]
E['13'] = (H13, C13)

# ---------------- Capítulo 14
ppv = lambda pr,se,sp: se*pr/(se*pr+(1-sp)*(1-pr))
sA=0.6*(4/6)*(2/6); sB=0.4*(1/4)*(3/4)
dA=stats.norm.pdf(2,0,1); dB=stats.norm.pdf(2,3,1)
H14 = [
 (r"Con sensibilidad 0.90 y especificidad 0.95, calcule $P(\text{enfermo}\mid+)$ para prevalencias de 10\,\% y 0.1\,\%.", f"{f(ppv(.1,.9,.95))} y {f(ppv(.001,.9,.95),4)}."),
 (r"$P(\text{juega})=0.6$. Si juega: $P(\text{soleado})=4/6$, $P(\text{viento})=2/6$. Si no juega: $1/4$ y $3/4$. Calcule $P(\text{juega}\mid\text{soleado, viento})$.",
  f"Puntajes {f(sA,4)} y {f(sB,4)}; $P={f(sA/(sA+sB))}$."),
 (r"Una palabra no aparece en una clase que tiene 50 palabras en total; el vocabulario tiene 20 palabras. Calcule su probabilidad con Laplace ($\alpha=1$).", f"$1/70={f(1/70,4)}$."),
 (r"Calcule la densidad normal en $x=5$ con $\mu=4$ y $\sigma=1$.", f"${f(stats.norm.pdf(5,4,1))}$."),
 (r"Clase A: $\mathcal N(0,1)$; clase B: $\mathcal N(3,1)$; probabilidades a priori iguales. Calcule $P(B\mid x=2)$.", f"Densidades {f(dA,4)} y {f(dB,4)}; $P(B\mid x)={f(dB/(dA+dB))}$."),
 (r"El producto de 100 probabilidades de 0.01 es $10^{-200}$. Calcule su logaritmo natural y explique por qué se suman logaritmos.", f"${f(100*log(0.01),1)}$; el producto se vuelve cero en la computadora (subdesbordamiento)."),
]
C14 = [r"Implemente Naive Bayes gaussiano con NumPy y compare sus predicciones con \texttt{GaussianNB}.",
 r"Amplíe el corpus de opiniones a 40 frases propias y evalúe con validación cruzada.",
 r"Compare \texttt{CountVectorizer} con \texttt{TfidfVectorizer} en el corpus ampliado.",
 r"Grafique la curva de calibración de \texttt{GaussianNB} en Breast Cancer y compárela con la regresión logística.",
 r"Verifique el ejercicio 2 con \texttt{CategoricalNB} construyendo una tabla de 10 registros compatible con los conteos.",
 r"Normalice el texto (minúsculas, sin acentos, lematización con spaCy) y repita la clasificación de las dos frases nuevas."]
E['14'] = (H14, C14)

# ---------------- Capítulo 15
w45 = stats.binomtest(45,50).proportion_ci(method="wilson")
pmc = min(1, 2*sum(comb(16,k) for k in range(0,5))/2**16)
H15 = [
 (r"Con VN $=90$, FP $=10$, FN $=20$ y VP $=30$, calcule exactitud, precisión, sensibilidad, $F_1$ y exactitud balanceada.",
  f"0.80, 0.75, 0.60, {f(2*.75*.6/1.35)} y 0.75."),
 (r"Con 100 observaciones (30\,\% positivas) y validación cruzada estratificada de 5 pliegues, ¿cuántas observaciones y cuántos positivos tiene cada pliegue de validación?", r"20 observaciones y 6 positivos."),
 (r"Calcule el intervalo de Wilson al 95\,\% para 45 aciertos de 50.", f"$[{f(w45.low)},\\ {f(w45.high)}]$."),
 (r"En la prueba de McNemar, $b=12$ y $c=4$. Calcule el valor $p$ exacto (bilateral).", f"$p={f(pmc,4)}$."),
 (r"Se prueban 10 configuraciones con $\alpha=0.05$. Calcule la probabilidad de al menos un falso positivo y el umbral de Bonferroni.", f"{f(1-0.95**10)} y 0.005."),
 (r"¿Cuántos casos de prueba se necesitan para estimar una exactitud cercana a 0.80 con margen $\pm0.03$ al 95\,\%?", f"${math.ceil(1.96**2*.8*.2/.03**2)}$."),
 (r"Puntajes de positivos: 0.9 y 0.6; de negativos: 0.7 y 0.2. Calcule el AUC como proporción de pares bien ordenados.", r"$3/4=0.75$."),
]
C15 = [r"Repita el experimento de fuga con 5, 50 y 200 variables seleccionadas.",
 r"Compare \texttt{GridSearchCV} y \texttt{RandomizedSearchCV} (20 iteraciones) en tiempo y resultado.",
 r"Use \texttt{GroupKFold} en datos simulados con 5 registros por persona y compare con \texttt{KFold}.",
 r"Elija por validación cruzada el umbral que maximiza $F_1$ en el problema desbalanceado.",
 r"Use \texttt{permutation\_test\_score} para obtener un valor $p$ de la exactitud de un modelo en Breast Cancer.",
 r"Implemente la prueba de McNemar y compare la SVM con la regresión logística en el conjunto de prueba de Breast Cancer."]
E['15'] = (H15, C15)

# ---------------- Capítulo 16
x16=np.array([1,2,3,10,11,12.]); C=np.array([1,2.])
hist=[]
for _ in range(10):
    g=np.abs(x16[:,None]-C[None]).argmin(1); Cn=np.array([x16[g==j].mean() for j in range(2)]); hist.append((g.copy(),Cn.copy()))
    if np.allclose(Cn,C): break
    C=Cn
sse16=((x16-C[g])**2).sum()
D2=np.array([0,1,4,9.])
H16 = [
 (r"Aplique K-Means con $k=2$ a $1,2,3,10,11,12$ con centroides iniciales 1 y 2 hasta que converja. Reporte centroides finales e iteraciones.",
  f"Centroides finales {f(C[0],1)} y {f(C[1],1)}, en {len(hist)} iteraciones; SSE $={f(sse16,1)}$."),
 (r"Calcule la SSE de los grupos $\{1,2,3\}$ y $\{10,11,12\}$.", r"$2+2=4$."),
 (r"Para un punto, $a(i)=2$ y $b(i)=5$. Calcule su silueta. ¿Y si $a=5$ y $b=2$?", r"0.6 y $-0.6$ (probablemente mal asignado)."),
 (r"Calcule el centroide de $(1,2)$, $(3,4)$ y $(5,9)$.", r"$(3,5)$."),
 (r"En k-means++, las distancias al cuadrado al primer centro son $0,1,4,9$. ¿Con qué probabilidad se elige cada punto como segundo centro?",
  f"0, {f(1/14)}, {f(4/14)} y {f(9/14)}."),
 (r"Con SC entre $=80$, SC dentro $=20$, $n=20$ y $k=4$, calcule el índice de Calinski-Harabasz.", f"$(80/3)/(20/16)={f(80/3/(20/16),2)}$."),
]
C16 = [r"Modifique la implementación del capítulo para usar k-means++ y compare la SSE con 20 semillas.",
 r"Aplique K-Means a \texttt{make\_moons} y explique el resultado.",
 r"Use \texttt{silhouette\_samples} para identificar puntos mal asignados en Iris.",
 r"Compare K-Means con y sin estandarizar en \texttt{wine} usando el ARI.",
 r"Grafique SSE, silueta y Calinski-Harabasz para $k=2,\dots,10$ en \texttt{digits} con PCA.",
 r"Compare tiempo y SSE de \texttt{KMeans} y \texttt{MiniBatchKMeans} con 100\,000 puntos simulados."]
E['16'] = (H16, C16)

# ---------------- Capítulo 17
xp=np.array([[2],[4],[5],[9],[10]])
sl=[(int(a)+1,int(b)+1,float(d)) for a,b,d,_ in linkage(xp,'single')]
cl=[(int(a)+1,int(b)+1,float(d)) for a,b,d,_ in linkage(xp,'complete')]
H17 = [
 (r"Agrupe $2,4,5,9,10$ con enlace MIN e indique la altura de cada fusión.", r"$\{4,5\}$ a 1; $\{9,10\}$ a 1; $\{2,4,5\}$ a 2; todo a 4."),
 (r"Repita con enlace MAX.", r"$\{4,5\}$ a 1; $\{9,10\}$ a 1; $\{2,4,5\}$ a 3; todo a 8."),
 (r"Calcule la distancia de enlace promedio entre $\{1,2\}$ y $\{5,7\}$.", r"$(4+6+3+5)/4=4.5$."),
 (r"Dos grupos de tamaños 2 y 3 tienen centroides en 1 y 6. ¿Cuánto aumenta la SSE al fusionarlos (criterio de Ward)? Use $\frac{n_an_b}{n_a+n_b}\lVert\vec c_a-\vec c_b\rVert^2$.", r"$(6/5)(25)=30$."),
 (r"Las fusiones de un dendrograma de 5 puntos ocurren a alturas 1, 2, 4 y 7. ¿Cuántos grupos quedan si se corta a la altura 3? ¿Y a la 5?", r"3 grupos y 2 grupos."),
 (r"Calcule la distancia de Gower entre (edad 30, ciudad CDMX, ingreso 20) y (edad 50, ciudad Puebla, ingreso 10), con rangos de edad 40 y de ingreso 50.",
  f"$(20/40+1+10/50)/3={f((0.5+1+0.2)/3)}$."),
]
C17 = [r"Verifique los ejercicios 1 y 2 con \texttt{scipy.cluster.hierarchy.linkage}.",
 r"Calcule la correlación cofenética (\texttt{cophenet}) para cada enlace en Iris.",
 r"Implemente la distancia de Gower y agrupe una tabla de 20 personas con variables mixtas.",
 r"Compare Ward y K-Means en \texttt{wine} estandarizado con ARI y silueta.",
 r"Grafique el dendrograma de Iris con enlace promedio y explique el grupo de 3 puntos.",
 r"Mida el tiempo del agrupamiento jerárquico para $n=1000$, 5000 y 10\,000."]
E['17'] = (H17, C17)

# ---------------- Capítulo 18
from sklearn.cluster import DBSCAN
x18=np.array([1,2,2.5,3,7,8,8.5,15.])
def tipos(x,eps,mp):
    db=DBSCAN(eps=eps,min_samples=mp).fit(x.reshape(-1,1)); core=np.zeros(len(x),bool); core[db.core_sample_indices_]=True
    return ['N' if c else ('R' if l==-1 else 'F') for c,l in zip(core,db.labels_)], len(set(db.labels_)-{-1})
t1,g1=tipos(x18,1,3); t2,g2=tipos(x18,1,2)
v=np.array([2,3,3,4,5,5,6,30.]); q1,q3=np.percentile(v,[25,75]); riq=q3-q1
x4=np.array([1,2,4,7,8]); d2=[sorted(np.abs(x4-a))[2] for a in x4]
H18 = [
 (r"Con Eps $=1$ y MinPts $=3$, clasifique como núcleo (N), frontera (F) o ruido (R): $1,2,2.5,3,7,8,8.5,15$. ¿Cuántos grupos hay?",
  f"{', '.join(t1)}; {g1} grupos."),
 (r"Repita el ejercicio anterior con MinPts $=2$.", f"{', '.join(t2)}; {g2} grupos."),
 (r"¿Por qué un punto frontera puede quedar asignado a grupos distintos según el orden de los datos?", r"Si está en la vecindad de núcleos de dos grupos, se asigna al primero que lo alcanza."),
 (r"Para $1,2,4,7,8$, calcule la distancia de cada punto a su segundo vecino más cercano (sin contarse a sí mismo).", f"{', '.join(f(v,0) for v in d2)}."),
 (r"Aplique la regla del RIQ a $2,3,3,4,5,5,6,30$ (percentiles con interpolación lineal). ¿Qué valores son atípicos?",
  f"$Q_1={f(q1,2)}$, $Q_3={f(q3,2)}$, RIQ $={f(riq,2)}$; límites $[{f(q1-1.5*riq,2)},\\ {f(q3+1.5*riq,2)}]$: el 30 es atípico."),
 (r"Si las variables se miden en metros y luego en centímetros, ¿qué debe pasar con Eps para obtener los mismos grupos?", r"Multiplicarse por 100 (o estandarizar antes)."),
]
C18 = [r"Verifique los ejercicios 1 y 2 con \texttt{DBSCAN}.",
 r"Grafique la curva de 4-distancias del ejemplo de las lunas y marque Eps $=0.15$.",
 r"Genere dos grupos con densidades muy distintas y muestre el problema de un Eps único; pruebe \texttt{HDBSCAN}.",
 r"Aplique DBSCAN a Iris estandarizado y reporte grupos, ruido y ARI.",
 r"Grafique la fracción de puntos de ruido contra Eps para MinPts $=3,5,10$.",
 r"Compare los atípicos de DBSCAN con los de \texttt{IsolationForest} en datos simulados."]
E['18'] = (H18, C18)

# ---------------- Capítulo 19
u=lambda d1,d2,m: 1/(1+(d1/d2)**(2/(m-1)))
U=np.array([0.9,0.5,0.2]); xx=np.array([1,3,6.])
v1=(U**2*xx).sum()/(U**2).sum()
d=np.array([1,2,4.]); u3=1/((d[:,None]/d[None])**2).sum(1)
Up=np.array([[0.9,0.1],[0.6,0.4],[0.5,0.5]]); pc=(Up**2).sum()/3
p1=0.3*stats.norm.pdf(3,1,1); p2=0.7*stats.norm.pdf(3,5,1)
H19 = [
 (r"Con centros 0 y 10 y $m=2$, calcule las pertenencias de $x=3$.", f"$u_1=1/(1+(3/7)^2)={f(u(3,7,2))}$, $u_2={f(1-u(3,7,2))}$."),
 (r"Repita con $m=3$. ¿La partición es más o menos difusa?", f"$u_1={f(u(3,7,3))}$: más difusa."),
 (r"Los puntos $1,3,6$ tienen pertenencias $0.9,0.5,0.2$ al grupo 1. Calcule el nuevo centro con $m=2$.", f"$v_1={f(v1)}$."),
 (r"Un punto está a distancias 1, 2 y 4 de tres centros. Calcule sus pertenencias con $m=2$.", f"{', '.join(f(v) for v in u3)}."),
 (r"Calcule el coeficiente de partición $\frac1n\sum u_{ij}^2$ para pertenencias $(0.9,0.1)$, $(0.6,0.4)$ y $(0.5,0.5)$.", f"${f(pc)}$."),
 (r"Mezcla de dos normales con $\sigma=1$, medias 1 y 5 y pesos 0.3 y 0.7. Calcule $P(\text{componente }1\mid x=3)$.", f"${f(p1/(p1+p2))}$ (el peso mayor favorece al componente 2)."),
]
C19 = [r"Verifique los ejercicios 1 a 4 con la función \texttt{fuzzy\_cmeans} del capítulo.",
 r"Calcule el coeficiente de partición para $c=2,\dots,6$ en los datos simulados y elija $c$.",
 r"Compare los centros de FCM y de K-Means en los mismos datos.",
 r"Ajuste \texttt{GaussianMixture} a los datos y compare las probabilidades posteriores con las pertenencias de FCM.",
 r"Aplique FCM a Iris estandarizado y cuente los puntos con pertenencia máxima menor que 0.6.",
 r"Instale \texttt{scikit-fuzzy} y compare con \texttt{skfuzzy.cmeans}."]
E['19'] = (H19, C19)

# ---------------- Capítulo 20
A=np.array([[1,2],[2,3],[3,3],[4,5],[5,5.]]); S=np.cov(A,rowvar=False); lam=np.linalg.eigvalsh(S)[::-1]
H20 = [
 (r"Para los puntos $(1,2),(2,3),(3,3),(4,5),(5,5)$ calcule la matriz de covarianza y sus valores propios.",
  f"$\\vec S=\\begin{{psmallmatrix}}{f(S[0,0],2)}&{f(S[0,1],2)}\\\\{f(S[1,0],2)}&{f(S[1,1],2)}\\end{{psmallmatrix}}$; $\\lambda_1={f(lam[0])}$, $\\lambda_2={f(lam[1])}$."),
 (r"Con valores propios $4,2,1,1$, calcule la varianza explicada por cada componente y la acumulada.", r"0.50, 0.25, 0.125, 0.125; acumulada 0.50, 0.75, 0.875, 1."),
 (r"La primera componente tiene dirección $(0.6,0.8)$. Calcule la puntuación del punto centrado $(2,1)$.", r"$0.6(2)+0.8(1)=2$."),
 (r"Dos variables estandarizadas tienen correlación $r=0.6$. ¿Cuáles son los valores propios de la matriz de correlación y qué proporción explica PC1?", r"1.6 y 0.4; 80\,\%."),
 (r"Con valores propios $5,2,1.5,1,0.5$, ¿cuántas componentes se necesitan para explicar al menos 90\,\%?", r"4 (acumulada 0.95)."),
 (r"Si se conservan las dos primeras de las componentes del ejercicio anterior, ¿cuál es el error cuadrático de reconstrucción total?", r"La suma de los valores propios descartados: 3."),
]
C20 = [r"Verifique el ejercicio 1 con \texttt{PCA} de scikit-learn.",
 r"Interprete las cargas (\texttt{components\_}) de las dos primeras componentes de \texttt{wine}.",
 r"Reconstruya una imagen de \texttt{digits} con 5, 10 y 20 componentes (\texttt{inverse\_transform}).",
 r"Compare PCA y t-SNE para visualizar \texttt{digits}.",
 r"Use \texttt{GridSearchCV} para elegir el número de componentes en un pipeline PCA + regresión logística.",
 r"Compare el resultado de PCA sobre la matriz de covarianza y sobre la de correlación en \texttt{wine}."]
E['20'] = (H20, C20)

# ---------------- Capítulo 21
X=np.array([[0,0],[0,1],[1,0],[1,1]]); yA=np.array([-1,-1,-1,1]); w=np.zeros(2); b=0.; tr=[]
for xi,yi in zip(X,yA):
    if yi*(w@xi+b)<=0: w=w+yi*xi; b=b+yi
    tr.append(f"$({int(w[0])},{int(w[1])}),{int(b)}$")
H21 = [
 (r"Entrene AND con $\eta=1$, $\vec w=(0,0)$, $b=0$ y etiquetas $\{-1,+1\}$. Escriba $(\vec w,b)$ después de cada ejemplo de la primera época.", "; ".join(tr)+"."),
 (r"Con $\vec w=(2,2)$ y $b=-1$, clasifique los cuatro puntos de la tabla de verdad. ¿Qué función lógica representa?", r"$-1,+1,+1,+1$: OR."),
 (r"Proponga pesos y sesgo para NAND.", r"Por ejemplo $\vec w=(-1,-1)$, $b=1.5$."),
 (r"Calcule la distancia del punto $(1,1)$ a la recta $x_1+x_2-0.5=0$.", f"$1.5/\\sqrt 2={f(1.5/sqrt(2))}$."),
 (r"Agregue la variable $x_3=x_1x_2$ y encuentre pesos que resuelvan XOR con un solo perceptrón.", r"Por ejemplo $\vec w=(1,1,-2)$, $b=-0.5$."),
 (r"Un ejemplo $(\vec x,y)=((2,1),+1)$ está mal clasificado con $\vec w=(-1,0)$, $b=0$. Aplique una actualización con $\eta=0.5$.", r"$\vec w=(0,0.5)$, $b=0.5$."),
]
C21 = [r"Verifique los ejercicios 1 y 2 con la clase \texttt{Perceptron} del capítulo.",
 r"Compare con \texttt{sklearn.linear\_model.Perceptron} en versicolor frente a virginica.",
 r"Implemente el perceptrón promediado y compárelo en datos no separables.",
 r"Grafique la frontera del perceptrón después de cada época en el ejemplo de Iris.",
 r"Estudie el efecto de $\eta$ en el número de épocas para datos estandarizados y sin estandarizar.",
 r"Aplique el perceptrón a Breast Cancer y compárelo con la regresión logística."]
E['21'] = (H21, C21)

# ---------------- Capítulo 22
sm=np.exp([2,1,0]); sm=sm/sm.sum()
H22 = [
 (r"Cuente los parámetros de una red 4–5–3.", r"$4\cdot5+5+5\cdot3+3=43$."),
 (r"Calcule el número de parámetros de la red $(64,128,64,10)$ para \texttt{digits}.", f"${64*128+128+128*64+64+64*10+10}$."),
 (r"Con $\vec W=\begin{psmallmatrix}1&-1\\2&0\end{psmallmatrix}$ (filas = neuronas), $\vec b=(0,-1)$ y ReLU, calcule la capa oculta para $\vec x=(1,2)$.", r"$\vec z=(-1,1)$; $\vec h=(0,1)$."),
 (r"Calcule $\mathrm{softmax}(2,1,0)$.", f"$({', '.join(f(v) for v in sm)})$."),
 (r"Si la clase verdadera es la primera, ¿cuál es la entropía cruzada del ejercicio anterior?", f"$-\\ln {f(sm[0])}={f(-log(sm[0]))}$."),
 (r"Diseñe con función escalón una neurona que calcule NOR y otra que calcule AND.", r"NOR: $\vec w=(-1,-1)$, $b=0.5$; AND: $\vec w=(1,1)$, $b=-1.5$."),
]
C22 = [r"Verifique los ejercicios 1 y 2 con \texttt{coefs\_} e \texttt{intercepts\_}.",
 r"Repita la comparación de \texttt{digits} con cinco semillas y reporte media y desviación estándar.",
 r"Ajuste \texttt{MLPRegressor} a \texttt{diabetes} y compárelo con la regresión múltiple.",
 r"Grafique \texttt{loss\_curve\_} con \texttt{learning\_rate\_init} de 0.0001, 0.001 y 0.1.",
 r"Implemente el paso hacia adelante de un MLP con NumPy usando los pesos de un modelo de scikit-learn y verifique las probabilidades.",
 r"Compare \texttt{solver=\"adam\"}, \texttt{\"sgd\"} y \texttt{\"lbfgs\"} en medias lunas."]
E['22'] = (H22, C22)

# ---------------- Capítulo 23
p0=sig(0)
H23 = [
 (r"Calcule $\sigma'(0)$, $\tanh'(0)$ y $\mathrm{ReLU}'(-1)$.", r"0.25, 1 y 0."),
 (r"Una neurona sigmoide con $w=0$, $b=0$ recibe $x=1$ con $y=0$. Calcule el gradiente de la entropía cruzada y actualice con $\eta=1$.", r"$p=0.5$; $\partial\mathcal L/\partial w=0.5$, $\partial\mathcal L/\partial b=0.5$; $w=-0.5$, $b=-0.5$."),
 (r"Si cada capa multiplica el gradiente por la derivada máxima de la sigmoide, ¿cuánto queda después de 10 capas?", f"$0.25^{{10}}\\approx{0.25**10:.1e}$."),
 (r"Red $x\to h=\tanh(w_1x)\to\hat y=w_2h$ con pérdida $(\hat y-y)^2/2$, $x=1$, $y=1$, $w_1=0.5$, $w_2=1$. Calcule $\partial\mathcal L/\partial w_2$ y $\partial\mathcal L/\partial w_1$.",
  f"$h={f(np.tanh(.5))}$, $\\hat y-y={f(np.tanh(.5)-1)}$; $\\partial\\mathcal L/\\partial w_2={f((np.tanh(.5)-1)*np.tanh(.5))}$; $\\partial\\mathcal L/\\partial w_1={f((np.tanh(.5)-1)*(1-np.tanh(.5)**2))}$."),
 (r"Aproxime la derivada de $f(w)=w^2$ en $w=3$ con diferencia central y $\epsilon=0.01$.", r"$(9.0601-8.9401)/0.02=6$."),
 (r"Calcule la desviación estándar de inicialización He para una capa con 100 entradas.", f"$\\sqrt{{2/100}}={f(sqrt(0.02))}$."),
]
C23 = [r"Verifique los ejercicios 2 y 4 con NumPy.",
 r"Sustituya ReLU por tanh en la red del capítulo y modifique la derivada correspondiente.",
 r"Agregue una segunda capa oculta y derive e implemente sus ecuaciones.",
 r"Implemente descenso de gradiente con minilotes de 32 ejemplos y compare las curvas de pérdida.",
 r"Separe 25\,\% de los datos para prueba y reporte la exactitud de generalización.",
 r"Implemente Leaky ReLU y repita el ejemplo básico con $\eta=0.5$. ¿Sigue muriendo la neurona?"]
E['23'] = (H23, C23)

# ---------------- Capítulo 24
img=np.array([[1,2,0,1],[0,1,3,1],[2,0,1,0],[1,1,0,2]]); K=np.array([[1,0],[0,-1]])
Sm=np.array([[np.sum(img[i:i+2,j:j+2]*K) for j in range(3)] for i in range(3)])
mp=img.reshape(2,2,2,2).max(axis=(1,3)); ap=img.reshape(2,2,2,2).mean(axis=(1,3))
mat=lambda M: r"\begin{psmallmatrix}"+r"\\".join("&".join(f"{v:g}" for v in r) for r in M)+r"\end{psmallmatrix}"
H24 = [
 (r"Calcule el tamaño de salida para: (a) entrada 28, filtro 5, relleno 2, paso 1; (b) entrada 32, filtro 3, relleno 0, paso 2.", r"(a) 28; (b) 15."),
 (r"Aplique el filtro $\begin{pmatrix}1&0\\0&-1\end{pmatrix}$ a $X="+mat(img).replace("psmallmatrix","pmatrix")+r"$ (sin relleno, paso 1).", f"${mat(Sm)}$."),
 (r"Aplique max-pooling $2\times2$ con paso 2 a la matriz $X$ del ejercicio anterior.", f"${mat(mp)}$."),
 (r"Repita con average-pooling.", f"${mat(ap)}$."),
 (r"¿Cuántos parámetros tiene una capa convolucional con 3 canales de entrada y 16 filtros de $3\times3$?", r"$16(3\cdot3\cdot3+1)=448$."),
 (r"Compare con una capa densa que conecte una imagen de $32\times32\times3$ con 16 neuronas.", f"${32*32*3*16+16}$ parámetros."),
]
C24 = [r"Verifique los ejercicios 2 a 4 con NumPy.",
 r"Diseñe un filtro de bordes horizontales y aplíquelo al dígito del código~24.2.",
 r"En Colab, agregue una segunda capa convolucional a la red de PyTorch y compare.",
 r"Entrene la red de PyTorch con MNIST (\texttt{torchvision.datasets.MNIST}) y reporte la exactitud de prueba.",
 r"Visualice los 16 filtros aprendidos por la CNN en NumPy como imágenes de $3\times3$.",
 r"Desplace las imágenes de prueba un píxel y compare cuánto cae la exactitud de la CNN y de la regresión logística."]
E['24'] = (H24, C24)

# ---------------- Escritura
import pathlib
out = (pathlib.Path(__file__).resolve().parent.parent/'libro'/'ejercicios'); out.mkdir(exist_ok=True)
sol = [r"\chapter{Respuestas de los ejercicios a mano}", r"Se incluyen respuestas breves de los ejercicios de la sección \emph{A mano} de cada capítulo. Los valores numéricos se calcularon con código y se redondearon a tres decimales.", ""]
for cap,(H,Cc) in E.items():
    t = [r"\section{Ejercicios}", r"\subsection*{A mano}", r"\begin{enumerate}"]
    t += [r"\item "+h for h,_ in H] + [r"\end{enumerate}", r"\subsection*{Con código}", r"\begin{enumerate}[resume]"]
    t += [r"\item "+c for c in Cc] + [r"\end{enumerate}"]
    (out/f"ej{cap}.tex").write_text("\n".join(t)+"\n")
    sol += [rf"\section*{{Capítulo {int(cap)}}}", r"\begin{enumerate}"] + [r"\item "+a for _,a in H] + [r"\end{enumerate}"]
(pathlib.Path(__file__).resolve().parent.parent/'libro'/'respuestas.tex').write_text("\n".join(sol)+"\n")
print(sum(len(H)+len(Cc) for H,Cc in E.values()), "ejercicios")
for cap in ['10','11','16','18','24']:
    print(cap, [a for _,a in E[cap][0]][:5])
