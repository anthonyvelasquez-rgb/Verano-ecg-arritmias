import wfdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier


latidos = ["N", "L", "R", "A", "a", "J", "S", "V", "F", "e", "j", "E", "/", "f", "Q"]
pos = np.array([100, 400, 700, 850, 1300])
print(np.diff(pos))   # [300 300 150 450]

def cargar(registros):
    X, y = [], []
    for r in registros:
        senal = wfdb.rdrecord(f"data/mitdb/{r}").p_signal[:, 0]
        ann = wfdb.rdann(f"data/mitdb/{r}", "atr")
        es_latido = np.isin(ann.symbol, latidos)   # filtra lo que no es latido
        pos = ann.sample[es_latido]
        sim = np.array(ann.symbol)[es_latido]
        rr = np.diff(pos)
        media = rr.mean()

        for i in range(1, len(pos) - 1):
            p = pos[i]
            if p >= 90 and p + 90 <= len(senal):
                v = senal[p - 90 : p + 90]
                extra = [rr[i - 1] / media, rr[i] / media]
                X.append(np.append(v, extra))      # 180 + 2 columnas
                y.append(0 if sim[i] == "N" else 1)
    return np.array(X), np.array(y)

entrenamiento = ["106", "119", "208", "101", "108", "109", "112",
                 "115", "116", "118", "122", "124", "201", "203"]
prueba = ["200", "221", "233"]
wfdb.dl_database("mitdb", "data/mitdb", records=entrenamiento + prueba)

X_train, y_train = cargar(entrenamiento)
X_test, y_test = cargar(prueba)

modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_train, y_train)
pred = modelo.predict(X_test)

validacion = ["205", "209", "215", "223"]
wfdb.dl_database("mitdb", "data/mitdb", records=validacion)
X_val, y_val = cargar(validacion)

proba = modelo.predict_proba(X_val)[:, 1]   # probabilidad de "anormal"

for umbral in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
    p = (proba >= umbral).astype(int)
    print(umbral,
          "recall:", round(recall_score(y_val, p), 2),
          "precision:", round(precision_score(y_val, p), 2),
          "F1:", round(f1_score(y_val, p), 2))
    
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=["Normal", "Anormal"]))
final = ["210", "213", "214", "219", "228"]
wfdb.dl_database("mitdb", "data/mitdb", records=final)
X_final, y_final = cargar(final)

proba_final = modelo.predict_proba(X_final)[:, 1]
pred_final = (proba_final >= 0.3).astype(int)

print("EVALUACIÓN FINAL")
print(confusion_matrix(y_final, pred_final))
print(classification_report(y_final, pred_final, target_names=["Normal", "Anormal"]))
