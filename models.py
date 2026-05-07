import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


class AlcoholLogisticModel:
    """
    Modelo de Regresión Logística para predecir la positividad en alcohol.
    """

    def __init__(self, max_iter=1000, random_state=42):
        self.model = LogisticRegression(
            max_iter=max_iter,
            solver="liblinear",
            class_weight="balanced",
            random_state=random_state
        )

    def fit(self, X_train, y_train):
        """Entrena el modelo."""
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """Devuelve predicciones binarias (0/1)."""
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """Devuelve la probabilidad de clase positiva (1)."""
        return self.model.predict_proba(X_test)[:, 1]

    def evaluate(self, X_test, y_test):
        """Calcula métricas y devuelve un diccionario."""
        y_pred = self.predict(X_test)
        return {
            "accuracy": accuracy_score(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "classification_report": classification_report(y_test, y_pred)
        }

    def save_model(self, path="alcohol_logistic_model.pkl"):
        """Guarda el modelo entrenado en disco."""
        joblib.dump(self.model, path)

    def load_model(self, path="alcohol_logistic_model.pkl"):
        """Carga un modelo guardado desde disco."""
        self.model = joblib.load(path)


