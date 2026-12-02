import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def model_factories(svm_c=10.0, knn_neighbors=5, softmax_c=1.0):
    return {
        "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=svm_c, gamma="scale", class_weight="balanced")),
        "kNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=knn_neighbors, weights="distance")),
        "Softmax": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=softmax_c, max_iter=600, class_weight="balanced")),
    }


def compare_models(x_train, y_train, x_eval, y_eval):
    models = {}
    predictions = {}
    rows = []
    for name, factory in model_factories().items():
        model = factory()
        model.fit(x_train, y_train)
        predicted = model.predict(x_eval)
        models[name] = model
        predictions[name] = predicted
        rows.append({"model": name, "accuracy": accuracy_score(y_eval, predicted),
                     "macro_f1": f1_score(y_eval, predicted, average="macro", zero_division=0)})
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False), models, predictions
