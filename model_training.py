
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def train_models(X, y, task):

    if len(X) < 10:
        raise ValueError("Please upload a dataset with at least 10 rows.")

    if task == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(random_state=42),
            "Decision Tree": DecisionTreeClassifier(random_state=42)
        }
        scoring = "accuracy"

    elif task == "regression":
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(random_state=42),
            "Decision Tree": DecisionTreeRegressor(random_state=42)
        }
        scoring = "r2"

    else:
        raise ValueError("Task must be classification or regression.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_columns = X.select_dtypes(include="number").columns
    categorical_columns = X.select_dtypes(exclude="number").columns

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    results = {}

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        try:
            cv_scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=3, scoring=scoring
            )
            selection_score = cv_scores.mean()

        except ValueError:
            selection_score = pipeline.score(X_train, y_train)

        results[name] = {
            "model": pipeline,
            "predictions": predictions,
            "actual": y_test,
            "score": selection_score,
            "test_score": pipeline.score(X_test, y_test)
        }

    return results


def select_best_model(results, task):

    if not results:
        raise ValueError("No models were trained.")

    best_model_name = max(
        results,
        key=lambda name: results[name]["score"]
    )

    return best_model_name, results[best_model_name]["model"]
