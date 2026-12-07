from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(actual, predicted, task):

    if task == "classification":

        return {
            "Accuracy": accuracy_score(actual, predicted),
            "Precision": precision_score(
                actual, predicted, average="weighted", zero_division=0
            ),
            "Recall": recall_score(
                actual, predicted, average="weighted", zero_division=0
            ),
            "F1 Score": f1_score(
                actual, predicted, average="weighted", zero_division=0
            )
        }

    else:

        return {
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": mean_squared_error(actual, predicted) ** 0.5,
            "R2 Score": r2_score(actual, predicted)
        }