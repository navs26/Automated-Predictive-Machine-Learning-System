import plotly.express as px


def create_model_comparison_chart(results):
    model_names = list(results.keys())
    scores = [results[name]["score"] for name in model_names]

    fig = px.bar(
        x=model_names,
        y=scores,
        title="Model Performance Comparison",
        labels={
            "x": "Machine Learning Model",
            "y": "Performance Score"
        }
    )

    fig.update_layout(
        template="plotly_white",
        yaxis_range=[0, 1]
    )

    return fig


def create_prediction_chart(actual, predicted):
    fig = px.scatter(
        x=actual,
        y=predicted,
        title="Actual vs Predicted Values",
        labels={
            "x": "Actual Values",
            "y": "Predicted Values"
        }
    )

    return fig