from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from io import BytesIO


def generate_pdf_report(analysis, metrics, best_model_name):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()
    content = []

    content.append(
        Paragraph(
            "Automated Predictive Machine Learning System",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph("Dataset Analysis Report", styles["Heading2"])
    )

    data = [
        ["Dataset Information", "Details"],
        ["Total Rows", str(analysis["rows"])],
        ["Total Columns", str(analysis["columns"])],
        ["Duplicate Rows", str(analysis["duplicate_rows"])]
    ]

    table = Table(data)
    table.setStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
        ("PADDING", (0, 0), (-1, -1), 8)
    ])

    content.append(table)
    content.append(Spacer(1, 20))

    content.append(
        Paragraph("Best Machine Learning Model", styles["Heading2"])
    )

    content.append(
        Paragraph(str(best_model_name), styles["Normal"])
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph("Model Evaluation", styles["Heading2"])
    )

    metric_data = [["Metric", "Score"]]

    for name, value in metrics.items():
        metric_data.append([name, str(round(value, 4))])

    metric_table = Table(metric_data)

    metric_table.setStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
        ("GRID", (0, 0), (-1, -1), 1, colors.black),
        ("PADDING", (0, 0), (-1, -1), 8)
    ])

    content.append(metric_table)

    pdf.build(content)

    buffer.seek(0)

    return buffer