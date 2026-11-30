# evaluate.py
# Mark the pipeline's results against the answer keys, and draw the report charts.
# Runs AFTER detection is finished - the answer keys are never used by the pipeline itself.

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
FINAL_CSV = BASE / "output" / "final_invoices.csv"
TRUTH_CSV = BASE / "evaluation" / "field_truth.csv"    # correct field values
LABELS_CSV = BASE / "evaluation" / "labels.csv"        # correct anomaly labels
CHART_DIR = BASE / "output" / "charts"

TEXT_FIELDS = ["vendor", "invoice_number", "date", "currency"]
NUMBER_FIELDS = ["quantity", "unit_price", "subtotal", "tax", "total"]


def field_accuracy(pred, truth):
    """How many fields did OCR + parsing extract correctly?"""
    merged = pred.merge(truth, on="document_id", suffixes=("", "_true"))
    print("Field extraction accuracy:")
    for field in TEXT_FIELDS:
        correct = (merged[field].astype(str) == merged[f"{field}_true"].astype(str)).sum()
        print(f"  {field:15} {correct}/{len(merged)} = {correct / len(merged):.1%}")
    for field in NUMBER_FIELDS:
        both_blank = merged[field].isna() & merged[f"{field}_true"].isna()   # missing tax counts as correct if both blank
        close = (merged[field] - merged[f"{field}_true"]).abs() <= 0.01
        correct = (both_blank | close).sum()
        print(f"  {field:15} {correct}/{len(merged)} = {correct / len(merged):.1%}")


def anomaly_scores(pred, labels):
    """Precision and recall of the anomaly flags."""
    merged = pred.merge(labels, on="document_id")
    predicted = merged["isanomaly"]
    actual = merged["is_anomaly"] == 1

    tp = (predicted & actual).sum()      # correctly flagged
    fp = (predicted & ~actual).sum()     # false alarms
    fn = (~predicted & actual).sum()     # missed

    print(f"\nAnomaly detection: TP={tp}  FP={fp}  FN={fn}")
    print(f"  Precision = {tp / (tp + fp):.1%}   Recall = {tp / (tp + fn):.1%}")

    print("\nRecall by issue type:")
    for issue, group in merged[actual].groupby("issue_type"):
        print(f"  {issue:20} {group['isanomaly'].sum()}/{len(group)}")


def make_charts(pred):
    """Box plot and scatter plot for the report."""
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    vendors = sorted(pred["vendor"].unique())

    # Chart 1: box plot of totals per vendor
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([pred.loc[pred["vendor"] == v, "total"] for v in vendors])
    ax.set_xticks(range(1, len(vendors) + 1), vendors)
    ax.set_title("Invoice totals by vendor (dots above the boxes are outliers)")
    ax.set_ylabel("Invoice total (USD)")
    fig.savefig(CHART_DIR / "boxplot_totals_by_vendor.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: scatter of unit price vs total, amount outliers in red
    flagged = pred["anomalyreason"].fillna("").str.contains("isolation_forest|amount_outlier")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pred.loc[~flagged, "unit_price"], pred.loc[~flagged, "total"], label="Normal amount", alpha=0.7)
    ax.scatter(pred.loc[flagged, "unit_price"], pred.loc[flagged, "total"], color="red", label="Flagged amount outlier")
    for _, row in pred[flagged].iterrows():
        ax.annotate(row["document_id"], (row["unit_price"], row["total"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_title("Unit price vs invoice total")
    ax.set_xlabel("Unit price (USD)")
    ax.set_ylabel("Invoice total (USD)")
    ax.legend()
    fig.savefig(CHART_DIR / "scatter_unitprice_vs_total.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("\nCharts saved to:", CHART_DIR)


if __name__ == "__main__":
    pred = pd.read_csv(FINAL_CSV)
    field_accuracy(pred, pd.read_csv(TRUTH_CSV))
    anomaly_scores(pred, pd.read_csv(LABELS_CSV))
    make_charts(pred)