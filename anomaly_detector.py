from pathlib import Path
import pandas as pd
from rapidfuzz import fuzz          # fuzzy text similarity (0-100)
from sklearn.ensemble import IsolationForest   # ML: finds the "odd ones out"

BASE = Path(__file__).resolve().parent
PARSED_CSV = BASE / "output" / "parsed_invoices.csv"  # INPUT: table from parser.py
SPLIT_CSV = BASE / "evaluation" / "field_truth.csv"   # we read ONLY the 'split' column from this
FINAL_CSV = BASE / "output" / "final_invoices.csv"     # OUTPUT: the deliverable CSV

AS_OF = pd.Timestamp("2025-04-01")
MAX_AGE_DAYS = 90
TOLERANCE = 0.01
FUZZY_THRESHOLD = 80                # invoice numbers at least 80% similar
MIN_HISTORY = 5                     # need 5+ earlier invoices for a Z-score
Z_LIMIT = 3                         # flag amounts more than 3 "wobbles" from normal
IF_FEATURES = ["quantity", "unit_price", "total"]      # what Isolation Forest looks at
IF_CONTAMINATION = 0.02                                # chosen using the validation split

OUTPUT_COLUMNS = ["document_id", "vendor", "invoice_number_ocr", "invoice_number", "date",
                  "currency", "item", "quantity", "unit_price", "subtotal", "tax", "total",
                  "split", "amount_zscore", "if_score", "isanomaly", "anomalyreason"]
REQUIRED = ["vendor","invoice_number","date","currency","quantity","unit_price","subtotal","total"]

def check_rules(row):
    reasons = []

    # Rule 1: missing fields
    for column in REQUIRED:
        if pd.isna(row[column]):
            reasons.append(f"missing_{column}")
    if pd.isna(row["tax"]):
        reasons.append("missing_tax")

    # Rule 2: quantity x unit price = subtotal?
    if pd.notna(row["quantity"]) and pd.notna(row["unit_price"]) and pd.notna(row["subtotal"]):
        expected_subtotal = row["quantity"] * row["unit_price"]
        if abs(expected_subtotal - row["subtotal"]) > TOLERANCE:
            reasons.append("line_total_mismatch")

    # Rule 3: subtotal + tax = total?
    if pd.notna(row["subtotal"]) and pd.notna(row["tax"]) and pd.notna(row["total"]):
        expected_total = row["subtotal"]+row["tax"]
        if abs(expected_total - row["total"]) > TOLERANCE:
            reasons.append("total_mismatch")

    # Rule 4: dates
    if pd.notna(row["date"]):
        if row["date"] > AS_OF:
            reasons.append("future_date")
        elif (AS_OF - row["date"]).days > MAX_AGE_DAYS:
            reasons.append("older_than_90_days")

    return reasons

def run_rule_checks(df):
    df["rule_reasons"] = df.apply(check_rules, axis=1)
    return df

def find_duplicates(df):
    """Layer B1: compare each invoice with every EARLIER invoice from the same vendor."""
    duplicate_of = [None] * len(df)       # one empty slot per invoice
    duplicate_type = [None] * len(df)

    for i in range(len(df)):
        current = df.iloc[i]
        for j in range(i):                # only invoices that came before this one
            earlier = df.iloc[j]

            if current["vendor"] != earlier["vendor"]:
                continue                  # different vendor: can't be a duplicate

            # Check 1: exact match on invoice number
            if current["invoice_number"] == earlier["invoice_number"]:
                duplicate_of[i] = earlier["document_id"]
                duplicate_type[i] = "duplicate_exact"
                break                     # found it, stop searching

            # Check 2: fuzzy match (catches OCR errors in the invoice number)
            similarity = fuzz.ratio(current["invoice_number"], earlier["invoice_number"])
            same_date = current["date"] == earlier["date"]
            same_total = abs(current["total"] - earlier["total"]) <= TOLERANCE
            if similarity >= FUZZY_THRESHOLD and same_date and same_total:
                duplicate_of[i] = earlier["document_id"]
                duplicate_type[i] = "duplicate_fuzzy"
                break

    df["duplicate_of"] = duplicate_of
    df["duplicate_type"] = duplicate_type
    return df


def vendor_zscores(df):
    """Layer B2: how unusual is each invoice's total compared with that vendor's EARLIER invoices?"""
    z_values = []
    for _, row in df.iterrows():
        history = df[
            (df["vendor"] == row["vendor"])
            & (df["currency"] == row["currency"])
            & (df["date"] < row["date"])
        ]["total"]

        if len(history) < MIN_HISTORY or history.std() == 0:
            z_values.append(None)         # not enough history to judge
            continue

        z = (row["total"] - history.mean()) / history.std()
        z_values.append(z)

    df["amount_zscore"] = z_values
    return df

def isolation_forest_flags(df):
    """Layer C: train Isolation Forest on the train split, then score every invoice."""
    splits = pd.read_csv(SPLIT_CSV, usecols=["document_id", "split"])   # ONLY the split column
    df = df.merge(splits, on="document_id", how="left")

    train = df[df["split"] == "train"]
    model = IsolationForest(n_estimators=200, contamination=IF_CONTAMINATION, random_state=42)
    model.fit(train[IF_FEATURES])                                   # learn what "normal" looks like

    df["if_score"] = model.decision_function(df[IF_FEATURES])       # lower = more unusual
    df["if_flag"] = model.predict(df[IF_FEATURES]) == -1            # -1 means "outlier"
    return df


def combine_reasons(row):
    """Collect every reason from every layer into one readable text."""
    reasons = list(row["rule_reasons"])                                       # Layer A
    if pd.notna(row["duplicate_of"]):                                          # Layer B1
        reasons.append(f"{row['duplicate_type']}_of_{row['duplicate_of']}")
    if pd.notna(row["amount_zscore"]) and abs(row["amount_zscore"]) > Z_LIMIT:  # Layer B2
        reasons.append(f"amount_outlier_z={row['amount_zscore']:.1f}")
    if row["if_flag"]:                                                         # Layer C
        reasons.append("isolation_forest_outlier")
    return "; ".join(reasons)

if __name__ == "__main__":
    df = pd.read_csv(PARSED_CSV, parse_dates=["date"])

    df = run_rule_checks(df)          # Layer A: maths, dates, missing fields
    df = find_duplicates(df)          # Layer B1: exact + fuzzy duplicates
    df = vendor_zscores(df)           # Layer B2: unusual amount for this vendor
    df = isolation_forest_flags(df)   # Layer C: ML odd-one-out

    df["anomalyreason"] = df.apply(combine_reasons, axis=1)
    df["isanomaly"] = df["anomalyreason"] != ""      # True if there's at least one reason

    df[OUTPUT_COLUMNS].to_csv(FINAL_CSV, index=False)

    print(f"Flagged {df['isanomaly'].sum()} of {len(df)} invoices:\n")
    print(df[df["isanomaly"]][["document_id", "anomalyreason"]].to_string())
    print("\nSaved final CSV to:", FINAL_CSV)
