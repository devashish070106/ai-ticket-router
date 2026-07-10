"""
predict_batch.py
-----------------
Route many tickets at once from a CSV file (e.g. a queue of new incoming
tickets) and write the predictions to an output CSV.

Usage:
    python src/predict_batch.py --input new_tickets.csv --output routed.csv

Input CSV must have at least 'subject' and 'body' columns (subject may be
empty/missing).
"""

import argparse
from pathlib import Path

import pandas as pd
from router import TicketRouter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV with subject,body columns")
    parser.add_argument("--output", required=True, help="Where to write results CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if "subject" not in df.columns:
        df["subject"] = ""
    if "body" not in df.columns:
        raise ValueError("Input CSV must have a 'body' column")

    print("Loading models...")
    router = TicketRouter()

    categories, cat_confidences, priorities, pri_confidences = [], [], [], []
    sentiments, sent_confidences = [], []
    for _, row in df.iterrows():
        result = router.route(str(row.get("subject", "")), str(row["body"]))
        categories.append(result["category"]["prediction"])
        cat_confidences.append(result["category"]["confidence"])
        priorities.append(result["priority"]["prediction"])
        pri_confidences.append(result["priority"]["confidence"])
        sentiments.append(result["sentiment"]["prediction"])
        sent_confidences.append(result["sentiment"]["confidence"])

    df["predicted_category"] = categories
    df["category_confidence"] = cat_confidences
    df["predicted_priority"] = priorities
    df["priority_confidence"] = pri_confidences
    df["predicted_sentiment"] = sentiments
    df["sentiment_confidence"] = sent_confidences

    df.to_csv(args.output, index=False)
    print(f"Routed {len(df)} tickets -> {args.output}")


if __name__ == "__main__":
    main()
