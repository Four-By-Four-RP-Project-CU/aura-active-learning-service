#!/usr/bin/env python3
"""
Template script: export clinician-labeled docs from MongoDB into a CSV ready for retraining.

You will need:
- pymongo
- MONGO_URI
- DB_NAME
- COLLECTION_NAME

Assumption:
Each document stores a numeric feature snapshot at decision time:
  featuresSnapshot: { "age_years": 52, "IgE": 120, ... }
And your final label:
  clinicianFinalStatus: "ACCEPTED" | "NEED_REVIEW" | "REJECTED"

This script:
- pulls labeled docs
- flattens featuresSnapshot into columns
- creates clinicianFinalStatus_bin using positive labels (default NEED_REVIEW,REJECTED)
- writes a CSV
"""
import argparse
import os
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mongo_uri", default=os.getenv("MONGO_URI"))
    ap.add_argument("--db", default=os.getenv("DB_NAME", "aura"))
    ap.add_argument("--collection", default=os.getenv("COLLECTION_NAME", "clinical_reviews"))
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--label_col", default="clinicianFinalStatus")
    ap.add_argument("--positive_labels", default="NEED_REVIEW,REJECTED")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if not args.mongo_uri:
        raise SystemExit("Missing --mongo_uri or env MONGO_URI")

    from pymongo import MongoClient

    client = MongoClient(args.mongo_uri)
    col = client[args.db][args.collection]

    query = {args.label_col: {"$in": ["ACCEPTED", "NEED_REVIEW", "REJECTED"]}, "featuresSnapshot": {"$exists": True}}
    cursor = col.find(query)
    if args.limit and args.limit > 0:
        cursor = cursor.limit(args.limit)

    rows = []
    for doc in cursor:
        snap = doc.get("featuresSnapshot", {}) or {}
        row = dict(snap)
        row[args.label_col] = doc.get(args.label_col)
        row["caseId"] = doc.get("caseId")
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No labeled docs found with featuresSnapshot.")

    pos = {x.strip().upper() for x in args.positive_labels.split(",") if x.strip()}
    df[args.label_col + "_bin"] = df[args.label_col].astype(str).str.upper().apply(lambda v: 1 if v in pos else 0)

    df.to_csv(args.out_csv, index=False)
    print(f"✅ Wrote feedback CSV: {args.out_csv} rows={len(df)} cols={df.shape[1]}")


if __name__ == "__main__":
    main()
