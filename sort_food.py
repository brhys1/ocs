import polars as pl
import pandas as pd
import joblib 

model = joblib.load("food_classifier.pkl")

dfs = []
for i in range(1, 10):
    lf = pl.scan_csv(
        f"../FY25_Vocher_Data_{i}.csv",
        schema_overrides={
            "Inv Item ID": pl.Utf8,
            "Sum of Merchandise Amt": pl.Utf8,
            "Sum of Monetary Amount": pl.Utf8,
        },
        infer_schema_length=0,
    )
    dfs.append(lf)

lf_all = pl.concat(dfs, how="vertical")

lf_all = lf_all.select(["Voucher Line Descr", "Account Descr", "Vendor Name1", "Sum of Merchandise Amt"])

BATCH_SIZE = 100_000
batches = lf_all.collect().iter_slices(n_rows=BATCH_SIZE)

results = []

for i, batch in enumerate(batches):
    print(f"Processing batch {i+1}...")
    
    pdf = batch.to_pandas()

    pdf["text_input"] = (
        pdf["Voucher Line Descr"].fillna("").astype(str) + " " + 
        pdf["Vendor Name1"].fillna("").astype(str) + " " + 
        pdf['Account Descr'].fillna("").astype(str)
    )

    # Predict using the saved pipeline
    pdf["is_food"] = model.predict(pdf["text_input"])

    pl_batch = pl.from_pandas(pdf)
    results.append(pl_batch)

final_df = pl.concat(results)

final_df.write_csv("voucher_with_predictions.csv")
