import polars as pl
import pandas as pd
import re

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

df = pl.concat(dfs, how="vertical")

df = df.with_columns([
    pl.col("Sum of Merchandise Amt")
    .str.replace_all(",", "")
    .str.replace_all("_", "")
    .cast(pl.Float64)
])

lf_labeled = pl.scan_csv(
    "voucher_with_predictions.csv",
    schema_overrides={
        "Inv Item ID": pl.Utf8,
        "Sum of Merchandise Amt": pl.Utf8,
        "Sum of Monetary Amount": pl.Utf8,
    },
    infer_schema_length=0,
)

lf_labeled = lf_labeled.with_columns([
    pl.col("Sum of Merchandise Amt")
    .str.replace_all(",", "")
    .str.replace_all("_", "")
    .cast(pl.Float64)
])

df = df.with_row_index("idx")
lf_labeled = lf_labeled.with_row_index("idx")

df_with_food = df.join(
    lf_labeled.select(["idx", "is_food"]),
    on="idx",
    how="left"
)

print("Rows in merged df:", df_with_food.select(pl.len()).collect().item())
print(df_with_food.columns)

print(df_with_food.head(5).collect())

value_counts = (
    df_with_food.group_by("is_food")
      .agg(pl.len().alias("count"))
      .sort("count", descending=True)
)

print(value_counts.collect())

foods = df_with_food.filter(pl.col('is_food').cast(pl.Int32) == 1).select(pl.col(['Voucher Line Descr', 'Vendor Name1', 'Account Descr', 'Sum of Merchandise Amt'])).collect()
foods = foods.filter(
    pl.col("Account Descr").is_in(
        foods["Account Descr"].value_counts()
        .filter(pl.col("count") > 30)
        .select("Account Descr")
        .to_series()
    )
)

foods = foods.sort('Account Descr')

def clean_sheet_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9 ]+", " ", str(name))
    name = re.sub(r"\s+", " ", name).strip()
    return name[:31]

total_shape = 0

with pd.ExcelWriter("food_spreadsheet.xlsx", engine="xlsxwriter") as writer:
    for name, group in foods.group_by('Account Descr'):
        name = clean_sheet_name(str(name))
        group = group.select(pl.col(['Voucher Line Descr', 'Sum of Merchandise Amt']))
        group = group.group_by("Voucher Line Descr").agg(
            pl.col("Sum of Merchandise Amt").sum()
        )

        new_cols = [
            "Beef", "Pork", "Chicken", "Fish", "Milk", "Cheese", "Eggs",
            "Grains", "Vegetables", "Fruit", "Potatoes", "Beans", "Nuts",
            "Liquids", "Coffee and tea", "Oils", "Sugars", "Spices", "Sum"
        ]
        for col in new_cols:
            group = group.with_columns(pl.lit(None).alias(col))

        total_shape += group.height
        group.to_pandas().to_excel(writer, sheet_name=str(name)[:31], index=False)

