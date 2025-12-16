import polars as pl
import pandas as pd
import re
from openai import AzureOpenAI
import os, json
from dotenv import load_dotenv
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import time

load_dotenv(".env")

client = AzureOpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    api_version=os.environ["API_VERSION"],
    azure_endpoint=os.environ["OPENAI_API_BASE"],
    organization=os.environ["OPENAI_ORGANIZATION"],
)

CATEGORY_SCHEMA = {
    "type": "object",
    "properties": {
        cat: {"type": "number"} for cat in [
            "Beef","Pork","Chicken","Fish","Milk","Cheese","Eggs","Grains",
            "Vegetables","Fruit","Potatoes","Beans","Nuts","Liquids",
            "Coffee and tea","Oils","Sugars","Spices","Non Specific"
        ]
    },
    "required": [
        "Beef","Pork","Chicken","Fish","Milk","Cheese","Eggs","Grains",
        "Vegetables","Fruit","Potatoes","Beans","Nuts","Liquids",
        "Coffee and tea","Oils","Sugars","Spices","Non Specific"
    ],
    "additionalProperties": False
}

SYSTEM_INSTRUCTIONS = """
You are a classifier that determines what percentage of a food item belongs to each food category.

If the item is not food:
- Non Specific = 1.0
- All other categories = 0.0

If the item is food:
- Assign percentages based on reasonable ingredient proportions.
- All values must be decimal floats.
- All values must sum to exactly 1.000.
- Cannot be non specific.

Only output valid JSON matching the schema.
"""

def classify_food(text, max_retries=5):
    """Classify food with retries and error logging."""
    delay = 1
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                    {"role": "user", "content": text},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "food_percentages",
                        "schema": CATEGORY_SCHEMA,
                        "strict": True,
                    },
                },
                temperature=0,
            )
            return json.loads(response.choices[0].message.content)

        except Exception as e:
            print(f"[ERROR] '{text}' failed on attempt {attempt+1}: {e}")
            time.sleep(delay)
            delay *= 2

    print(f"[FAILURE] Could not classify '{text}'. Filling Non Specific = 1.")
    return {k: 1.0 if k == "Non Specific" else 0.0 for k in CATEGORY_SCHEMA["properties"]}


def worker(row_index, text):
    """Thread worker: runs classification and returns dict."""
    return row_index, classify_food(text)

def main(foods):
    new_food = foods
    baseline_food = pd.read_excel("food_df_2024.xlsx")

    # Normalize text fields
    new_food["Voucher Line Descr"] = new_food["Voucher Line Descr"].str.lower()
    baseline_food["Voucher Line Descr"] = baseline_food["Voucher Line Descr"].str.lower()
    new_food["Account Descr"] = new_food["Account Descr"].str.lower()

    # Aggregate duplicate voucher lines
    new_food = (
        new_food.groupby(["Account Descr", "Voucher Line Descr"])
        .agg({"Sum of Merchandise Amt": "sum"})
        .reset_index()
    )

    baseline_food = baseline_food.drop(columns=["Account Descr"])
    merged = new_food.merge(baseline_food, how="left", on=["Voucher Line Descr"])
    merged = merged.drop_duplicates(subset=["Account Descr", "Voucher Line Descr"])

    merged = merged.fillna(0)
    cols_to_sum = merged.columns[3:]

    print("Starting sequential processing...")

    total = len(merged)

    for i, row in merged.iterrows():
        if i % 25 == 0:
            print(f"{i}/{total} processed ({i/total:.1%})")

        # If baseline categories already filled, skip
        if row[cols_to_sum].sum() != 0:
            continue

        text = row["Voucher Line Descr"]
        result = classify_food(text)

        # assign result dict into dataframe
        for key, value in result.items():
            merged.at[i, key] = value

    return merged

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

print('df_with_food created')

foods = df_with_food.filter(pl.col('is_food').cast(pl.Int32) == 1).select(pl.col(['Voucher Line Descr', 'Vendor Name1', 'Account Descr', 'Sum of Merchandise Amt'])).collect()
foods = foods.filter(
    pl.col("Account Descr").is_in(
        foods["Account Descr"].value_counts()
        .filter(pl.col("count") > 10)
        .select("Account Descr")
        .to_series()
    )
)

foods = foods.sort('Account Descr')

foods = foods.group_by(["Account Descr", "Voucher Line Descr"]).agg(
    pl.col("Sum of Merchandise Amt").sum()
)

foods = main(foods.to_pandas())
foods.loc[foods['Non Specific'] == .132, 'Non Specific'] = 1
foods = pl.from_pandas(foods)

def clean_sheet_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9 ]+", " ", str(name))
    name = re.sub(r"\s+", " ", name).strip()
    return name[:31]

total_shape = 0

with pd.ExcelWriter("food_spreadsheet.xlsx", engine="xlsxwriter") as writer:
    for name, group in foods.group_by('Account Descr'):
        name = clean_sheet_name(str(name))

        total_shape += group.height
        group.to_pandas().to_excel(writer, sheet_name=str(name)[:31], index=False)


