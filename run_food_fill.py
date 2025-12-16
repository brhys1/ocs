from openai import AzureOpenAI
import os, json
from dotenv import load_dotenv
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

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

def classify_food(text):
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

def worker(row_index, text):
    """Thread worker: runs classification and returns dict."""
    return row_index, classify_food(text)

def main():
    new_food = pd.read_csv("foods.csv")
    baseline_food = pd.read_excel("food_df_2024.xlsx")

    new_food["Voucher Line Descr"] = new_food["Voucher Line Descr"].str.lower()
    baseline_food["Voucher Line Descr"] = baseline_food["Voucher Line Descr"].str.lower()
    new_food["Account Descr"] = new_food["Account Descr"].str.lower()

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

    merged = merged.sample(100).reset_index(drop=True)

    print("Starting parallel processing...")

    rows_to_classify = [
        (idx, row["Voucher Line Descr"])
        for idx, row in merged.iterrows()
        if row[cols_to_sum].sum() == 0
    ]

    with ThreadPoolExecutor(max_workers=30) as executor:
        futures = [
            executor.submit(worker, idx, text)
            for idx, text in rows_to_classify
        ]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Classifying"):
            row_index, result_dict = future.result()

            for key, value in result_dict.items():
                merged.loc[row_index, key] = value

    merged.to_csv("food_classified.csv", index=False)
    print("Done! Saved to food_classified.csv")

if __name__ == "__main__":
    main()
