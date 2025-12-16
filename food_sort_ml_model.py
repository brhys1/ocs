import polars as pl
import pandas as pd
import numpy as np

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, classification_report, confusion_matrix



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

foods = ['Bakery',
'Beverages',
'Dairy',
'Food',
'Food & Beverages',
'Food Staples',
'Frozen Food',
'Meat',
'Participant - M',
'Produce',
'Refreshments',
'Training Table Expense',
'Domestic Travel Meals',
'Foreign Travel Meals',
'Hosting',
'Bakery Non-Store', 
'Conference Meals - Internal', 
'Conference Meals - External', 
'Social Events', 
'Special Event',
'Food Concessions'
]

df_labeled = (
    df.with_columns([
        pl.when(pl.col("Account Descr").is_in(foods))
          .then(1).otherwise(0)
          .alias("is_food")
    ])
)

count_food = df_labeled.filter(pl.col("is_food") == True).select(pl.len()).collect().item()
print(count_food)

pdf = (df_labeled.with_columns( 
        pl.col("Voucher ID").hash(seed=42).mod(50).alias("bucket"))
        .filter(pl.col("bucket").is_in((0, 1, 2, 3, 4))) # ~1% sample 
        .collect() 
    ).to_pandas()
pdf['text'] = ( pdf["Voucher Line Descr"].fillna("") + " " + pdf["Vendor Name1"].fillna("") + " " + pdf['Account Descr'].fillna("") ) 

X = pdf['text'] 
y = pdf['is_food'] 

del pdf


X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=50000)),
    ("clf", LogisticRegression(max_iter=200, n_jobs=-1))
])

model.fit(X_train, y_train)
print("Validation accuracy:", model.score(X_test, y_test))

y_pred = model.predict(X_test)

# 2. Calculate the specific F1 Score for the "Food" class (1)
# 'binary' calculates F1 for the positive class (is_food=1)
f1 = f1_score(y_test, y_pred, average='binary')
print(f"F1 Score (Food Class): {f1:.4f}")

# 3. (Recommended) Print a full report to see Precision vs. Recall
# This helps you see if you are missing food items (low recall) or over-classifying (low precision)
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Non-Food', 'Food']))

# 4. (Optional) Confusion Matrix to see exact counts of errors
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

joblib.dump(model, "food_classifier.pkl")