import pandas as pd
import polars as pl
import numpy as np

naics = pd.read_excel('accounts_to_NAICS.xlsx')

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
    .cast(pl.Float64),
    pl.col("is_food").cast(pl.Int8)  
])

df = df.with_row_index("idx")
lf_labeled = lf_labeled.with_row_index("idx")

df = (
    df.join(lf_labeled.select(["idx", "is_food"]), on="idx", how="left")
      .filter(pl.col("is_food") == 0)
      .drop(["is_food", "idx"])
)

to_be_removed = [
    'Consultant Travel',
    'Domestic Travel - Other',
    'Domestic Travel Airfare',
    'Domestic Travel-Ground Transp',
    'Foreign Travel - Other',
    'Foreign Travel Airfare',
    'Foreign Travel-Ground Transp',
    'Interviewing - Travel',
    'Other Travel',
    'Post Season Air Transportation',
    'Post Season Ground Transport',
    'Profess. Development-Travel',
    'Recruiting - Off Campus',
    'Recruiting - On Campus',
    'Trainee Travel',
    'Bldgs - Fees',
    'Bldgs - General Contracts',
    'Bldgs - Telephone Installation',
    'Info Tech - Capital Expenses',
    'Info Tech-Non Capital Expenses',
    'Land/Building Purchases',
    'Non-Capitalized UM Fees'
]


p_gs = df.filter(~pl.col('Account Descr').is_in(to_be_removed))


#pull out student life
athletics = p_gs.filter(pl.col("Dept Grp Descr").str.to_lowercase().str.contains("athle"))
medical_school = p_gs.filter(pl.col("Dept Grp Descr").str.to_lowercase().str.contains("medical school"))
mm = p_gs.filter((pl.col("Dept Grp Descr").str.to_lowercase().str.contains("medic")) & ~(pl.col("Dept Grp Descr").str.to_lowercase().str.contains("medical school"))) #add umich health and same filter as last time just without medical school
student_life = p_gs.filter(pl.col('Dept Descr').str.to_lowercase().str.contains("student life"))
flint = p_gs.filter(pl.col('Dept Grp Campus Descr') == 'Univ of Mich Flint')
dbn = p_gs.filter(pl.col('Dept Grp Campus Descr') == 'Univ of Mich Dearborn')
aa = (
    p_gs.filter(pl.col("Dept Grp Campus Descr") == "Univ of Mich-Ann-Arbor")
      .filter(~pl.col("Dept Grp Descr").str.to_lowercase().str.contains("athle"))
      .filter(~pl.col("Dept Grp Descr").str.to_lowercase().str.contains("medic"))
)

groups = {'Total P&Gs': p_gs, 'IA': athletics, 'MM' : mm ,'MED' : medical_school, 'Student Life' : student_life, 'FLINT' : flint, 'DBN': dbn, 'AA' : aa}

naics_pl = pl.read_excel("accounts_to_NAICS.xlsx").rename({"Account Disc": "Account Descr"}).lazy()
emissions_pl = (
    pl.read_csv("../SupplyChainGHGEmissionFactors_v1.3.0_NAICS_CO2e_USD2022 (1).csv")
    .select([
        "2017 NAICS Code",
        "2017 NAICS Title",
        "Supply Chain Emission Factors without Margins",
    ])
).lazy()

df_summary = None

with pd.ExcelWriter("pivot.xlsx", engine="xlsxwriter") as writer:
    for name, lf in groups.items():
        pivot = lf.group_by(["Account Grp Descr", "Account Descr"]).agg(pl.col("Sum of Merchandise Amt").sum())

        merged = pivot.join(naics_pl, on="Account Descr", how="left").join(emissions_pl, on="2017 NAICS Code", how="inner")

        merged = merged.with_columns((pl.col("2017 NAICS Code").is_null().cast(pl.Int8)).alias("Sort")).sort(["Sort", "Account Grp Descr", "Account Descr"]).drop("Sort")

        merged = merged.with_columns(
            (pl.col("Sum of Merchandise Amt") / 1000 * pl.col("Supply Chain Emission Factors without Margins"))
            .alias("MTCO2 Emissions")
        )

        if df_summary is None:
            df_summary = merged.select([
                "Account Grp Descr",
                "Account Descr",
                "2017 NAICS Code",
                "2017 NAICS Title",
                "Supply Chain Emission Factors without Margins",
            ])

        df_summary = df_summary.join(
            merged.select([
                "Account Grp Descr",
                "Account Descr",
                pl.col("Sum of Merchandise Amt").alias(f"Sum of Merchandise Amt: {name}")
            ]),
            on=["Account Grp Descr", "Account Descr"],
            how="left"
        ).with_columns(
            (pl.col(f"Sum of Merchandise Amt: {name}") / 1000 *
             pl.col("Supply Chain Emission Factors without Margins")).alias(f"MTCO2: {name}")
        )

        merged.collect().to_pandas().to_excel(writer, sheet_name=f"{name}", index=False)

    pivot = df.group_by(["Account Grp Descr", "Account Descr"]).agg(pl.col("Sum of Merchandise Amt").sum())

    merged = pivot.join(naics_pl, on="Account Descr", how="left").join(emissions_pl, on="2017 NAICS Code", how="left")

    non_pgs = merged.filter((pl.col('Account Descr').is_in(to_be_removed)) | (pl.col('2017 NAICS Code').is_null()))

    non_pgs = non_pgs.with_columns((pl.col("2017 NAICS Code").is_null().cast(pl.Int8)).alias("Sort")).sort(["Sort", "Account Grp Descr", "Account Descr"]).drop("Sort")

    non_pgs = non_pgs.with_columns(
        (pl.col("Sum of Merchandise Amt") * pl.col("Supply Chain Emission Factors without Margins"))
        .alias("MTCO2 Emissions")
    )

    non_pgs.collect().to_pandas().to_excel(writer, sheet_name=f"Non P&Gs", index=False)

    df_summary.collect().to_pandas().to_excel(writer, sheet_name="summary", index=False)
