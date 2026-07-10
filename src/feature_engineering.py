import pandas as pd

def feature_engineering(df):

    # Create Car Age
    df["Car_Age"] = 2025 - df["Year"]

    # Drop Year column
    df.drop("Year", axis=1, inplace=True)

    # Drop Car_Name column
    df.drop("Car_Name", axis=1, inplace=True)

    print("Feature Engineering Completed")
    print(df.head())

    return df