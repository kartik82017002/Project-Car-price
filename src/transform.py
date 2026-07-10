import pandas as pd
from sklearn.preprocessing import LabelEncoder

def transform_data(df):

    le = LabelEncoder()

    df["Fuel_Type"] = le.fit_transform(df["Fuel_Type"])
    df["Seller_Type"] = le.fit_transform(df["Seller_Type"])
    df["Transmission"] = le.fit_transform(df["Transmission"])

    print("Transformed Data")
    print(df.head())

    df.to_csv("output/encoded_data.csv", index=False)
    print("encoded_data.csv saved successfully")

    return df