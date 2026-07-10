import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def load_data(file_path):

    df = pd.read_csv(file_path)

    print("First 10 Rows")
    print(df.head(10), "\n")

    print("Shape")
    print(df.shape, "\n")

    print("Column Names")
    print(df.columns, "\n")

    print("Data Types")
    print(df.dtypes, "\n")

    print("Dataset Information")
    print(df.info(), "\n")

    print("Descriptive Statistics")
    print(df.describe(), "\n")

    return df