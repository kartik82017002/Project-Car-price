import pandas as pd
import matplotlib.pyplot as plt

def eda(df):

    print("Missing Values")
    print(df.isnull().sum(), "\n")

    print("Duplicate Records")
    print(df.duplicated().sum(), "\n")

    print("Descriptive Statistics")
    print(df.describe(), "\n")

    # Histogram
    plt.figure(figsize=(6,4))
    plt.hist(df["Selling_Price"], bins=20)
    plt.title("Histogram of Selling Price")
    plt.xlabel("Selling Price")
    plt.ylabel("Frequency")
    plt.show()

    # Box Plot
    plt.figure(figsize=(6,4))
    plt.boxplot(df["Selling_Price"])
    plt.title("Box Plot of Selling Price")
    plt.show()

    # Scatter Plot
    plt.figure(figsize=(6,4))
    plt.scatter(df["Present_Price"], df["Selling_Price"])
    plt.title("Present Price vs Selling Price")
    plt.xlabel("Present Price")
    plt.ylabel("Selling Price")
    plt.show()

    # Correlation Matrix
    print("Correlation Matrix")
    print(df.corr(numeric_only=True))