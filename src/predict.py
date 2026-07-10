import pandas as pd

def predict_price(model, X_test):

    predictions = model.predict(X_test)

    print("Predicted Prices")
    print(predictions)

    prediction_df = pd.DataFrame({
        "Predicted_Price": predictions
    })

    prediction_df.to_csv("output/predictions.csv", index=False)

    print("predictions.csv saved successfully")

    return predictions


import pandas as pd

def predict_new_car(model):

    new_car = pd.DataFrame({
        "Present_Price": [7.50],
        "Kms_Driven": [35000],
        "Fuel_Type": [2],        # Petrol
        "Seller_Type": [0],      # Dealer
        "Transmission": [1],     # Manual
        "Owner": [0],
        "Car_Age": [5]
    })

    price = model.predict(new_car)

    print("\nPredicted Price of New Car")
    print(price[0])