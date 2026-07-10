from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
import math

def evaluate_model(y_test, predictions):

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = math.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    print("\nModel Evaluation")
    print("Mean Absolute Error (MAE):", mae)
    print("Mean Squared Error (MSE):", mse)
    print("Root Mean Squared Error (RMSE):", rmse)
    print("R2 Score:", r2)


import matplotlib.pyplot as plt
def feature_importance(model, X_train):

    importance = model.feature_importances_
    features = X_train.columns

    plt.figure(figsize=(8,5))
    plt.bar(features, importance)

    plt.title("Feature Importance")
    plt.xlabel("Features")
    plt.ylabel("Importance")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig("output/feature_importance.png")

    plt.show()

    print("feature_importance.png saved successfully")