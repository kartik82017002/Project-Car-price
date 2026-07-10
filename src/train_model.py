from sklearn.model_selection import train_test_split

def split_data(df):

    # Features
    X = df.drop("Selling_Price", axis=1)

    # Target
    y = df["Selling_Price"]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )

    print("Training Data Shape")
    print(X_train.shape)

    print("Testing Data Shape")
    print(X_test.shape)

    return X_train, X_test, y_train, y_test

from sklearn.ensemble import RandomForestRegressor
def train_model(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Random Forest Model Trained Successfully")

    return model


from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor

def hyperparameter_tuning(X_train, y_train):

    model = RandomForestRegressor(random_state=42)

    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [5, 10, None],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("\nBest Parameters")
    print(grid.best_params_)

    print("\nBest Score")
    print(grid.best_score_)

    return grid.best_estimator_