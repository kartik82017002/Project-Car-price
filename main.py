from src.load_data import load_data
from src.eda import eda
from src.feature_engineering import feature_engineering
from src.transform import transform_data
from src.train_model import split_data, train_model
from src.predict import predict_price
from src.evaluate import evaluate_model
from src.train_model import split_data, train_model, hyperparameter_tuning
from src.evaluate import evaluate_model, feature_importance
from src.predict import predict_price, predict_new_car

df = load_data("data/car data.csv")

eda(df)

df = feature_engineering(df)

df = transform_data(df)

X_train, X_test, y_train, y_test = split_data(df)

model = train_model(X_train, y_train)

predictions = predict_price(model, X_test)

evaluate_model(y_test, predictions)

model = hyperparameter_tuning(X_train, y_train)

feature_importance(model, X_train)

predict_new_car(model)