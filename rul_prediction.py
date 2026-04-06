import numpy as np
from sklearn.ensemble import RandomForestRegressor


def predict_rul(data):
    X = data.drop("anomaly", axis=1)
    y = np.linspace(300, 0, len(data))

    model = RandomForestRegressor()
    model.fit(X, y)

    prediction = model.predict(X.tail(5))

    return prediction
