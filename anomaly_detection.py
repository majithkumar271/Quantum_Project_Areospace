from sklearn.ensemble import IsolationForest


def detect_faults(data):
    model = IsolationForest(contamination=0.08)
    model.fit(data)

    data = data.copy()
    data["anomaly"] = model.predict(data)

    anomalies = data[data["anomaly"] == -1]

    return data, anomalies
