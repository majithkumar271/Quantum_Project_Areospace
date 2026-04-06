import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

from simulation import generate_engine_data


def preprocess_data():
    if not os.path.exists("data/simulated_engine_data.csv"):
        generate_engine_data()

    data = pd.read_csv("data/simulated_engine_data.csv")

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)

    return scaled_data, data
