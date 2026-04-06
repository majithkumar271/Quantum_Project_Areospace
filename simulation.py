import numpy as np
import pandas as pd


def generate_engine_data():
    np.random.seed(42)

    samples = 300

    temperature = np.random.normal(75, 5, samples)
    vibration = np.random.normal(0.3, 0.08, samples)
    stress = np.random.normal(120, 10, samples)
    pressure = np.random.normal(40, 5, samples)

    # Inject anomalies in the tail
    temperature[250:] += 20
    vibration[250:] += 0.5
    stress[250:] += 40
    pressure[250:] += 10

    df = pd.DataFrame(
        {
            "temperature": temperature,
            "vibration": vibration,
            "stress": stress,
            "pressure": pressure,
        }
    )

    df.to_csv("data/simulated_engine_data.csv", index=False)

    return df
