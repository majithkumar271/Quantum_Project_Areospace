import matplotlib
import matplotlib.pyplot as plt


matplotlib.use("Agg")


def digital_twin_graph(data, anomalies):
    plt.figure()
    plt.plot(data["temperature"], label="Temperature")
    plt.scatter(anomalies.index, anomalies["temperature"], color="red")

    plt.xlabel("Time Cycle")
    plt.ylabel("Temperature")
    plt.title("Digital Twin Aerospace Monitoring")
    plt.legend()

    plt.savefig("outputs/anomaly_plot.png")
    plt.close()
