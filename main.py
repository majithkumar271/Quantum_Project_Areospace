from simulation import generate_engine_data
from preprocessing import preprocess_data
from anomaly_detection import detect_faults
from digital_twin import digital_twin_graph
from rul_prediction import predict_rul
from reinforcement_learning import maintenance_decision
from quantum_optimizer import run_quantum_model


print("Generating Aerospace Simulation Data")
generate_engine_data()

scaled, data = preprocess_data()
data, anomalies = detect_faults(data)

digital_twin_graph(data, anomalies)

print("Maintenance Recommendation")
print(maintenance_decision(len(anomalies)))

print("Remaining Useful Life")
print(predict_rul(data))

print("Quantum Optimization Result")
print(run_quantum_model())
