def maintenance_decision(anomaly_count):
    if anomaly_count > 25:
        return "CRITICAL: Immediate engine inspection required"
    if anomaly_count > 10:
        return "WARNING: Schedule maintenance soon"
    return "System operating normally"
