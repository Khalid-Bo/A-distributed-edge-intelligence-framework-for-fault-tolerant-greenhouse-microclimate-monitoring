"""MICGMS: distributed edge intelligence for fault-tolerant microclimate monitoring.

Mist layer (sensor node): MIP rebuilds ONE lost sensor from the node's other sensors.
Edge layer (coordinator): TSMP forecasts SEVERAL lost sensors or a lost node from its history.
"""
VARIABLES = ("temperature", "humidity", "illuminance", "eco2", "tvoc")
UNITS = {"temperature": "°C", "humidity": "%", "illuminance": "lx", "eco2": "ppm", "tvoc": "ppb"}
STEP_MIN = 10
