// Node-RED function node BEFORE HTTP request
// This builds the payload for the vertical farming Flask API.

msg.headers = {
    "Content-Type": "application/json"
};

msg.payload = {
    temperature: Number(msg.payload.temperature || 30),
    humidity: Number(msg.payload.humidity || 60),
    light_lux: Number(msg.payload.light_lux || 9000),
    radiation: Number(msg.payload.radiation || 400),
    soil_moisture: Number(msg.payload.soil_moisture || 50),
    water_level: Number(msg.payload.water_level || 70),
    ec_salinity: Number(msg.payload.ec_salinity || 1.7),
    ph: Number(msg.payload.ph || 6.2),
    co2: Number(msg.payload.co2 || 650),
    rack_level: Number(msg.payload.rack_level || 2),
    tray_position: Number(msg.payload.tray_position || 3),
    plant_density: Number(msg.payload.plant_density || 0.75),
    month: Number(msg.payload.month || 6),
    hour: Number(msg.payload.hour || 12)
};

return msg;
