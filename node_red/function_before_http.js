// Paste into a Node-RED function node BEFORE the HTTP Request node.
// The HTTP Request node should POST to:
// http://127.0.0.1:5000/predict_vertical_farming

msg.headers = {};
msg.headers["Content-Type"] = "application/json";

msg.payload = {
    month: msg.payload.month || 6,
    hour: msg.payload.hour || 12,
    rack_level: msg.payload.rack_level || 2,
    tray_position: msg.payload.tray_position || 2,
    plant_density: msg.payload.plant_density || 0.7,

    temperature: msg.payload.temperature || 26,
    humidity: msg.payload.humidity || 55,
    light_lux: msg.payload.light_lux || 500,
    radiation: msg.payload.radiation || 450,
    soil_moisture: msg.payload.soil_moisture || 45,
    water_level: msg.payload.water_level || 80,
    ec_salinity: msg.payload.ec_salinity || 1.7,
    ph: msg.payload.ph || 6.5,
    co2: msg.payload.co2 || 600
};

return msg;
