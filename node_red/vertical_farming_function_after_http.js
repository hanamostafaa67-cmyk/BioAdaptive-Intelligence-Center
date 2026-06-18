// Node-RED function node AFTER HTTP request
// This prepares API result values for dashboard widgets or GPIO control.

let result = msg.payload;
let actions = result.actions || {};

msg.payload = {
    condition_mode: result.condition_mode,
    cluster: result.cluster,
    fan: actions.fan,
    misting: actions.misting,
    irrigation_level: actions.irrigation_level,
    irrigation_seconds: actions.irrigation_seconds,
    led_level: actions.led_level,
    nutrient_pump: actions.nutrient_pump,
    phone_alert: actions.phone_alert,
    risk_scores: result.risk_scores,
    confidence: result.confidence
};

return msg;
