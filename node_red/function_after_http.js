// Paste into a Node-RED function node AFTER the HTTP Request node.
// The HTTP Request node return type should be: parsed JSON object.

let cluster = msg.payload.cluster;
let mode = msg.payload.condition_mode;
let treeMode = msg.payload.decision_tree_mode;
let actions = msg.payload.actions;

msg.payload = {
    cluster: cluster,
    mode: mode,
    decision_tree_mode: treeMode,

    fan: actions.fan,
    misting: actions.misting,
    irrigation_level: actions.irrigation_level,
    irrigation_seconds: actions.irrigation_seconds,
    led_level: actions.led_level,
    nutrient_pump: actions.nutrient_pump,
    phone_alert: actions.phone_alert
};

return msg;
