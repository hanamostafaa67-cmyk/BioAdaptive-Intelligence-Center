# Plant Control Threshold References

## Scope

The dashboard uses simplified controlled-environment agriculture thresholds for a research prototype. They are intended to demonstrate how sensor patterns can become readable control actions. They are not universal crop prescriptions. Final setpoints should be calibrated by crop species, cultivar, growth stage, substrate, nutrient recipe, and the measured performance of the El Minya research rack.

| Control area | Prototype threshold / range | Dashboard response | Rationale and future tuning |
|---|---:|---|---|
| Fan / ventilation | Heat mode when temperature is above about **31.5 C** with radiation above **520 W/m2**; humidity mode above about **77% RH** | Fan ON | Ventilation removes sensible heat and helps reduce persistently high relative humidity. The exact temperature and humidity limits should be crop-specific. |
| Misting | Used during the combined high-temperature / high-radiation condition | Misting ON with fan | Misting provides evaporative cooling in a hot-dry climate. It is disabled during high humidity to avoid adding moisture when drying is required. |
| Irrigation | Soil moisture below about **34%**; high irrigation below this range | Irrigation HIGH | The percentage is a project sensor scale, not a universal volumetric-water-content prescription. Calibrate it against substrate water-holding capacity and crop response. |
| LED grow light | Light level below about **6,200 lux** | LED HIGH | Lux is used by the available sensor, while crop lighting is better commissioned using PAR/PPFD and daily light integral. The prototype threshold indicates insufficient measured light. |
| EC / salinity | EC/salinity above about **2.9** on the project scale | Flush irrigation + nutrient/water adjustment | Electrical conductivity represents dissolved-ion concentration. Suitable EC varies widely by crop and growth stage, so the prototype uses a conservative high-salinity warning band. |
| pH | Monitored around a general hydroponic target of approximately **5.5-6.5** | Monitoring / future dosing rule | pH affects nutrient availability. The current action map monitors pH but does not independently dose acid/base; later versions can add crop-specific dosing logic. |
| High humidity | Above about **77% RH** | Fan ON, misting OFF, irrigation LOW | High humidity reduces evaporative drying and can increase condensation and disease pressure. The response prioritizes air movement and avoids extra mist. |
| Water tank level | Below about **32%** | Irrigation STOP + refill alert | Stopping irrigation protects the pump and makes the low-reservoir condition explicit. The cutoff should be calibrated to tank geometry and pump intake height. |

## Sources

1. **Cornell University Controlled Environment Agriculture - Hydroponic Lettuce Handbook and CEA resources**  
   https://cea.cals.cornell.edu/education/cea-resources/

2. **University of Minnesota Extension - Small-scale hydroponics**  
   https://extension.umn.edu/planting-and-growing-guides/hydroponics-small-scale-production

3. **Michigan State University Extension - Reducing humidity in the greenhouse**  
   https://www.canr.msu.edu/news/reducing_humidity_in_the_greenhouse

4. **University of Arizona Controlled Environment Agriculture Center**  
   https://ceac.arizona.edu/

5. **USDA Agricultural Research Service - Controlled-environment and urban agriculture review**  
   https://www.ars.usda.gov/ARSUserFiles/40820/Shamshiri2018%20-%20controlled%20environment%20urban%20agriculture%20review.pdf

6. **Purdue University Extension - Greenhouse and indoor crop lighting resources**  
   https://www.extension.purdue.edu/extmedia/HO/HO-238-W.pdf

## Interpretation note

The sources establish the controlled-environment principles behind monitoring temperature, humidity, water, nutrient concentration, pH, and crop lighting. The exact numeric thresholds in this prototype are deliberately simplified engineering setpoints derived for the simulated dataset and action demonstration. They should be validated experimentally before physical crop control.
