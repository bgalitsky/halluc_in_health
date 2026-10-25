# Goal seeking invention experiment

These are generated design hypotheses tested in uncalibrated synthetic models. The report establishes neither real-world feasibility nor patent novelty. A failed search does not establish infeasibility. Numeric scores are transparent heuristics.

The source contains 19 cases. Missing ids: 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30. Supplemental cases are labeled below.

| Case | Scope | Best status | Goal | Predicted | Tested range | New feasible combinations |
|---|---|---|---:|---:|---|---:|
| 1 Centrifugal Pump Flow Optimization | document_detailed | invention_candidate_in_model | 95 | 102.1 | [94.19, 102.5] | 10 |
| 2 Heat Exchanger Temperature Control | document_detailed | refuted_candidate_in_model | 70 | 70.3 | [67.54, 72.3] | 0 |
| 3 Distillation Column Composition Control | document_detailed | invention_candidate_in_model | 97 | 100 | [99.43, 100.1] | 10 |
| 4 CSTR Reactor Conversion Optimization | document_detailed | invention_candidate_in_model | 94 | 99.67 | [93.23, 99.67] | 10 |
| 5 Wind Turbine Power Generation | document_detailed | invention_candidate_in_model | 1200 | 1339 | [1179, 1383] | 10 |
| 6 Battery Management System | document_detailed | invention_candidate_in_model | 90 | 99.45 | [89.02, 99.96] | 10 |
| 7 HVAC System Temperature Control | document_detailed | invention_candidate_in_model | 22 | 21.9 | [21.62, 22.44] | 1 |
| 8 Water Treatment Plant | document_detailed | invention_candidate_in_model | 0.3 | 0.1925 | [0.1887, 0.2184] | 10 |
| 9 Solar Panel Efficiency | document_detailed | invention_candidate_in_model | 340 | 373.7 | [335.4, 381.6] | 10 |
| 10 Robotic Arm Positioning | document_detailed | invention_candidate_in_model | 350 | 348.5 | [345.7, 354.8] | 1 |
| 11 Gas Turbine | document_summary | refuted_candidate_in_model | 90 | 89.08 | [82.93, 89.08] | 0 |
| 12 Nuclear Reactor | document_summary | invention_candidate_in_model | 1 | 1 | [0.9898, 1.009] | 10 |
| 13 Paper Mill | document_summary | invention_candidate_in_model | 100 | 99.99 | [98.9, 101.2] | 10 |
| 14 Cement Kiln | document_summary | invention_candidate_in_model | 90 | 92.69 | [88.19, 92.98] | 10 |
| 15 Steel Furnace | document_summary | invention_candidate_in_model | 1600 | 1599 | [1593, 1603] | 10 |
| 16 Oil Refinery | document_summary | invention_candidate_in_model | 90 | 95.59 | [89.01, 95.59] | 10 |
| 17 Pharmaceutical | document_summary | invention_candidate_in_model | 99 | 100 | [98.92, 100.2] | 10 |
| 18 Food Processing | document_summary | invention_candidate_in_model | 92 | 95.78 | [91.3, 95.83] | 10 |
| 19 Wastewater | document_summary | invention_candidate_in_model | 5 | 4.694 | [4.513, 5.473] | 10 |
| 20 Compressed Air System | supplemental_not_in_document | invention_candidate_in_model | 90 | 93.13 | [88.41, 93.73] | 10 |
| 21 Injection Molding | supplemental_not_in_document | invention_candidate_in_model | 50 | 49.99 | [49.68, 50.23] | 10 |
| 22 Additive Manufacturing | supplemental_not_in_document | invention_candidate_in_model | 0.05 | 0.0486 | [0.0486, 0.05474] | 10 |
| 23 Industrial Refrigeration | supplemental_not_in_document | refuted_candidate_in_model | -18 | -18.57 | [-19.73, -16.46] | 0 |
| 24 Desalination | supplemental_not_in_document | invention_candidate_in_model | 0.5 | 0.4477 | [0.4339, 0.5489] | 3 |
| 25 Fermentation | supplemental_not_in_document | invention_candidate_in_model | 90 | 93.48 | [89.13, 93.76] | 10 |
| 26 Irrigation | supplemental_not_in_document | invention_candidate_in_model | 30 | 29.91 | [28.72, 30.97] | 10 |
| 27 District Heating | supplemental_not_in_document | invention_candidate_in_model | 70 | 69.92 | [68.16, 71.33] | 10 |
| 28 Data Center Cooling | supplemental_not_in_document | invention_candidate_in_model | 25 | 24.95 | [24.15, 25.99] | 5 |
| 29 Conveyor Sorting | supplemental_not_in_document | invention_candidate_in_model | 90 | 95.9 | [88.12, 98.19] | 10 |
| 30 Electrolyzer | supplemental_not_in_document | invention_candidate_in_model | 90 | 92.45 | [88.03, 92.9] | 10 |

## Case 1 Centrifugal Pump Flow Optimization

Source: `document_detailed`. Goal: flow at_least 95 % nominal, tolerance 1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek flow at_least 95 % nominal; tolerance 1.
- Set speed=84.563, valve=94.279.
- Parallel booster path: Add a physical process stage or redistribute the process load to expand achievable performance.
- Pressure energy recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Cavitation feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 102.07 % nominal.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.1926 / 1. Maximum resource plus capital cost: 0.8422 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 2 Heat Exchanger Temperature Control

Source: `document_detailed`. Goal: outlet_temp setpoint 70 deg C, tolerance 2.

Status: **refuted_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 0.792.

Optimized baseline passes all tested scenarios: False. Baseline failure means this finite search did not find a qualifying solution.

- Seek outlet_temp setpoint 70 deg C; tolerance 2.
- Set hot_flow=15.365, cold_flow=15.598.
- Thermal buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Fouling aware feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 70.298 deg C.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3804 / 1. Maximum resource plus capital cost: 1.047 / 1.6.

Narrative scores: C=10.000, F=7.586, S=1.000, N=2.500, NS=8.695.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).

First counterexample: `{"scenario": {"id": "search_1", "context": {"hot_inlet_temp": 144.0, "cold_inlet_temp": 24.0, "fouling": 0.000192}, "actuator_error": [-0.005, -0.005], "effect_factor": 0.65, "output_bias": 0.002}, "prediction": {"output": 67.85256801019409, "risk": 0.3723527338836624, "resource": 0.8578721162572268, "cost": 1.0378721162572269, "capital_cost": 0.18, "concepts": {"process_response": 0.9673224001456299, "risk_load": 0.3723527338836624, "resource_demand": 0.8578721162572268, "structural_complexity": 0.5}, "violations": {"target": 0.0021061712829415617, "risk": 0, "cost": 0}, "passed": false, "scenario_id": "search_1"}}`


## Case 3 Distillation Column Composition Control

Source: `document_detailed`. Goal: distillate_comp at_least 97 mol%, tolerance 0.5.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek distillate_comp at_least 97 mol%; tolerance 0.5.
- Set reflux_ratio=2.5, reboiler_duty=50, condenser_duty=50.
- Reflux accumulator: Decouple fast disturbances from the process using a buffer or protection stage.
- Heat integrated reboiler: Recover otherwise lost energy or material and feed it back through a separate path.
- Composition cascade feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 100 mol%.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.2438 / 1. Maximum resource plus capital cost: 0.5654 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 4 CSTR Reactor Conversion Optimization

Source: `document_detailed`. Goal: conversion at_least 94 %, tolerance 1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: False. Baseline failure means this finite search did not find a qualifying solution.

- Seek conversion at_least 94 %; tolerance 1.
- Set feed_rate=17.766, reactor_temp=50, catalyst=4.9617, coolant_flow=5.
- Second reaction stage: Add a physical process stage or redistribute the process load to expand achievable performance.
- Reactant recycle separator: Recover otherwise lost energy or material and feed it back through a separate path.
- Heat release feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 99.668 %.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.5143 / 1. Maximum resource plus capital cost: 0.8633 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 5 Wind Turbine Power Generation

Source: `document_detailed`. Goal: power_output at_least 1200 kW, tolerance 25.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek power_output at_least 1200 kW; tolerance 25.
- Set blade_pitch=5.0824, rotor_speed=8.9096, yaw_angle=0.11056.
- Drivetrain load buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Wake recovery stage: Recover otherwise lost energy or material and feed it back through a separate path.
- Coordinated pitch and yaw sensing: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 1338.9 kW.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.2765 / 1. Maximum resource plus capital cost: 0.5202 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 6 Battery Management System

Source: `document_detailed`. Goal: soc at_least 90 %, tolerance 1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek soc at_least 90 %; tolerance 1.
- Set charge_current=47.005.
- Distributed charging path: Add a physical process stage or redistribute the process load to expand achievable performance.
- Regenerative energy capture: Recover otherwise lost energy or material and feed it back through a separate path.
- Cell balancing feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 99.445 %.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3044 / 1. Maximum resource plus capital cost: 0.9721 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 7 HVAC System Temperature Control

Source: `document_detailed`. Goal: zone_temp setpoint 22 deg C, tolerance 0.5.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek zone_temp setpoint 22 deg C; tolerance 0.5.
- Set supply_air_temp=17.535, air_flow=5000, damper=75.823.
- Phase change thermal buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Occupancy feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 21.903 deg C.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.5869 / 1. Maximum resource plus capital cost: 1.201 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=2.500, NS=9.500.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 8 Water Treatment Plant

Source: `document_detailed`. Goal: outlet_turbidity at_most 0.3 NTU, tolerance 0.03.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek outlet_turbidity at_most 0.3 NTU; tolerance 0.03.
- Set coagulant_dose=26.998, ph=7.0044, filter_rate=5, chlorine=1.9952.
- Inlet equalization tank: Decouple fast disturbances from the process using a buffer or protection stage.
- Backwash water recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Turbidity feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 0.19248 NTU.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.2991 / 1. Maximum resource plus capital cost: 0.7606 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 9 Solar Panel Efficiency

Source: `document_detailed`. Goal: power_output at_least 340 W, tolerance 5.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek power_output at_least 340 W; tolerance 5.
- Set dust_factor=14.672.
- Rear surface light capture: Add a physical process stage or redistribute the process load to expand achievable performance.
- Cleaning water recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Temperature aware tracking feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 373.74 W.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3374 / 1. Maximum resource plus capital cost: 0.8439 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 10 Robotic Arm Positioning

Source: `document_detailed`. Goal: x_position setpoint 350 mm, tolerance 5.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: False. Baseline failure means this finite search did not find a qualifying solution.

- Seek x_position setpoint 350 mm; tolerance 5.
- Set joint1=-1.1793, joint2=49.837, joint3=-37.72, joint4=-102.08.
- Compliant load buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Brake energy recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- The nominal synthetic model predicts 348.52 mm.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3431 / 1. Maximum resource plus capital cost: 0.609 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=2.500, NS=9.500.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 11 Gas Turbine

Source: `document_summary`. Goal: power_output at_least 90 normalized %, tolerance 2.

Status: **refuted_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 0.250.

Optimized baseline passes all tested scenarios: False. Baseline failure means this finite search did not find a qualifying solution.

- Seek power_output at_least 90 normalized %; tolerance 2.
- Set fuel_flow=1, air_flow=0.89821, compression_ratio=20.
- Supplemental expansion stage: Add a physical process stage or redistribute the process load to expand achievable performance.
- Exhaust recuperator: Recover otherwise lost energy or material and feed it back through a separate path.
- Exhaust temperature feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 89.083 normalized %.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 1.003 / 1. Maximum resource plus capital cost: 1.466 / 1.6.

Narrative scores: C=10.000, F=2.414, S=1.000, N=3.333, NS=7.805.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).

First counterexample: `{"scenario": {"id": "search_1", "context": {}, "actuator_error": [-0.005, -0.005, -0.005], "effect_factor": 0.65, "output_bias": 0.002}, "prediction": {"output": 83.3345288215009, "risk": 0.9995211110331041, "resource": 1.1011723825535997, "cost": 1.4611723825535998, "capital_cost": 0.36000000000000004, "concepts": {"process_response": 0.831345288215009, "risk_load": 0.9995211110331041, "resource_demand": 1.1011723825535997, "structural_complexity": 0.75}, "violations": {"target": 0.04665471178499104, "risk": 0, "cost": 0}, "passed": false, "scenario_id": "search_1"}}`


## Case 12 Nuclear Reactor

Source: `document_summary`. Goal: neutron_flux setpoint 1 toy normalized units, tolerance 0.04.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek neutron_flux setpoint 1 toy normalized units; tolerance 0.04.
- Set control_rod_position=0.5, coolant_flow=1.
- Abstract thermal buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Abstract heat recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Abstract redundant flux feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 1 toy normalized units.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.6437 / 1. Maximum resource plus capital cost: 0.7731 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 13 Paper Mill

Source: `document_summary`. Goal: paper_thickness setpoint 100 um, tolerance 3.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek paper_thickness setpoint 100 um; tolerance 3.
- Set stock_flow=0.4679, steam_pressure=1.6597, speed=0.48363.
- Stock equalization tank: Decouple fast disturbances from the process using a buffer or protection stage.
- Dryer condensate recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Thickness feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 99.987 um.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3555 / 1. Maximum resource plus capital cost: 0.8 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 14 Cement Kiln

Source: `document_summary`. Goal: clinker_quality at_least 90 toy index, tolerance 2.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek clinker_quality at_least 90 toy index; tolerance 2.
- Set feed_rate=0.59751, temperature=1363.6, rotation_speed=1.5111.
- Feed homogenization buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Kiln exhaust recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Quality feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 92.687 toy index.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.5452 / 1. Maximum resource plus capital cost: 1.016 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 15 Steel Furnace

Source: `document_summary`. Goal: steel_temperature setpoint 1600 deg C, tolerance 15.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek steel_temperature setpoint 1600 deg C; tolerance 15.
- Set fuel_flow=0.52334, oxygen_flow=0.90534, scrap_rate=0.57908.
- Thermal holding buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Off gas heat recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Bath temperature feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 1599.2 deg C.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.5506 / 1. Maximum resource plus capital cost: 0.9491 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 16 Oil Refinery

Source: `document_summary`. Goal: product_yield at_least 90 %, tolerance 1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek product_yield at_least 90 %; tolerance 1.
- Set temperature=402.27, pressure=3.8158, catalyst=0.65964.
- Secondary conversion stage: Add a physical process stage or redistribute the process load to expand achievable performance.
- Unconverted feed recycle: Recover otherwise lost energy or material and feed it back through a separate path.
- Product composition feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 95.586 %.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3248 / 1. Maximum resource plus capital cost: 0.9029 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 17 Pharmaceutical

Source: `document_summary`. Goal: drug_purity at_least 99 %, tolerance 0.1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek drug_purity at_least 99 %; tolerance 0.1.
- Set reaction_time=5, temperature=41.887, ph=7.
- Conditioning buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Solvent recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Inline purity feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 100 %.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.302 / 1. Maximum resource plus capital cost: 0.9319 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 18 Food Processing

Source: `document_summary`. Goal: product_quality at_least 92 toy index, tolerance 1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek product_quality at_least 92 toy index; tolerance 1.
- Set temperature=94.463, time=6.6692, moisture=0.4026.
- Humidity buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Exhaust heat recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Moisture feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 95.783 toy index.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.1651 / 1. Maximum resource plus capital cost: 0.5942 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 19 Wastewater

Source: `document_summary`. Goal: effluent_quality at_most 5 toy impurity index, tolerance 0.5.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek effluent_quality at_most 5 toy impurity index; tolerance 0.5.
- Set aeration=0.49766, residence_time=15.793, ph=7.0102.
- Flow equalization buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Internal nutrient recycle: Recover otherwise lost energy or material and feed it back through a separate path.
- Dissolved oxygen feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 4.6939 toy impurity index.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.4357 / 1. Maximum resource plus capital cost: 0.904 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 20 Compressed Air System

Source: `supplemental_not_in_document`. Goal: air_delivery at_least 90 toy flow units, tolerance 2.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek air_delivery at_least 90 toy flow units; tolerance 2.
- Set speed=0.70042, pressure=5.2099.
- Air receiver buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Expansion energy recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Leak detection feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 93.133 toy flow units.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.4042 / 1. Maximum resource plus capital cost: 0.6617 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 21 Injection Molding

Source: `supplemental_not_in_document`. Goal: part_weight setpoint 50 g, tolerance 1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek part_weight setpoint 50 g; tolerance 1.
- Set injection_pressure=89.549, melt_temperature=221.17, hold_time=4.9251.
- Melt pressure buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Mold heat recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Cavity pressure feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 49.995 g.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.4028 / 1. Maximum resource plus capital cost: 0.94 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 22 Additive Manufacturing

Source: `supplemental_not_in_document`. Goal: dimensional_error at_most 0.05 mm, tolerance 0.005.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek dimensional_error at_most 0.05 mm; tolerance 0.005.
- Set print_speed=56.743, layer_height=0.17171, nozzle_temperature=220.09.
- Thermal enclosure buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Build heat recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Layer vision feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 0.048601 mm.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3566 / 1. Maximum resource plus capital cost: 0.9066 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 23 Industrial Refrigeration

Source: `supplemental_not_in_document`. Goal: cold_store_temperature setpoint -18 deg C, tolerance 1.

Status: **refuted_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 0.708.

Optimized baseline passes all tested scenarios: False. Baseline failure means this finite search did not find a qualifying solution.

- Seek cold_store_temperature setpoint -18 deg C; tolerance 1.
- Set compressor_speed=0.81627, expansion_valve=1.
- Cold storage buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Superheat feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts -18.566 deg C.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.5195 / 1. Maximum resource plus capital cost: 1.116 / 1.6.

Narrative scores: C=10.000, F=6.207, S=1.000, N=2.500, NS=8.236.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).

First counterexample: `{"scenario": {"id": "search_1", "context": {"outside_temp": 28.8, "load": 0.576}, "actuator_error": [-0.005, -0.005], "effect_factor": 0.65, "output_bias": 0.002}, "prediction": {"output": -19.011359991231643, "risk": 0.514019995453937, "resource": 0.9218386402869578, "cost": 1.1018386402869578, "capital_cost": 0.18, "concepts": {"process_response": -0.47728399978079106, "risk_load": 0.514019995453937, "resource_demand": 0.9218386402869578, "structural_complexity": 0.5}, "violations": {"target": 0.0002839997807910777, "risk": 0, "cost": 0}, "passed": false, "scenario_id": "search_1"}}`


## Case 24 Desalination

Source: `supplemental_not_in_document`. Goal: product_salinity at_most 0.5 toy salinity units, tolerance 0.05.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: False. Baseline failure means this finite search did not find a qualifying solution.

- Seek product_salinity at_most 0.5 toy salinity units; tolerance 0.05.
- Set pressure=42.244, feed_flow=0.59694.
- Second membrane pass: Add a physical process stage or redistribute the process load to expand achievable performance.
- Feed pressure buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Brine pressure recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- The nominal synthetic model predicts 0.44774 toy salinity units.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3798 / 1. Maximum resource plus capital cost: 1.027 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 25 Fermentation

Source: `supplemental_not_in_document`. Goal: product_yield at_least 90 %, tolerance 1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek product_yield at_least 90 %; tolerance 1.
- Set temperature=30, ph=6, aeration=0.4109.
- Substrate buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Biomass recycle: Recover otherwise lost energy or material and feed it back through a separate path.
- Dissolved oxygen feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 93.477 %.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.2766 / 1. Maximum resource plus capital cost: 0.6707 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 26 Irrigation

Source: `supplemental_not_in_document`. Goal: soil_moisture setpoint 30 %, tolerance 2.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek soil_moisture setpoint 30 %; tolerance 2.
- Set water_flow=0.5245, duration=1.05.
- Soil water buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Runoff recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Soil sensor feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 29.911 %.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.3031 / 1. Maximum resource plus capital cost: 0.6817 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 27 District Heating

Source: `supplemental_not_in_document`. Goal: supply_temperature setpoint 70 deg C, tolerance 2.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek supply_temperature setpoint 70 deg C; tolerance 2.
- Set boiler_power=0.49264, circulation_flow=0.37523.
- Thermal storage tank: Decouple fast disturbances from the process using a buffer or protection stage.
- Return heat recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Weather compensated feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 69.916 deg C.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.6128 / 1. Maximum resource plus capital cost: 0.8638 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 28 Data Center Cooling

Source: `supplemental_not_in_document`. Goal: rack_temperature setpoint 25 deg C, tolerance 1.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek rack_temperature setpoint 25 deg C; tolerance 1.
- Set fan_speed=0.82908, coolant_flow=0.96692.
- Thermal inertia buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Server heat recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Rack sensor feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 24.948 deg C.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.346 / 1. Maximum resource plus capital cost: 1.206 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 29 Conveyor Sorting

Source: `supplemental_not_in_document`. Goal: throughput at_least 90 items/min, tolerance 2.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek throughput at_least 90 items/min; tolerance 2.
- Set belt_speed=0.73024, gate_rate=0.72882.
- Queue buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Recirculation path: Recover otherwise lost energy or material and feed it back through a separate path.
- Vision gate feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 95.9 items/min.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.358 / 1. Maximum resource plus capital cost: 0.8983 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).


## Case 30 Electrolyzer

Source: `supplemental_not_in_document`. Goal: hydrogen_rate at_least 90 toy normalized units, tolerance 2.

Status: **invention_candidate_in_model**. 15 structures searched. 29 nominal and stress scenarios tested per candidate. Held-out pass fraction: 1.000.

Optimized baseline passes all tested scenarios: True. Baseline failure means this finite search did not find a qualifying solution.

- Seek hydrogen_rate at_least 90 toy normalized units; tolerance 2.
- Set current=0.77771, temperature=76.984, water_flow=0.62279.
- Water supply buffer: Decouple fast disturbances from the process using a buffer or protection stage.
- Process heat recovery: Recover otherwise lost energy or material and feed it back through a separate path.
- Cell voltage feedback: Use an additional measurement and feedback path to coordinate existing actuators.
- The nominal synthetic model predicts 92.453 toy normalized units.
- Measure primitive effects individually, then compare the composed design against the baseline under matched disturbances.

Maximum modeled risk: 0.5472 / 1. Maximum resource plus capital cost: 1.032 / 1.6.

Narrative scores: C=10.000, F=10.000, S=1.000, N=3.333, NS=10.333.

S=1 because model computations provide no independently verified evidence. Novelty is structural distance from the declared catalog (baseline and individual primitives by default).

