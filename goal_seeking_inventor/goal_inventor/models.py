"""Thirty deliberately simplified, uncalibrated engineering surrogates.

The document supplies no governing equations, actuator roles, or numerical
goals (except the pump example). Equations and defaults below are implementation
assumptions. They are NOT validated plant models or operating instructions.
"""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class Control:
    name: str
    low: float
    high: float
    initial: float
    unit: str = ""

    def decode(self, fraction):
        return self.low + fraction * (self.high - self.low)


@dataclass(frozen=True)
class Case:
    id: int
    title: str
    target_name: str
    unit: str
    mode: str
    goal: float
    tolerance: float
    scale: float
    controls: tuple
    context: dict
    mechanisms: tuple
    provenance: str
    risk_limit: float = 1.0
    cost_limit: float = 1.6

    def settings(self, vector):
        return {c.name: c.decode(x) for c, x in zip(self.controls, vector)}

    def initial_vector(self):
        return tuple((c.initial-c.low)/(c.high-c.low) for c in self.controls)

    def to_dict(self):
        return asdict(self)


# Each primitive has a causal interpretation; combinations are generated at run
# time. None of the combination narratives or final settings is prewritten.
# Coefficients describe hypothetical effects that must be measured externally.
@dataclass(frozen=True)
class Mechanism:
    key: str
    name: str
    explanation: str
    gain: float
    risk_reduction: float
    energy_saving: float
    cost: float
    group: str


def mechanisms(names):
    profiles = (
        (0.10, 0.03, 0.02, 0.16, "capacity"),
        (0.025, 0.28, 0.03, 0.10, "stabilization"),
        (0.055, 0.05, 0.24, 0.12, "recovery"),
        (0.04, 0.15, 0.08, 0.08, "feedback"),
    )
    explanations = (
        "Add a physical process stage or redistribute the process load to expand achievable performance.",
        "Decouple fast disturbances from the process using a buffer or protection stage.",
        "Recover otherwise lost energy or material and feed it back through a separate path.",
        "Use an additional measurement and feedback path to coordinate existing actuators.",
    )
    return tuple(Mechanism(f"m{i+1}", name, explanations[i], *profiles[i])
                 for i, name in enumerate(names))


def C(name, low, high, initial, unit=""):
    return Control(name, low, high, initial, unit)


def catalog():
    # 1-10: bounds primarily transcribed from the source parameter tables.
    # 11-19: source gives names only; ALL bounds and targets are assumptions.
    # 20-30: explicit supplemental examples, absent from the attachment.
    definitions = [
      (1,"Centrifugal Pump Flow Optimization","flow","% nominal","at_least",95,1,100,
       (C("speed",50,105,80,"% max"),C("valve",0,100,85,"% open")),
       {"suction_pressure":95,"temperature":35},
       ("Parallel booster path","Suction accumulator","Pressure energy recovery","Cavitation feedback")),
      (2,"Heat Exchanger Temperature Control","outlet_temp","deg C","setpoint",70,2,70,
       (C("hot_flow",5,20,10,"kg/s"),C("cold_flow",5,25,15,"kg/s")),
       {"hot_inlet_temp":150,"cold_inlet_temp":25,"fouling":0.0002},
       ("Secondary exchange stage","Thermal buffer","Waste heat recuperator","Fouling aware feedback")),
      (3,"Distillation Column Composition Control","distillate_comp","mol%","at_least",97,0.5,100,
       (C("reflux_ratio",1,5,2.5),C("reboiler_duty",50,200,100,"kW"),C("condenser_duty",50,200,100,"kW")),
       {"feed_rate":200,"feed_comp":40},
       ("Side rectification stage","Reflux accumulator","Heat integrated reboiler","Composition cascade feedback")),
      (4,"CSTR Reactor Conversion Optimization","conversion","%","at_least",94,1,100,
       (C("feed_rate",10,100,50,"L/h"),C("reactor_temp",50,150,80,"deg C"),C("catalyst",1,10,5,"g/L"),C("coolant_flow",5,50,20,"L/h")),
       {"inlet_conc":1},
       ("Second reaction stage","Thermal surge buffer","Reactant recycle separator","Heat release feedback")),
      (5,"Wind Turbine Power Generation","power_output","kW","at_least",1200,25,2000,
       (C("blade_pitch",0,30,5,"deg"),C("rotor_speed",5,20,12,"rpm"),C("yaw_angle",-15,15,0,"deg")),
       {"wind_speed":12,"air_density":1.225},
       ("Auxiliary capture surface","Drivetrain load buffer","Wake recovery stage","Coordinated pitch and yaw sensing")),
      (6,"Battery Management System","soc","%","at_least",90,1,100,
       (C("charge_current",0,100,50,"A"),),
       {"temperature":25,"age":100,"initial_soc":60,"capacity_ah":100,"hours":0.5},
       ("Distributed charging path","Thermal buffer","Regenerative energy capture","Cell balancing feedback")),
      (7,"HVAC System Temperature Control","zone_temp","deg C","setpoint",22,0.5,20,
       (C("supply_air_temp",10,25,15,"deg C"),C("air_flow",500,5000,2000,"m3/h"),C("damper",0,100,50,"%")),
       {"outside_temp":35,"occupancy":15,"humidity":50},
       ("Zonal cooling stage","Phase change thermal buffer","Ventilation heat recovery","Occupancy feedback")),
      (8,"Water Treatment Plant","outlet_turbidity","NTU","at_most",0.3,0.03,5,
       (C("coagulant_dose",5,50,20,"mg/L"),C("ph",5,9,7),C("filter_rate",5,15,10,"m/h"),C("chlorine",0.5,5,2,"mg/L")),
       {"inlet_turbidity":50},
       ("Polishing filter stage","Inlet equalization tank","Backwash water recovery","Turbidity feedback")),
      (9,"Solar Panel Efficiency","power_output","W","at_least",340,5,400,
       (C("dust_factor",0,30,5,"%"),),
       {"irradiance":1000,"ambient_temp":30,"wind_speed":5},
       ("Rear surface light capture","Passive thermal spreader","Cleaning water recovery","Temperature aware tracking feedback")),
      (10,"Robotic Arm Positioning","x_position","mm","setpoint",350,5,1000,
       (C("joint1",-180,180,0,"deg"),C("joint2",-90,90,45,"deg"),C("joint3",-90,90,-30,"deg"),C("joint4",-180,180,0,"deg")),
       {"payload":5},
       ("Auxiliary linkage","Compliant load buffer","Brake energy recovery","Vision position feedback")),
      (11,"Gas Turbine","power_output","normalized %","at_least",90,2,100,
       (C("fuel_flow",0.2,1,0.5),C("air_flow",0.3,1,0.7),C("compression_ratio",5,20,12)),{},
       ("Supplemental expansion stage","Combustor stabilization buffer","Exhaust recuperator","Exhaust temperature feedback")),
      (12,"Nuclear Reactor","neutron_flux","toy normalized units","setpoint",1,0.04,1,
       (C("control_rod_position",0,1,0.5),C("coolant_flow",0.5,1.5,1)),{},
       ("Abstract flux shaping stage","Abstract thermal buffer","Abstract heat recovery","Abstract redundant flux feedback")),
      (13,"Paper Mill","paper_thickness","um","setpoint",100,3,150,
       (C("stock_flow",0.2,1,0.6),C("steam_pressure",1,5,3),C("speed",0.3,1,0.6)),{},
       ("Secondary forming stage","Stock equalization tank","Dryer condensate recovery","Thickness feedback")),
      (14,"Cement Kiln","clinker_quality","toy index","at_least",90,2,100,
       (C("feed_rate",0.2,1,0.6),C("temperature",1200,1500,1400),C("rotation_speed",0.5,3,1.5)),{},
       ("Precalcination stage","Feed homogenization buffer","Kiln exhaust recovery","Quality feedback")),
      (15,"Steel Furnace","steel_temperature","deg C","setpoint",1600,15,1000,
       (C("fuel_flow",0.2,1,0.6),C("oxygen_flow",0.2,1,0.6),C("scrap_rate",0.1,1,0.5)),{},
       ("Scrap preheating stage","Thermal holding buffer","Off gas heat recovery","Bath temperature feedback")),
      (16,"Oil Refinery","product_yield","%","at_least",90,1,100,
       (C("temperature",300,550,420),C("pressure",1,10,5),C("catalyst",0.2,1,0.6)),{},
       ("Secondary conversion stage","Feed blending buffer","Unconverted feed recycle","Product composition feedback")),
      (17,"Pharmaceutical","drug_purity","%","at_least",99,0.1,100,
       (C("reaction_time",1,10,5),C("temperature",20,100,60),C("ph",4,9,7)),{},
       ("Selective separation stage","Conditioning buffer","Solvent recovery","Inline purity feedback")),
      (18,"Food Processing","product_quality","toy index","at_least",92,1,100,
       (C("temperature",60,180,110),C("time",1,30,12),C("moisture",0.1,0.8,0.4)),{},
       ("Staged conditioning","Humidity buffer","Exhaust heat recovery","Moisture feedback")),
      (19,"Wastewater","effluent_quality","toy impurity index","at_most",5,0.5,100,
       (C("aeration",0.1,1,0.5),C("residence_time",1,20,8),C("ph",5,9,7)),{},
       ("Polishing treatment stage","Flow equalization buffer","Internal nutrient recycle","Dissolved oxygen feedback")),
      (20,"Compressed Air System","air_delivery","toy flow units","at_least",90,2,100,
       (C("speed",0.3,1,0.6),C("pressure",4,10,7)),{"leak_fraction":0.15},
       ("Parallel compressor stage","Air receiver buffer","Expansion energy recovery","Leak detection feedback")),
      (21,"Injection Molding","part_weight","g","setpoint",50,1,100,
       (C("injection_pressure",40,120,80),C("melt_temperature",180,260,220),C("hold_time",1,12,5)),{},
       ("Staged packing path","Melt pressure buffer","Mold heat recovery","Cavity pressure feedback")),
      (22,"Additive Manufacturing","dimensional_error","mm","at_most",0.05,0.005,0.5,
       (C("print_speed",20,120,60),C("layer_height",0.05,0.4,0.2),C("nozzle_temperature",180,260,220)),{},
       ("Surface finishing stage","Thermal enclosure buffer","Build heat recovery","Layer vision feedback")),
      (23,"Industrial Refrigeration","cold_store_temperature","deg C","setpoint",-18,1,40,
       (C("compressor_speed",0.2,1,0.6),C("expansion_valve",0.2,1,0.6)),{"outside_temp":30,"load":0.6},
       ("Two stage compression","Cold storage buffer","Condenser heat recovery","Superheat feedback")),
      (24,"Desalination","product_salinity","toy salinity units","at_most",0.5,0.05,10,
       (C("pressure",30,80,55),C("feed_flow",0.2,1,0.6)),{"feed_salinity":35},
       ("Second membrane pass","Feed pressure buffer","Brine pressure recovery","Permeate quality feedback")),
      (25,"Fermentation","product_yield","%","at_least",90,1,100,
       (C("temperature",20,40,30),C("ph",4,8,6),C("aeration",0.1,1,0.5)),{},
       ("Staged feeding path","Substrate buffer","Biomass recycle","Dissolved oxygen feedback")),
      (26,"Irrigation","soil_moisture","%","setpoint",30,2,60,
       (C("water_flow",0,1,0.5),C("duration",0.1,2,1)),{"evaporation":0.3,"initial_moisture":15},
       ("Subsurface distribution stage","Soil water buffer","Runoff recovery","Soil sensor feedback")),
      (27,"District Heating","supply_temperature","deg C","setpoint",70,2,100,
       (C("boiler_power",0.1,1,0.6),C("circulation_flow",0.2,1,0.6)),{"return_temp":40,"heat_loss":0.15},
       ("Local booster stage","Thermal storage tank","Return heat recovery","Weather compensated feedback")),
      (28,"Data Center Cooling","rack_temperature","deg C","setpoint",25,1,30,
       (C("fan_speed",0.2,1,0.6),C("coolant_flow",0.2,1,0.6)),{"it_load":0.8,"inlet_temp":18},
       ("Liquid cooling stage","Thermal inertia buffer","Server heat recovery","Rack sensor feedback")),
      (29,"Conveyor Sorting","throughput","items/min","at_least",90,2,100,
       (C("belt_speed",0.2,1,0.6),C("gate_rate",0.2,1,0.6)),{"arrival_load":0.9},
       ("Parallel sorting lane","Queue buffer","Recirculation path","Vision gate feedback")),
      (30,"Electrolyzer","hydrogen_rate","toy normalized units","at_least",90,2,100,
       (C("current",0.2,1,0.6),C("temperature",40,90,65),C("water_flow",0.2,1,0.6)),{},
       ("Parallel cell stage","Water supply buffer","Process heat recovery","Cell voltage feedback")),
    ]
    result = []
    for row in definitions:
        i,title,target,unit,mode,goal,tol,scale,controls,context,names = row
        provenance = ("document_detailed" if i<=10 else
                      "document_summary" if i<=19 else "supplemental_not_in_document")
        result.append(Case(i,title,target,unit,mode,goal,tol,scale,controls,context,
                           mechanisms(names),provenance))
    return result


def base_response(case, u, context):
    """Return output, dimensionless risk proxy, resource proxy, named concepts.

    Risk=1 and resource=1.6 are illustrative experiment thresholds, not standards.
    All arithmetic is deterministic and intentionally accessible for replacement.
    """
    i = case.id
    c = dict(case.context)
    c.update(context)
    if i == 1:
        y = 1.03*u["speed"]*math.sqrt(u["valve"]/100)*(c["suction_pressure"]/95)**0.3
        r = 0.13+0.025*max(0,u["speed"]-85)**1.35+0.025*max(0,95-c["suction_pressure"])
        e = (u["speed"]/100)**3
    elif i == 2:
        ua = 35/(1+1000*c["fouling"])
        fraction = 1-math.exp(-ua/(4.18*u["cold_flow"]))
        y = c["cold_inlet_temp"]+(c["hot_inlet_temp"]-c["cold_inlet_temp"])*fraction*min(1,u["hot_flow"]/u["cold_flow"])
        r = (u["hot_flow"]/20)**2*0.6+(u["cold_flow"]/25)**2*0.4
        e = (u["hot_flow"]/20+u["cold_flow"]/25)/1.5
    elif i == 3:
        balance = abs(u["reboiler_duty"]-u["condenser_duty"])/100
        y = 82+15*(1-math.exp(-u["reflux_ratio"]/1.8))+0.018*(u["reboiler_duty"]-100)+0.04*(c["feed_comp"]-40)-2*balance
        r = 0.25+0.45*(u["reboiler_duty"]/200)**2+0.5*balance+0.15*c["feed_rate"]/500
        e = (u["reboiler_duty"]+u["condenser_duty"])/300
    elif i == 4:
        k = math.exp((u["reactor_temp"]-80)/35)*u["catalyst"]/5
        da = k*200/u["feed_rate"]
        y = 100*da/(1+da)
        r = 0.15+0.65*(u["reactor_temp"]/150)**2*c["inlet_conc"]*30/u["coolant_flow"]
        e = 0.35+u["reactor_temp"]/200+u["coolant_flow"]/150
    elif i == 5:
        cp = 0.45*math.exp(-((u["rotor_speed"]-1.15*c["wind_speed"])/8)**2)*math.exp(-u["blade_pitch"]/35)
        y = min(2000,0.5*c["air_density"]*4200*c["wind_speed"]**3*cp*math.cos(math.radians(u["yaw_angle"]))**3/1000)
        r = 0.15+0.5*(u["rotor_speed"]/20)**2+0.35*(c["wind_speed"]/20)**2
        e = 0.2+0.4*(u["rotor_speed"]/20)**2
    elif i == 6:
        efficiency = max(0.7,0.98-0.00005*c["age"]-0.00001*u["charge_current"]**2)
        y = c["initial_soc"]+100*u["charge_current"]*c["hours"]*efficiency/c["capacity_ah"]
        r = 0.15+0.8*(u["charge_current"]/100)**2+max(0,c["temperature"]-25)/40
        e = 0.3+u["charge_current"]/100
    elif i == 7:
        outdoor = c["outside_temp"]+0.06*c["occupancy"]
        fraction = min(0.96,u["air_flow"]/6000*(0.5+u["damper"]/200))
        y = outdoor*(1-fraction)+u["supply_air_temp"]*fraction
        r = 0.15+u["air_flow"]/8000+abs(c["humidity"]-50)/100
        e = (u["air_flow"]/5000)**3+0.2*(25-u["supply_air_temp"])/15
    elif i == 8:
        capture = 0.055*u["coagulant_dose"]*math.exp(-((u["ph"]-7)/1.3)**2)+20/u["filter_rate"]
        y = 0.04+c["inlet_turbidity"]*math.exp(-capture)
        residual = 0.4*u["chlorine"]
        r = max(u["coagulant_dose"]/65,u["filter_rate"]/18,residual/2,0.2/max(0.01,residual))
        e = u["coagulant_dose"]/65+u["filter_rate"]/30
    elif i == 9:
        cell_temp = c["ambient_temp"]+c["irradiance"]/(25+6*c["wind_speed"])
        y = 400*c["irradiance"]/1000*(1-0.004*(cell_temp-25))*(1-u["dust_factor"]/100)
        r = 0.2+max(0,cell_temp-40)/50
        e = 0.2+0.8*(30-u["dust_factor"])/30
    elif i == 10:
        a,b,d,w = [math.radians(u[k]) for k in ("joint1","joint2","joint3","joint4")]
        y = math.cos(a)*(250*math.cos(b)+200*math.cos(b+d)+40*math.cos(b+d+w))-0.8*c["payload"]
        r = 0.2+c["payload"]/30+0.25*abs(math.sin(b+d))
        e = 0.2+sum(abs(x)/180 for x in u.values())/4
    elif i == 11:
        y = 130*u["fuel_flow"]*(1-1/u["compression_ratio"]**0.28)*min(1,u["air_flow"]/(0.8*u["fuel_flow"]))
        r = 0.3+0.7*(u["fuel_flow"]/u["air_flow"])**2
        e = 1.4*u["fuel_flow"]
    elif i == 12:
        # Intentionally dimensionless: no kinetics, geometry, or real setpoints.
        y = (0.2+1.6*u["control_rod_position"])/(0.75+0.25*u["coolant_flow"])
        r = 0.2+0.7*y/u["coolant_flow"]
        e = 0.3+0.3*u["coolant_flow"]**2
    elif i == 13:
        y = 100*u["stock_flow"]/u["speed"]*(1-0.025*(u["steam_pressure"]-3))
        r = 0.15+0.45*u["speed"]**2+0.4/u["steam_pressure"]
        e = 0.3+u["steam_pressure"]/7+0.2*u["speed"]
    elif i == 14:
        y = 96*math.exp(-((u["temperature"]-1430)/170)**2)*min(1,1.1/(u["feed_rate"]+0.2*u["rotation_speed"]))
        r = 0.3+0.5*(u["temperature"]/1500)**4+0.2*u["feed_rate"]
        e = 0.5+(u["temperature"]-1200)/400
    elif i == 15:
        y = 1100+650*u["fuel_flow"]+300*u["oxygen_flow"]-200*u["scrap_rate"]
        r = 0.15+0.65*u["oxygen_flow"]**2+0.3*u["fuel_flow"]**2
        e = 0.3+u["fuel_flow"]
    elif i == 16:
        y = 95*(1-math.exp(-4*u["catalyst"]))*math.exp(-((u["temperature"]-440)/180)**2)*(0.9+0.01*u["pressure"])
        r = 0.25+0.35*(u["pressure"]/10)**2+0.45*((u["temperature"]-300)/250)**2
        e = 0.3+(u["temperature"]-300)/400+u["pressure"]/30
    elif i == 17:
        y = 99.5*(1-math.exp(-u["reaction_time"]/1.7))*math.exp(-((u["temperature"]-65)/150)**2-((u["ph"]-6.8)/9)**2)
        r = 0.2+0.4*(u["temperature"]/100)**2+0.3*u["reaction_time"]/10
        e = 0.3+u["reaction_time"]/15+u["temperature"]/250
    elif i == 18:
        dose = (u["temperature"]-40)*u["time"]
        y = 98*math.exp(-((dose-1000)/1700)**2-((u["moisture"]-0.4)/0.5)**2)
        r = 0.15+0.7*max(0,dose-1000)/2500+0.2*u["moisture"]
        e = 0.25+dose/3000
    elif i == 19:
        y = 70*math.exp(-0.22*u["residence_time"]*math.sqrt(u["aeration"])*math.exp(-((u["ph"]-7)/2)**2))
        r = 0.2+0.5*u["aeration"]+0.2*u["residence_time"]/20
        e = 0.2+u["aeration"]**2+u["residence_time"]/50
    elif i == 20:
        y = 120*u["speed"]*(1-c["leak_fraction"])*math.sqrt(7/u["pressure"])
        r = 0.2+0.6*u["speed"]**2+0.25*(u["pressure"]/10)**2
        e = u["speed"]**3*u["pressure"]/7+0.2
    elif i == 21:
        y = 38+0.10*u["injection_pressure"]+0.035*(u["melt_temperature"]-180)+0.3*u["hold_time"]
        r = 0.2+0.5*(u["injection_pressure"]/120)**2+0.2*u["hold_time"]/12
        e = 0.2+u["injection_pressure"]/200+u["hold_time"]/30
    elif i == 22:
        y = 0.015+0.2*u["layer_height"]+0.000004*u["print_speed"]**2+0.00001*(u["nozzle_temperature"]-215)**2
        r = 0.2+0.4*u["print_speed"]/120+0.25*u["layer_height"]/0.4
        e = 0.3+20/u["print_speed"]+0.02/u["layer_height"]
    elif i == 23:
        y = c["outside_temp"]+10*c["load"]-65*u["compressor_speed"]*math.sqrt(u["expansion_valve"])
        r = 0.2+0.6*u["compressor_speed"]**2+0.1/max(0.1,u["expansion_valve"])
        e = 0.2+1.2*u["compressor_speed"]**2
    elif i == 24:
        y = c["feed_salinity"]*math.exp(-0.075*u["pressure"]/(0.5+0.5*u["feed_flow"]))
        r = 0.2+0.6*(u["pressure"]/80)**2+0.2*u["feed_flow"]
        e = 0.2+u["pressure"]/90+0.2*u["feed_flow"]
    elif i == 25:
        y = 96*math.exp(-((u["temperature"]-31)/12)**2-((u["ph"]-6)/2.5)**2)*(1-math.exp(-5*u["aeration"]))
        r = 0.2+0.5*u["aeration"]**2+0.2*(u["temperature"]-20)/20
        e = 0.3+u["aeration"]**2
    elif i == 26:
        y = c["initial_moisture"]+30*u["water_flow"]*u["duration"]-6*c["evaporation"]
        r = 0.2+0.4*u["water_flow"]*u["duration"]
        e = 0.15+0.6*u["water_flow"]*u["duration"]
    elif i == 27:
        y = c["return_temp"]+55*u["boiler_power"]*(1-c["heat_loss"])/(0.4+u["circulation_flow"])
        r = 0.2+0.5*u["boiler_power"]**2+0.2/u["circulation_flow"]
        e = 0.2+u["boiler_power"]+0.15*u["circulation_flow"]**2
    elif i == 28:
        y = c["inlet_temp"]+20*c["it_load"]/(0.4+u["fan_speed"]+u["coolant_flow"])
        r = 0.2+0.5*c["it_load"]/(0.5+u["coolant_flow"])
        e = 0.2+u["fan_speed"]**3+0.4*u["coolant_flow"]**2
    elif i == 29:
        y = 130*min(u["belt_speed"],u["gate_rate"])*min(1,c["arrival_load"])
        r = 0.15+0.65*u["belt_speed"]**2+0.6*max(0,u["belt_speed"]-u["gate_rate"])
        e = 0.2+0.5*u["belt_speed"]**2+0.4*u["gate_rate"]
    elif i == 30:
        y = 110*u["current"]*(0.85+0.003*(u["temperature"]-40))*min(1,u["water_flow"]/(0.8*u["current"]))
        r = 0.2+0.5*u["current"]**2+0.35*(u["temperature"]-40)/50
        e = 0.2+1.2*u["current"]**2
    else:
        raise ValueError(f"No model for case {i}")
    return y, r, e, {"process_response": y/case.scale,
                     "risk_load": r, "resource_demand": e}


def response(case, vector, architecture=(), context=None, effect_factor=1.0):
    """Apply a typed mechanism composition to a case surrogate.

    Capacity/recovery effects: multiplicative performance change. A setpoint
    process instead receives expanded authority around its baseline output.
    Stabilization/feedback: multiplicative risk attenuation. Costs add; resource
    savings multiply. These are assumptions, disclosed in every result.
    """
    if len(vector) != len(case.controls) or any(not math.isfinite(v) or not 0<=v<=1 for v in vector):
        raise ValueError("Control vector must be finite, within bounds, and match the case")
    available = {m.key: m for m in case.mechanisms}
    if len(set(architecture)) != len(architecture) or any(k not in available for k in architecture):
        raise ValueError("Unknown or repeated mechanism")
    y,r,e,concepts = base_response(case,case.settings(vector),context or {})
    anchor = base_response(case,case.settings(case.initial_vector()),context or {})[0]
    capital = 0.0
    for key in sorted(architecture):
        m = available[key]
        gain = m.gain*effect_factor
        if case.mode == "at_least":
            y *= 1+gain
        elif case.mode == "at_most":
            y *= max(0,1-gain*2)
        else:
            y = anchor+(y-anchor)*(1+gain)
        r *= max(0,1-m.risk_reduction*effect_factor)
        e *= max(0,1-m.energy_saving*effect_factor)
        capital += m.cost
    # Explicit compositional capacity caps; no arbitrary claim of >100% purity.
    if case.target_name in {"conversion","distillate_comp","soc","drug_purity","product_yield","product_quality","clinker_quality"}:
        y = min(100,y)
    if case.id == 5:
        y = min(2000,y)
    if case.id == 9:
        y = min(400,y)
    concepts.update({"process_response": y/case.scale,"risk_load":r,
                     "resource_demand":e,"structural_complexity":len(architecture)/4})
    return {"output":y,"risk":r,"resource":e,"cost":e+capital,
            "capital_cost":capital,"concepts":concepts}
