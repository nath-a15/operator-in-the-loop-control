from __future__ import annotations

from typing import Protocol

import numpy as np
from pydantic import BaseModel, Field

R_GAS = 8.314  # Universal gas constant, J/(mol·K)

# CO2 mass fraction of CaCO3 (molecular weight ratio: 44/100).
# This is a physical constant, not a tunable parameter.
CO2_MASS_FRAC_CALCITE = 0.44


class StageTemperatures(BaseModel):
    """Current temperatures at each preheater stage."""

    t_pc: float
    t_cy4: float
    t_cy3: float


class StageCalcination(BaseModel):
    """Degree of calcination (DoC) and gas composition at each preheater stage.

    DoC ranges from 0 (no conversion) to 1 (fully calcined).
    Represents fraction of CaCO3 converted to CaO at each stage.
    CO2 mole fractions track gas composition (gas flows upward).
    """

    doc_pc: float = 0.0
    doc_cy4: float = 0.0
    doc_cy3: float = 0.0
    co2_pc: float = 0.0
    co2_cy4: float = 0.0
    co2_cy3: float = 0.0


class HeatFlowContribution(BaseModel):
    """Heat flow contribution to each stage.

    Attributes:
        dT_pc: Temperature change rate for PC (°C/h)
        dT_cy4: Temperature change rate for CY4 (°C/h)
        dT_cy3: Temperature change rate for CY3 (°C/h)
        q_total: Total energy flow for tracking (GJ/h)
    """

    dT_pc: float = 0.0
    dT_cy4: float = 0.0
    dT_cy3: float = 0.0
    q_total: float = 0.0

    def __add__(self, other: HeatFlowContribution) -> HeatFlowContribution:
        return HeatFlowContribution(
            dT_pc=self.dT_pc + other.dT_pc,
            dT_cy4=self.dT_cy4 + other.dT_cy4,
            dT_cy3=self.dT_cy3 + other.dT_cy3,
            q_total=self.q_total + other.q_total,
        )

    def __neg__(self) -> HeatFlowContribution:
        return HeatFlowContribution(
            dT_pc=-self.dT_pc,
            dT_cy4=-self.dT_cy4,
            dT_cy3=-self.dT_cy3,
            q_total=-self.q_total,
        )


class SimulationState(BaseModel):
    """Current state of the simulation at a given timestep."""

    temps: StageTemperatures
    t_mins: float  # Time since start (minutes)
    t_since_fuel_restart: float | None  # Time since fuel restart (minutes)
    in_warmup_phase: bool
    calcination: StageCalcination | None = None


class SimulationInputs(BaseModel):
    """External inputs for the current timestep."""

    pc_fuel_power: float  # GJ/h
    kiln_fuel_power: float  # GJ/h
    kiln_temp: float  # C
    fan_speed: float  # %
    material_flow: float  # t/h
    dt_h: float  # timestep in hours
    tertiary_air_temp: float = 700.0  # °C, from cooler or sensor
    kiln_exhaust_gas_temp: float = 900.0  # °C, from kiln model or sensor


class HeatFlowModule(Protocol):
    """Protocol for heat flow modules."""

    name: str
    enabled: bool

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        """Compute heat flow contribution for this module."""
        ...

class AmbientLossParams(BaseModel):
    """Parameters for ambient heat loss."""

    # Cooling phase (°C/h per °C difference)
    k_ambient_early: float = 0.09  # 0.0015 * 60
    k_ambient_late: float = 0.024  # 0.0004 * 60
    tau_k_transition: float = 8 * 60  # 8 hours (in minutes)

    # Warmup phase (°C/h per °C difference)
    k_ambient_warmup_early: float = 0.072  # 0.0012 * 60
    k_ambient_warmup_late: float = 0.024  # 0.0004 * 60
    tau_k_warmup: float = 4 * 60  # 4 hours (in minutes)

    t_ambient: float = 20.0


class FuelHeatingParams(BaseModel):
    """Parameters for fuel heating.

    All fuel heat is applied to the PC stage only. CY4/CY3 receive heat
    via the GasFlowExchangeModule (upward gas propagation).
    """

    pc_fuel_slope: float = 5.93  # effective GJ/h output per GJ/h input
    pc_fuel_max: float = 565.7  # cap on effective PC fuel (GJ/h)
    kiln_fuel_slope: float = 6.15  # effective GJ/h output per GJ/h input
    kiln_fuel_max: float = 626.2  # cap on effective kiln fuel (GJ/h)
    thermal_mass_effective: float = 2.79  # GJ/C


class KilnExhaustHeatParams(BaseModel):
    """Parameters for kiln exhaust gas heat entering precalciner bottom."""

    k_kiln_exhaust: float = 0.5  # °C/h per °C difference


class TertiaryAirHeatParams(BaseModel):
    """Parameters for cooler tertiary air duct heat into precalciner."""

    k_tertiary: float = 0.3  # °C/h per °C difference


class AirCoolingParams(BaseModel):
    """Parameters for air flow cooling."""

    fan_flow_coefficient: float = 500.0  # m^3/h per %
    gas_density: float = 0.4  # kg/m^3
    c_p_air: float = 1.05  # kJ/(kg*K)
    air_cooling_scale: float = 1.5
    air_loss_frac_pc: float = 0.5
    air_loss_frac_cy4: float = 0.3
    air_loss_frac_cy3: float = 0.2
    t_ambient: float = 20.0
    thermal_mass_effective: float = 0.35


class MaterialHeatSinkParams(BaseModel):
    """Parameters for material flow heat sink (sensible heat)."""

    material_flow_threshold: float = 100.0  # t/h
    c_p_material: float = 0.9  # kJ/(kg*K)
    t_material_inlet: float = 80.0  # C
    heat_transfer_efficiency: float = 0.7
    material_cooling_scale: float = 1.0
    thermal_mass_effective: float = 0.35


class GasFlowExchangeParams(BaseModel):
    """Parameters for inter-stage gas flow heat exchange.

    Hot gas flows upward: kiln → PC → CY4 → CY3.
    Each stage heats the one above proportional to temperature difference.
    """

    k_kiln_to_pc: float = 0.0  # °C/h per °C difference (kiln_temp too unreliable)
    k_pc_to_cy4: float = 3.3  # °C/h per °C difference (0.055 * 60)
    k_cy4_to_cy3: float = 1.5  # °C/h per °C difference (0.025 * 60)


class CalcinationKineticsParams(BaseModel):
    """Parameters for Arrhenius-based calcination kinetics.

    Reaction: CaCO3 → CaO + CO2, ΔH = 179.4 kJ/mol
    Rate: d(DoC)/dt = k_eff(T) · (1 - DoC)
    Where: k_eff(T) = A_eff · exp(-Ea / (R·T))

    The effective pre-exponential (1e7 1/s) is a lumped rate constant
    that absorbs residence time and mass-transfer effects for the
    coarse spatial resolution of this model.
    """

    # Arrhenius parameters
    activation_energy: float = 175700.0  # J/mol (175.7 kJ/mol)
    effective_pre_exponential: float = 1e7  # 1/s (lumped effective rate)

    # Raw meal composition
    limestone_fraction: float = 0.42  # Fraction of raw meal that is CaCO3

    # Calcination enthalpy: 179.4 kJ/mol CaCO3 = 1.794 MJ/kg CaCO3
    calcination_enthalpy: float = 1.794  # MJ/kg CaCO3

    # Stage material inventory (tonnes of material held at each stage).
    # Controls residence time: τ = inventory / material_flow.
    # Typical cyclone holds 1-5 tonnes; PC/calciner somewhat more.
    stage_inventory_pc: float = 3.0  # tonnes
    stage_inventory_cy4: float = 2.0  # tonnes
    stage_inventory_cy3: float = 2.0  # tonnes

    material_flow_threshold: float = 100.0  # t/h

    # Initial DoC of raw meal entering CY3 (some calcination in upper cyclones)
    initial_doc: float = 0.05

    thermal_mass_effective: float = 0.35  # GJ/°C

    # CO2 equilibrium suppression.
    # Calcination is reversible: at high CO2 partial pressure, the back-reaction
    # (recarbonation) suppresses calcination. The suppression factor is:
    #   max(0, 1 - P_CO2 / P_eq(T))
    # where P_eq(T) is the Baker (1962) equilibrium pressure.
    enable_co2_equilibrium: bool = True
    co2_kiln_gas: float = 0.25  # CO2 mole fraction in kiln exit gas entering PC
    # Effective gas flow capacity (tonnes-equivalent/h). CO2 generation at each
    # stage is: Δ(CO2) ∝ (stage_inventory · limestone_fraction) / gas_flow_effective.
    # This couples mass inventory to CO2 partial pressure: larger stages or
    # stages with more CaCO3 generate more CO2 per unit reaction.
    gas_flow_effective: float = 1500.0  # tonnes-equivalent/h


# =============================================================================
# Heat Flow Module Implementations
# =============================================================================


class AmbientLossModule:
    """Conduction/radiation heat loss to environment."""

    name = "ambient_loss"

    def __init__(self, params: AmbientLossParams | None = None, enabled: bool = True):
        self.params = params or AmbientLossParams()
        self.enabled = enabled

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        if not self.enabled:
            return HeatFlowContribution()

        p = self.params

        # Compute time-varying k_ambient based on phase
        if state.in_warmup_phase and state.t_since_fuel_restart is not None:
            decay = np.exp(-state.t_since_fuel_restart / p.tau_k_warmup)
            k_ambient = p.k_ambient_warmup_late + (p.k_ambient_warmup_early - p.k_ambient_warmup_late) * decay
        else:
            decay = np.exp(-state.t_mins / p.tau_k_transition)
            k_ambient = p.k_ambient_late + (p.k_ambient_early - p.k_ambient_late) * decay

        # Heat loss proportional to temperature difference
        loss_pc = k_ambient * (state.temps.t_pc - p.t_ambient)
        loss_cy4 = k_ambient * (state.temps.t_cy4 - p.t_ambient)
        loss_cy3 = k_ambient * (state.temps.t_cy3 - p.t_ambient)

        return HeatFlowContribution(
            dT_pc=-loss_pc,
            dT_cy4=-loss_cy4,
            dT_cy3=-loss_cy3,
            q_total=0.0,  # Could compute if needed
        )


class FuelHeatingModule:
    """Heat from fuel combustion in PC and kiln — applied to PC only.

    CY4/CY3 receive heat indirectly via GasFlowExchangeModule.
    """

    name = "fuel_heating"

    def __init__(self, params: FuelHeatingParams | None = None, enabled: bool = True):
        self.params = params or FuelHeatingParams()
        self.enabled = enabled

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        if not self.enabled:
            return HeatFlowContribution()

        p = self.params

        # Linear fuel model, capped
        q_pc = min(max(0, inputs.pc_fuel_power) * p.pc_fuel_slope, p.pc_fuel_max)
        q_kiln = min(max(0, inputs.kiln_fuel_power) * p.kiln_fuel_slope, p.kiln_fuel_max)
        q_total = q_pc + q_kiln

        if q_total <= 0:
            return HeatFlowContribution()

        # All fuel heat goes to PC (GJ/h → °C/h)
        return HeatFlowContribution(
            dT_pc=q_total / p.thermal_mass_effective,
            q_total=q_total,
        )


class PcFuelModule:
    """Heat from PC fuel combustion only (no kiln fuel contribution).

    Used when ``split_fuel_heating=True`` in SimulationConfig so that
    PC-fuel and kiln-fuel contributions can be tracked separately.
    """

    name = "pc_fuel"

    def __init__(self, params: FuelHeatingParams | None = None, enabled: bool = True):
        self.params = params or FuelHeatingParams()
        self.enabled = enabled

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        if not self.enabled:
            return HeatFlowContribution()

        p = self.params
        q_pc = min(max(0, inputs.pc_fuel_power) * p.pc_fuel_slope, p.pc_fuel_max)

        if q_pc <= 0:
            return HeatFlowContribution()

        return HeatFlowContribution(
            dT_pc=q_pc / p.thermal_mass_effective,
            q_total=q_pc,
        )


class KilnExhaustHeatModule:
    """Heat from kiln exhaust gas entering precalciner bottom.

    Models the convective heat transfer from hot kiln exit gas into the
    bottom of the precalciner.  The driving force is the temperature
    difference between the incoming gas and the current PC temperature.
    """

    name = "kiln_exhaust_heat"

    def __init__(
        self, params: KilnExhaustHeatParams | None = None, enabled: bool = True
    ):
        self.params = params or KilnExhaustHeatParams()
        self.enabled = enabled

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        if not self.enabled:
            return HeatFlowContribution()

        p = self.params
        dT_pc = p.k_kiln_exhaust * max(
            0.0, inputs.kiln_exhaust_gas_temp - state.temps.t_pc
        )

        return HeatFlowContribution(dT_pc=dT_pc)


class TertiaryAirHeatModule:
    """Heat from cooler tertiary air duct into precalciner.

    Hot tertiary air drawn from the cooler enters the precalciner and
    transfers heat proportional to the temperature difference between
    the tertiary air and the current PC temperature.
    """

    name = "tertiary_air_heat"

    def __init__(
        self, params: TertiaryAirHeatParams | None = None, enabled: bool = True
    ):
        self.params = params or TertiaryAirHeatParams()
        self.enabled = enabled

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        if not self.enabled:
            return HeatFlowContribution()

        p = self.params
        dT_pc = p.k_tertiary * max(
            0.0, inputs.tertiary_air_temp - state.temps.t_pc
        )

        return HeatFlowContribution(dT_pc=dT_pc)


class AirCoolingModule:
    """Convective cooling from fan-driven air flow."""

    name = "air_cooling"

    def __init__(self, params: AirCoolingParams | None = None, enabled: bool = True):
        self.params = params or AirCoolingParams()
        self.enabled = enabled

    def _compute_air_mass_flow(self, fan_speed: float) -> float:
        """Estimate air mass flow from fan speed (kg/h)."""
        if fan_speed <= 0:
            return 0.0
        p = self.params
        volumetric_flow = fan_speed * p.fan_flow_coefficient
        return volumetric_flow * p.gas_density

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        if not self.enabled:
            return HeatFlowContribution()

        p = self.params
        m_dot_air = self._compute_air_mass_flow(inputs.fan_speed)

        if m_dot_air <= 0:
            return HeatFlowContribution()

        # Average stage temperature
        t_avg = (state.temps.t_pc + state.temps.t_cy4 + state.temps.t_cy3) / 3

        if t_avg <= p.t_ambient:
            return HeatFlowContribution()

        # Q = m_dot * c_p * deltaT (kJ/h -> GJ/h)
        q_air_total = m_dot_air * p.c_p_air * (t_avg - p.t_ambient) / 1e6
        q_air_total *= p.air_cooling_scale

        # Distribute across stages (GJ/h → °C/h)
        dT_air_pc = q_air_total * p.air_loss_frac_pc / p.thermal_mass_effective
        dT_air_cy4 = q_air_total * p.air_loss_frac_cy4 / p.thermal_mass_effective
        dT_air_cy3 = q_air_total * p.air_loss_frac_cy3 / p.thermal_mass_effective

        return HeatFlowContribution(
            dT_pc=-dT_air_pc,
            dT_cy4=-dT_air_cy4,
            dT_cy3=-dT_air_cy3,
            q_total=q_air_total,
        )


class MaterialHeatSinkModule:
    """Sensible heat absorbed by raw meal flow."""

    name = "material_heat_sink"

    def __init__(
        self,
        params: MaterialHeatSinkParams | None = None,
        enabled: bool = True,
        limestone_fraction: float = 0.42,
    ):
        self.params = params or MaterialHeatSinkParams()
        self.enabled = enabled
        self.limestone_fraction = limestone_fraction

    def _estimate_material_temperatures(
        self, temps: StageTemperatures
    ) -> tuple[float, float, float]:
        """Estimate material temperature at each stage inlet."""
        p = self.params

        # Material enters CY3 at inlet temperature
        t_mat_cy3 = p.t_material_inlet

        # Material heats up as it descends
        t_mat_exit_cy3 = t_mat_cy3 + p.heat_transfer_efficiency * (temps.t_cy3 - t_mat_cy3)
        t_mat_cy4 = t_mat_exit_cy3

        t_mat_exit_cy4 = t_mat_cy4 + p.heat_transfer_efficiency * (temps.t_cy4 - t_mat_cy4)
        t_mat_pc = t_mat_exit_cy4

        return t_mat_cy3, t_mat_cy4, t_mat_pc

    def _compute_heat_sink_at_stage(
        self,
        t_stage: float,
        t_material_inlet: float,
        m_dot_material: float,
        mass_fraction: float,
    ) -> float:
        """Compute heat absorbed at a single stage (GJ/h)."""
        p = self.params

        if m_dot_material <= 0 or t_stage <= t_material_inlet:
            return 0.0

        # Mass flow at this stage (t/h -> kg/h)
        m_dot_stage = m_dot_material * mass_fraction * 1000

        # Q = m_dot * c_p * deltaT (kJ/h -> GJ/h)
        return m_dot_stage * p.c_p_material * (t_stage - t_material_inlet) / 1e6

    def _mass_fraction_from_doc(self, doc: float) -> float:
        """Compute remaining solid mass fraction from degree of calcination.

        CaCO3 → CaO + CO2: each kg of CaCO3 calcined loses 0.44 kg as CO2.
        For raw meal with limestone_fraction f and DoC d:
            mass_remaining = 1 - f * d * 0.44
        """
        return 1.0 - self.limestone_fraction * doc * CO2_MASS_FRAC_CALCITE

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        if not self.enabled:
            return HeatFlowContribution()

        p = self.params

        if inputs.material_flow < p.material_flow_threshold:
            return HeatFlowContribution()

        # Mass fractions from DoC
        calc = state.calcination
        mf_cy3 = self._mass_fraction_from_doc(calc.doc_cy3) if calc else 1.0
        mf_cy4 = self._mass_fraction_from_doc(calc.doc_cy4) if calc else 0.85
        mf_pc = self._mass_fraction_from_doc(calc.doc_pc) if calc else 0.55

        # Estimate material temperatures
        t_mat_cy3, t_mat_cy4, t_mat_pc = self._estimate_material_temperatures(state.temps)

        # Heat absorbed at each stage
        q_mat_cy3 = self._compute_heat_sink_at_stage(
            state.temps.t_cy3, t_mat_cy3, inputs.material_flow, mf_cy3
        )
        q_mat_cy4 = self._compute_heat_sink_at_stage(
            state.temps.t_cy4, t_mat_cy4, inputs.material_flow, mf_cy4
        )
        q_mat_pc = self._compute_heat_sink_at_stage(
            state.temps.t_pc, t_mat_pc, inputs.material_flow, mf_pc
        )

        q_mat_total = (q_mat_cy3 + q_mat_cy4 + q_mat_pc) * p.material_cooling_scale

        # Convert to temperature change (GJ/h → °C/h)
        dT_mat_pc = q_mat_pc * p.material_cooling_scale / p.thermal_mass_effective
        dT_mat_cy4 = q_mat_cy4 * p.material_cooling_scale / p.thermal_mass_effective
        dT_mat_cy3 = q_mat_cy3 * p.material_cooling_scale / p.thermal_mass_effective

        return HeatFlowContribution(
            dT_pc=-dT_mat_pc,
            dT_cy4=-dT_mat_cy4,
            dT_cy3=-dT_mat_cy3,
            q_total=q_mat_total,
        )


class GasFlowExchangeModule:
    """Inter-stage heat exchange via upward gas flow.

    Hot gas flows kiln → PC → CY4 → CY3. Each stage heats the one above
    proportional to the temperature difference. The source stage cools
    by the same amount (energy conservation).
    """

    name = "gas_flow_exchange"

    def __init__(
        self, params: GasFlowExchangeParams | None = None, enabled: bool = True
    ):
        self.params = params or GasFlowExchangeParams()
        self.enabled = enabled

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        if not self.enabled:
            return HeatFlowContribution()

        p = self.params
        temps = state.temps

        # Kiln gas → PC (kiln_temp is an external input, no cooling term for kiln)
        dT_kiln_to_pc = p.k_kiln_to_pc * max(0, inputs.kiln_temp - temps.t_pc)

        # PC gas → CY4 (PC cools, CY4 heats)
        delta_pc_cy4 = p.k_pc_to_cy4 * max(0, temps.t_pc - temps.t_cy4)

        # CY4 gas → CY3 (CY4 cools, CY3 heats)
        delta_cy4_cy3 = p.k_cy4_to_cy3 * max(0, temps.t_cy4 - temps.t_cy3)

        return HeatFlowContribution(
            dT_pc=dT_kiln_to_pc - delta_pc_cy4,
            dT_cy4=delta_pc_cy4 - delta_cy4_cy3,
            dT_cy3=delta_cy4_cy3,
        )


class CalcinationKineticsModule:
    """Arrhenius-based calcination with CO2 composition tracking.

    Tracks CaCO3 → CaO + CO2 conversion at each stage using Arrhenius
    kinetics with CO2 equilibrium suppression (Baker 1962).

    For each stage, models the combined ODE:
        d(DoC)/dt = k(T)·(1-DoC) + ω·(DoC_upstream - DoC)

    This is a linear ODE with exact solution (unconditionally stable):
        DoC(t+dt) = DoC_ss + (DoC(t) - DoC_ss) · exp(-(k+ω)·dt)
    where DoC_ss = (k + ω·DoC_up) / (k + ω)

    The heat sink is computed from the actual CaCO3 consumed in the
    timestep, coupling composition to the thermal model.

    After compute(), the next-step calcination state is available via
    the ``next_calcination`` attribute.
    """

    name = "calcination_kinetics"

    def __init__(
        self, params: CalcinationKineticsParams | None = None, enabled: bool = True
    ):
        self.params = params or CalcinationKineticsParams()
        self.enabled = enabled
        self.next_calcination: StageCalcination | None = None

    @staticmethod
    def _co2_equilibrium_pressure(t_celsius: float) -> float:
        """Baker (1962) equilibrium CO2 partial pressure over CaCO3 (atm).

        log10(P_eq) = 7.079 - 8308 / T_kelvin
        At 800°C: ~0.22 atm, 850°C: ~0.6 atm, 900°C: ~1.3 atm.
        """
        t_kelvin = t_celsius + 273.15
        if t_kelvin <= 0:
            return 0.0
        return 10.0 ** (7.079 - 8308.0 / t_kelvin)

    def _co2_generation_factor(self, stage_inventory: float) -> float:
        """Per-stage CO2 generation factor from mass inventory.

        CO2 mole fraction increase per unit reaction rate (h):
            h = stage_inventory · limestone_fraction / gas_flow_effective

        Larger stages with more CaCO3 generate proportionally more CO2.
        """
        p = self.params
        if p.gas_flow_effective <= 0:
            return 0.0
        return stage_inventory * p.limestone_fraction / p.gas_flow_effective

    def _stage_co2_and_suppression(
        self,
        k_h: float,
        doc: float,
        co2_upstream: float,
        t_celsius: float,
        stage_inventory: float,
    ) -> tuple[float, float]:
        """Self-consistent CO2 mole fraction and suppression for one stage.

        The CO2 at a stage depends on the reaction rate, and the reaction rate
        depends on CO2 (through equilibrium suppression). This solves the
        coupled system in closed form:

            rate = k*(1-doc) * supp
            co2 = co2_upstream + h_stage * rate
            supp = max(0, 1 - co2 / P_eq(T))

        where h_stage = stage_inventory · limestone_fraction / gas_flow_effective.

        Solution: supp = (1 - co2_upstream/P_eq) / (1 + k*(1-doc)*h/P_eq)

        Returns: (co2_at_stage, suppression_factor)
        """
        p_eq = self._co2_equilibrium_pressure(t_celsius)

        if p_eq <= 1e-12:
            return co2_upstream, 0.0

        base_supp = 1.0 - co2_upstream / p_eq
        if base_supp <= 0:
            # Upstream CO2 already exceeds equilibrium — no calcination possible
            return co2_upstream, 0.0

        h = self._co2_generation_factor(stage_inventory)
        a = k_h * max(0.0, 1.0 - doc)  # unsuppressed rate at this DoC
        denom = 1.0 + a * h / p_eq
        supp = base_supp / denom
        co2 = co2_upstream + h * a * supp

        return co2, max(0.0, min(1.0, supp))

    def _arrhenius_rate(self, t_celsius: float) -> float:
        """Compute effective Arrhenius rate constant (1/s)."""
        t_kelvin = t_celsius + 273.15
        if t_kelvin <= 0:
            return 0.0
        p = self.params
        return p.effective_pre_exponential * np.exp(
            -p.activation_energy / (R_GAS * t_kelvin)
        )

    def _integrate_stage(
        self,
        doc_current: float,
        doc_upstream: float,
        k_h: float,
        omega: float,
        dt_h: float,
    ) -> tuple[float, float]:
        """Analytically integrate DoC for one stage over one timestep.

        Solves: d(DoC)/dt = k·(1-DoC) + ω·(DoC_up - DoC)
        Returns: (next_doc, delta_doc_from_reaction)
        """
        b = k_h + omega  # total rate constant
        if b < 1e-12:
            return doc_current, 0.0

        # Steady-state DoC for this stage
        doc_ss = (k_h + omega * doc_upstream) / b

        # Analytical solution
        decay = np.exp(-b * dt_h)
        next_doc = doc_ss + (doc_current - doc_ss) * decay
        next_doc = np.clip(next_doc, 0.0, 1.0)

        # CaCO3 consumed by reaction (not by transit).
        # Integrate the reaction part: k·(1-DoC) over the timestep.
        # Since DoC(t) = doc_ss + (doc_0-doc_ss)·exp(-bt),
        # (1-DoC)(t) = (1-doc_ss) - (doc_0-doc_ss)·exp(-bt)
        # ∫k·(1-DoC)dt = k·[(1-doc_ss)·dt + (doc_0-doc_ss)/b·(exp(-b·dt)-1)]
        if k_h < 1e-12:
            delta_reaction = 0.0
        else:
            delta_reaction = k_h * (
                (1 - doc_ss) * dt_h + (doc_current - doc_ss) / b * (decay - 1)
            )
            delta_reaction = max(0.0, delta_reaction)

        return next_doc, delta_reaction

    def compute(
        self,
        state: SimulationState,
        inputs: SimulationInputs,
    ) -> HeatFlowContribution:
        """Compute calcination heat sink and update next_calcination state.

        After calling this method, the next-step DoC and CO2 values are
        available via ``self.next_calcination``.
        """
        self.next_calcination = None

        if not self.enabled or state.calcination is None:
            return HeatFlowContribution()

        p = self.params
        doc = state.calcination
        dt_h = inputs.dt_h

        # Arrhenius rate at each stage (1/s → 1/h)
        k_pc = self._arrhenius_rate(state.temps.t_pc) * 3600
        k_cy4 = self._arrhenius_rate(state.temps.t_cy4) * 3600
        k_cy3 = self._arrhenius_rate(state.temps.t_cy3) * 3600

        # CO2 equilibrium suppression (self-consistent, bottom-up gas flow).
        # Each stage's CO2 generation scales with its solid inventory.
        if p.enable_co2_equilibrium:
            co2_pc, supp_pc = self._stage_co2_and_suppression(
                k_pc, doc.doc_pc, p.co2_kiln_gas, state.temps.t_pc,
                p.stage_inventory_pc,
            )
            co2_cy4, supp_cy4 = self._stage_co2_and_suppression(
                k_cy4, doc.doc_cy4, co2_pc, state.temps.t_cy4,
                p.stage_inventory_cy4,
            )
            co2_cy3, supp_cy3 = self._stage_co2_and_suppression(
                k_cy3, doc.doc_cy3, co2_cy4, state.temps.t_cy3,
                p.stage_inventory_cy3,
            )
            k_pc *= supp_pc
            k_cy4 *= supp_cy4
            k_cy3 *= supp_cy3
        else:
            co2_pc = co2_cy4 = co2_cy3 = 0.0

        # Material transit rates (1/h).
        # Mass loss from calcination reduces solid flow at downstream stages:
        # CaCO3 is 44% CO2 by mass, so calcined material is lighter.
        omega_pc = omega_cy4 = omega_cy3 = 0.0
        if inputs.material_flow >= p.material_flow_threshold:
            m_dot = inputs.material_flow
            # CY3 receives fresh feed at full mass
            omega_cy3 = m_dot / p.stage_inventory_cy3
            # CY4 receives material that has lost CO2 from CY3 calcination
            mf_cy3 = 1.0 - p.limestone_fraction * doc.doc_cy3 * CO2_MASS_FRAC_CALCITE
            omega_cy4 = (m_dot * mf_cy3) / p.stage_inventory_cy4
            # PC receives material that has lost CO2 from CY3+CY4 calcination
            mf_cy4 = 1.0 - p.limestone_fraction * doc.doc_cy4 * CO2_MASS_FRAC_CALCITE
            omega_pc = (m_dot * mf_cy4) / p.stage_inventory_pc

        # Integrate each stage analytically (top-down for upstream DoC)
        next_cy3, delta_cy3 = self._integrate_stage(
            doc.doc_cy3, p.initial_doc, k_cy3, omega_cy3, dt_h
        )
        next_cy4, delta_cy4 = self._integrate_stage(
            doc.doc_cy4, doc.doc_cy3, k_cy4, omega_cy4, dt_h
        )
        next_pc, delta_pc = self._integrate_stage(
            doc.doc_pc, doc.doc_cy4, k_pc, omega_pc, dt_h
        )

        # Heat sink from actual reaction (GJ per timestep → GJ/h)
        # q = inventory · limestone_frac · delta_reaction · enthalpy / dt_h
        q_pc = p.stage_inventory_pc * p.limestone_fraction * delta_pc * p.calcination_enthalpy / dt_h
        q_cy4 = p.stage_inventory_cy4 * p.limestone_fraction * delta_cy4 * p.calcination_enthalpy / dt_h
        q_cy3 = p.stage_inventory_cy3 * p.limestone_fraction * delta_cy3 * p.calcination_enthalpy / dt_h
        q_total = q_pc + q_cy4 + q_cy3

        self.next_calcination = StageCalcination(
            doc_pc=next_pc, doc_cy4=next_cy4, doc_cy3=next_cy3,
            co2_pc=co2_pc, co2_cy4=co2_cy4, co2_cy3=co2_cy3,
        )

        return HeatFlowContribution(
            dT_pc=-q_pc / p.thermal_mass_effective,
            dT_cy4=-q_cy4 / p.thermal_mass_effective,
            dT_cy3=-q_cy3 / p.thermal_mass_effective,
            q_total=q_total,
        )


# =============================================================================
# Simulation Configuration
# =============================================================================


class SimulationConfig(BaseModel):
    """Configuration for heat transfer simulation with ablation control."""

    dt_mins: float = 5.0
    t_ambient: float = 20.0
    fuel_threshold: float = 30.0  # GJ/h for phase detection
    redistribution_fraction: float = 0.05

    # Module configurations
    ambient_loss: AmbientLossParams = Field(default_factory=AmbientLossParams)
    fuel_heating: FuelHeatingParams = Field(default_factory=FuelHeatingParams)
    air_cooling: AirCoolingParams = Field(default_factory=AirCoolingParams)
    material_heat_sink: MaterialHeatSinkParams = Field(default_factory=MaterialHeatSinkParams)
    gas_flow_exchange: GasFlowExchangeParams = Field(default_factory=GasFlowExchangeParams)
    calcination_kinetics: CalcinationKineticsParams = Field(
        default_factory=CalcinationKineticsParams
    )

    # Split fuel heating into separate PC-only and kiln-exhaust modules.
    # When False (default), the original FuelHeatingModule is used unchanged.
    split_fuel_heating: bool = False
    kiln_exhaust_heat: KilnExhaustHeatParams = Field(
        default_factory=KilnExhaustHeatParams
    )
    tertiary_air_heat: TertiaryAirHeatParams = Field(
        default_factory=TertiaryAirHeatParams
    )

    # Ablation flags - set False to disable individual modules
    enable_ambient_loss: bool = True
    enable_fuel_heating: bool = True
    enable_air_cooling: bool = True
    enable_material_heat_sink: bool = True
    enable_gas_flow_exchange: bool = True
    enable_calcination_kinetics: bool = True
    enable_kiln_exhaust_heat: bool = True
    enable_tertiary_air_heat: bool = True

    # Initial DoC. Set from data or use steady-state estimate.
    initial_doc_pc: float = 0.85
    initial_doc_cy4: float = 0.40
    initial_doc_cy3: float = 0.10


# =============================================================================
# Main Simulator
# =============================================================================


class HeatTransferSimulator:
    """Modular heat transfer simulator for preheater tower."""

    def __init__(self, config: SimulationConfig | None = None):
        self.config = config or SimulationConfig()
        self._init_modules()

    def _init_modules(self) -> None:
        """Initialize heat flow modules based on config.

        When ``split_fuel_heating=True``, the combined FuelHeatingModule is
        replaced by PcFuelModule + KilnExhaustHeatModule + TertiaryAirHeatModule
        so that each source can be tracked and tuned independently.
        """
        c = self.config
        limestone_frac = c.calcination_kinetics.limestone_fraction
        self.calcination_module = CalcinationKineticsModule(
            c.calcination_kinetics, c.enable_calcination_kinetics
        )

        if c.split_fuel_heating:
            fuel_modules: list[HeatFlowModule] = [
                PcFuelModule(c.fuel_heating, c.enable_fuel_heating),
                KilnExhaustHeatModule(
                    c.kiln_exhaust_heat, c.enable_kiln_exhaust_heat
                ),
                TertiaryAirHeatModule(
                    c.tertiary_air_heat, c.enable_tertiary_air_heat
                ),
            ]
        else:
            fuel_modules = [
                FuelHeatingModule(c.fuel_heating, c.enable_fuel_heating),
            ]

        self.modules: list[HeatFlowModule] = [
            AmbientLossModule(c.ambient_loss, c.enable_ambient_loss),
            *fuel_modules,
            AirCoolingModule(c.air_cooling, c.enable_air_cooling),
            MaterialHeatSinkModule(
                c.material_heat_sink, c.enable_material_heat_sink,
                limestone_fraction=limestone_frac,
            ),
            GasFlowExchangeModule(c.gas_flow_exchange, c.enable_gas_flow_exchange),
            self.calcination_module,
        ]

    def get_enabled_modules(self) -> list[str]:
        """Return list of enabled module names."""
        return [m.name for m in self.modules if m.enabled]

    def _redistribute_energy_conserving(
        self,
        t0_pc: float,
        t0_cy4: float,
        t0_cy3: float,
    ) -> tuple[float, float, float]:
        """Energy-conserving redistribution when material flow stops."""
        frac = self.config.redistribution_fraction
        delta_cy4_to_pc = frac * max(0, t0_cy4 - t0_pc)
        delta_cy3_to_cy4 = frac * max(0, t0_cy3 - t0_cy4)

        return (
            t0_pc + delta_cy4_to_pc,
            t0_cy4 - delta_cy4_to_pc + delta_cy3_to_cy4,
            t0_cy3 - delta_cy3_to_cy4,
        )

    def simulate(
        self,
        initial_temps: dict[str, float],
        pc_fuel_power: np.ndarray,
        kiln_fuel_power: np.ndarray,
        kiln_temps: np.ndarray,
        fan_speeds: np.ndarray,
        material_flows: np.ndarray,
        n_steps: int,
        tertiary_air_temps: np.ndarray | None = None,
        kiln_exhaust_gas_temps: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Run simulation with all enabled modules.

        Args:
            initial_temps: Initial temperatures {"t_pc", "t_cy4", "t_cy3"}
            pc_fuel_power: PC fuel power array (GJ/h)
            kiln_fuel_power: Kiln fuel power array (GJ/h)
            kiln_temps: Kiln temperature array (C)
            fan_speeds: Fan speed array (%)
            material_flows: Material flow array (t/h)
            n_steps: Number of simulation steps
            tertiary_air_temps: Optional tertiary air temperature array (°C).
                Used by TertiaryAirHeatModule when split_fuel_heating=True.
                Defaults to SimulationInputs.tertiary_air_temp (700 °C).
            kiln_exhaust_gas_temps: Optional kiln exhaust gas temperature array
                (°C).  Used by KilnExhaustHeatModule when split_fuel_heating=True.
                Defaults to SimulationInputs.kiln_exhaust_gas_temp (900 °C).

        Returns:
            Dictionary with temperature arrays and diagnostics
        """
        c = self.config
        dt_mins = c.dt_mins
        dt_h = dt_mins / 60

        # Output arrays
        t_pc = np.zeros(n_steps)
        t_cy4 = np.zeros(n_steps)
        t_cy3 = np.zeros(n_steps)
        phase = np.zeros(n_steps, dtype=int)

        # DoC and CO2 composition tracking (only when kinetics enabled)
        tracks_calc = self.calcination_module.enabled
        if tracks_calc:
            doc_pc = np.zeros(n_steps)
            doc_cy4 = np.zeros(n_steps)
            doc_cy3 = np.zeros(n_steps)
            co2_pc = np.zeros(n_steps)
            co2_cy4 = np.zeros(n_steps)
            co2_cy3 = np.zeros(n_steps)

        # Per-module tracking for diagnostics
        module_contributions = {m.name: np.zeros(n_steps) for m in self.modules}

        # Initialize
        t0_pc = initial_temps.get("t_pc", 700)
        t0_cy4 = initial_temps.get("t_cy4", 650)
        t0_cy3 = initial_temps.get("t_cy3", 600)

        t_pc[0], t_cy4[0], t_cy3[0] = self._redistribute_energy_conserving(t0_pc, t0_cy4, t0_cy3)

        # Initialize DoC state
        if tracks_calc:
            doc_pc[0] = c.initial_doc_pc
            doc_cy4[0] = c.initial_doc_cy4
            doc_cy3[0] = c.initial_doc_cy3

        # Phase tracking
        fuel_restart_time: float | None = None
        in_warmup_phase = False

        for i in range(1, n_steps):
            t_mins = i * dt_mins

            # Get inputs (with bounds checking)
            q_pc = pc_fuel_power[i] if i < len(pc_fuel_power) else 0
            q_kiln = kiln_fuel_power[i] if i < len(kiln_fuel_power) else 0
            t_kiln = kiln_temps[i] if i < len(kiln_temps) and not np.isnan(kiln_temps[i]) else t_pc[i - 1]
            fan_speed = fan_speeds[i] if i < len(fan_speeds) else 0
            fan_speed = max(0, fan_speed) if not np.isnan(fan_speed) else 0
            m_dot = material_flows[i] if i < len(material_flows) else 0
            m_dot = max(0, m_dot) if not np.isnan(m_dot) else 0

            # Phase detection
            total_fuel = q_pc + q_kiln
            prev_fuel = (
                (pc_fuel_power[i - 1] if i - 1 < len(pc_fuel_power) else 0)
                + (kiln_fuel_power[i - 1] if i - 1 < len(kiln_fuel_power) else 0)
            )

            if total_fuel >= c.fuel_threshold and prev_fuel < c.fuel_threshold:
                fuel_restart_time = t_mins
                in_warmup_phase = True

            phase[i] = 1 if in_warmup_phase else 0

            # Build calcination state
            calc_state = None
            if tracks_calc:
                calc_state = StageCalcination(
                    doc_pc=doc_pc[i - 1],
                    doc_cy4=doc_cy4[i - 1],
                    doc_cy3=doc_cy3[i - 1],
                    co2_pc=co2_pc[i - 1],
                    co2_cy4=co2_cy4[i - 1],
                    co2_cy3=co2_cy3[i - 1],
                )

            # Build state and inputs
            state = SimulationState(
                temps=StageTemperatures(t_pc=t_pc[i - 1], t_cy4=t_cy4[i - 1], t_cy3=t_cy3[i - 1]),
                t_mins=t_mins,
                t_since_fuel_restart=(t_mins - fuel_restart_time) if fuel_restart_time else None,
                in_warmup_phase=in_warmup_phase,
                calcination=calc_state,
            )

            t_3air = (
                float(tertiary_air_temps[i])
                if tertiary_air_temps is not None
                and i < len(tertiary_air_temps)
                and not np.isnan(tertiary_air_temps[i])
                else 700.0
            )
            t_kiln_exhaust = (
                float(kiln_exhaust_gas_temps[i])
                if kiln_exhaust_gas_temps is not None
                and i < len(kiln_exhaust_gas_temps)
                and not np.isnan(kiln_exhaust_gas_temps[i])
                else 900.0
            )

            inputs = SimulationInputs(
                pc_fuel_power=q_pc,
                kiln_fuel_power=q_kiln,
                kiln_temp=t_kiln,
                fan_speed=fan_speed,
                material_flow=m_dot,
                dt_h=dt_h,
                tertiary_air_temp=t_3air,
                kiln_exhaust_gas_temp=t_kiln_exhaust,
            )

            # Compute contributions from all modules (uniform protocol)
            total_dT = HeatFlowContribution()
            for module in self.modules:
                contribution = module.compute(state, inputs)
                total_dT = total_dT + contribution
                module_contributions[module.name][i] = contribution.q_total

            # Read next calcination state from the kinetics module
            if tracks_calc and self.calcination_module.next_calcination is not None:
                nc = self.calcination_module.next_calcination
                doc_pc[i] = nc.doc_pc
                doc_cy4[i] = nc.doc_cy4
                doc_cy3[i] = nc.doc_cy3
                co2_pc[i] = nc.co2_pc
                co2_cy4[i] = nc.co2_cy4
                co2_cy3[i] = nc.co2_cy3

            # Euler integration for temperatures
            t_pc[i] = t_pc[i - 1] + dt_h * total_dT.dT_pc
            t_cy4[i] = t_cy4[i - 1] + dt_h * total_dT.dT_cy4
            t_cy3[i] = t_cy3[i - 1] + dt_h * total_dT.dT_cy3

            # Clamp to physical bounds
            t_pc[i] = np.clip(t_pc[i], c.t_ambient, 1200)
            t_cy4[i] = np.clip(t_cy4[i], c.t_ambient, 1200)
            t_cy3[i] = np.clip(t_cy3[i], c.t_ambient, 1200)

        result = {
            "t_pc": t_pc,
            "t_cy4": t_cy4,
            "t_cy3": t_cy3,
            "phase": phase,
        }

        # Add module contributions
        for name, values in module_contributions.items():
            result[f"q_{name}"] = values

        # Add DoC and CO2 outputs
        if tracks_calc:
            result["doc_pc"] = doc_pc
            result["doc_cy4"] = doc_cy4
            result["doc_cy3"] = doc_cy3
            # doc_exit is the DoC of material leaving PC → kiln
            # This is what s_ph_sol_doc measures (as percentage)
            result["doc_exit_pct"] = doc_pc * 100
            # Gas-phase CO2 mole fractions at each stage
            result["co2_pc"] = co2_pc
            result["co2_cy4"] = co2_cy4
            result["co2_cy3"] = co2_cy3

        return result
