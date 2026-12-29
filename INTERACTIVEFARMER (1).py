#!/usr/bin/env python
# coding: utf-8

# In[2]:


# ================================================================
# MAIZE–FALL ARMYWORM (FAW) MATHEMATICAL MODEL
# Trans Nzoia County, Kenya
#
# Deterministic nonlinear ODE model
# Temperature is an exogenous parameter, not a dynamic state.
#
# Run with:
# streamlit run maize_faw_app.py
# ================================================================

import streamlit as st
import numpy as np
import pandas as pd
import  matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.optimize import brentq

# ================================================================
# 1. PAGE CONFIGURATION
# ================================================================

st.set_page_config(
    page_title="Maize–FAW Mathematical Model",
    page_icon="🌽",
    layout="wide"
)

st.title("🌽 Maize Yield Response to Climate Warming and Fall Armyworm")
st.caption(
    "A deterministic nonlinear ODE model | "
    "Trans Nzoia County, Kenya | Temperature is an exogenous parameter"
)

# ================================================================
# 2. LANGUAGE SELECTION
# IMPORTANT: use the value returned by selectbox directly.
# Do not access st.session_state.lang_choice before initialization.
# ================================================================

language = st.sidebar.selectbox(
    "Language / Lugha",
    options=["English", "Kiswahili"],
    index=0,
    key="language_selector"
)

TEXT = {
    "English": {
        "settings": "Farmer and Farm Settings",
        "temperature": "Average temperature (°C)",
        "rainfall": "Seasonal rainfall (mm)",
        "fertilizer": "Fertilizer applied (kg/ha)",
        "moisture": "Relative soil moisture (%)",
        "fertility": "Soil fertility",
        "pests": "Initial FAW population (model units)",
        "biomass": "Initial maize biomass (tonnes/ha)",
        "farm_size": "Farm size (acres)",
        "efficacy": "Pest intervention effectiveness (%)",
        "cost": "Intervention cost per acre (KSh)",
        "price": "Maize selling price per tonne (KSh)",
        "tabs": [
            "Simulation",
            "Temperature Scenarios",
            "Equilibrium and Stability",
            "Harvest and Economics",
            "Parameters and Data"
        ],
        "results": "Simulation Results",
        "remarks": "Interpretation and Recommendations",
        "download": "Download simulation CSV",
        "scenario_download": "Download temperature scenarios CSV",
        "yield": "Harvest biomass estimate",
        "production": "Estimated farm production",
        "revenue": "Estimated gross revenue",
        "net": "Estimated net revenue after intervention cost",
        "no_pest": "No-FAW comparison",
        "intervention": "Pest intervention comparison",
        "model": "Mathematical Model",
        "temp_comparison": "Temperature Comparison",
        "stability": "Equilibrium and Stability Analysis",
        "parameters": "Model Parameters"
    },
    "Kiswahili": {
        "settings": "Mipangilio ya Mkulima na Shamba",
        "temperature": "Wastani wa joto (°C)",
        "rainfall": "Mvua za msimu (mm)",
        "fertilizer": "Mbolea iliyowekwa (kg/ha)",
        "moisture": "Unyevu wa udongo (%)",
        "fertility": "Rutuba ya udongo",
        "pests": "Idadi ya awali ya FAW (vipimo vya modeli)",
        "biomass": "Biomasi ya awali ya mahindi (tani/ha)",
        "farm_size": "Ukubwa wa shamba (ekari)",
        "efficacy": "Ufanisi wa kudhibiti wadudu (%)",
        "cost": "Gharama ya udhibiti kwa ekari (KSh)",
        "price": "Bei ya kuuza tani moja ya mahindi (KSh)",
        "tabs": [
            "Uigaji",
            "Hali za Joto",
            "Usawa na Uthabiti",
            "Mavuno na Uchumi",
            "Vigezo na Data"
        ],
        "results": "Matokeo ya Uigaji",
        "remarks": "Tafsiri na Mapendekezo",
        "download": "Pakua CSV ya uigaji",
        "scenario_download": "Pakua CSV ya hali za joto",
        "yield": "Makadirio ya biomasi wakati wa mavuno",
        "production": "Makadirio ya uzalishaji wa shamba",
        "revenue": "Mapato ghafi yanayokadiriwa",
        "net": "Mapato baada ya gharama ya udhibiti",
        "no_pest": "Ulinganisho bila FAW",
        "intervention": "Ulinganisho wa udhibiti wa wadudu",
        "model": "Modeli ya Hisabati",
        "temp_comparison": "Ulinganisho wa Joto",
        "stability": "Uchambuzi wa Usawa na Uthabiti",
        "parameters": "Vigezo vya Modeli"
    }
}

def tr(key):
    return TEXT[language].get(key, key)


# ================================================================
# 3. MODEL PARAMETERS
# Existing project values are retained where applicable.
# ================================================================

K_BASE = 489056 / 105190
B0_DEFAULT = 0.10 * K_BASE
P0_DEFAULT = 50.0
T_END = 120.0

# Maize thermal parameters
T_MIN_MAIZE = 13.5
T_OPT_MAIZE = 30.5
T_MAX_MAIZE = 38.0
R_MAX = 0.06

# Existing FAW calibration data
T_DATA = np.array([20.0, 25.0, 30.0])
RM_DATA = np.array([0.068, 0.137, 0.224])
L_DATA = np.array([57.20, 39.87, 27.18])

# Existing model coefficients
ALPHA_25 = 7.79060e-4
C_BETA = 0.20

# Rainfall response parameter
K_WATER = 100.0
W_REFERENCE = 600.0

# Economic assumptions are editable in the sidebar.
# These are user-entered scenario assumptions, not verified market data.
DEFAULT_MAIZE_PRICE = 35000.0
DEFAULT_INTERVENTION_COST = 1500.0


# ================================================================
# 4. BIOLOGICAL RESPONSE FUNCTIONS
# ================================================================

def maize_temperature_response(T):
    """
    Cardinal-temperature response:
    zero at Tmin and Tmax, with a maximum near Topt.

    Values outside the viable temperature range give zero growth.
    This is a biological response limit, not a slider restriction.
    """

    T = float(T)

    if T <= T_MIN_MAIZE or T >= T_MAX_MAIZE:
        return 0.0

    left = (T - T_MIN_MAIZE) / (
        T_OPT_MAIZE - T_MIN_MAIZE
    )

    right = (T_MAX_MAIZE - T) / (
        T_MAX_MAIZE - T_OPT_MAIZE
    )

    exponent = (
        (T_MAX_MAIZE - T_OPT_MAIZE)
        / (T_OPT_MAIZE - T_MIN_MAIZE)
    )

    response = left * (right ** exponent)

    # Normalize the response so that the peak is approximately one.
    return float(np.clip(response, 0.0, 1.0))


def rainfall_factor(rainfall):
    """
    Saturating rainfall response normalized to the 600 mm reference.
    """
    rainfall = max(float(rainfall), 0.0)

    raw = rainfall / (rainfall + K_WATER)
    reference = W_REFERENCE / (W_REFERENCE + K_WATER)

    return raw / reference if reference > 0 else 0.0


def fertilizer_factor(fertilizer):
    """
    Simple saturating fertilizer response.
    The response is an explicit modelling assumption.
    """
    fertilizer = max(float(fertilizer), 0.0)

    return 0.5 + 0.5 * (
        fertilizer / (fertilizer + 100.0)
    ) * 2.0


def soil_moisture_factor(moisture_percent):
    """
    Relative moisture factor.
    50% is treated as the reference moisture condition.
    """
    moisture = np.clip(float(moisture_percent), 0.0, 100.0)

    return moisture / 50.0


def soil_fertility_factor(fertility):
    """
    Fertility index entered by the user.
    1.0 is the reference condition.
    """
    return float(np.clip(fertility, 0.5, 1.5))


def maize_growth_rate(T, rainfall, fertilizer,
                      moisture, fertility):
    """
    Effective maize growth rate r(T,W,F,M,S).

    The temperature response is combined with rainfall,
    fertilizer, moisture and fertility factors.
    """

    return (
        R_MAX
        * maize_temperature_response(T)
        * rainfall_factor(rainfall)
        * fertilizer_factor(fertilizer)
        * soil_moisture_factor(moisture)
        * soil_fertility_factor(fertility)
    )


def faw_development_duration(T):
    """
    Approximate FAW development duration in days.

    Uses the supplied values at 20, 25 and 30 degrees C.
    Linear extrapolation is used beyond the calibration points.
    A lower bound prevents biologically implausible negative
    development durations.

    The extrapolation should be replaced with validated local
    thermal-development data when available.
    """

    T = float(T)

    duration_model = interp1d(
        T_DATA,
        L_DATA,
        kind="linear",
        fill_value="extrapolate"
    )

    duration = float(duration_model(T))

    return max(duration, 8.0)


def faw_mortality_rate(T):
    """
    Mortality proxy mu(T) = 1 / development-duration proxy.

    This is a simplifying assumption: development duration is
    not necessarily identical to adult mortality lifespan.
    """

    duration = faw_development_duration(T)

    return 1.0 / duration


def faw_thermal_response(T):
    """
    Illustrative FAW thermal response centered at 28°C.
    Replace with a validated temperature-dependent fecundity
    or reproduction function when suitable data are available.
    """

    return float(np.exp(-((float(T) - 28.0) / 12.0) ** 2))


def feeding_rate(T):
    """
    Temperature-dependent maize feeding coefficient.
    Alpha25 is retained as the reference value.
    """

    return ALPHA_25 * np.exp(
        -((float(T) - 28.0) / 12.0) ** 2
    )


def faw_reproduction_rate(T):
    """
    Beta(T) = c_beta * mu(T) * FAW thermal response.

    This makes the reproduction coefficient temperature-sensitive.
    """

    return (
        C_BETA
        * faw_mortality_rate(T)
        * faw_thermal_response(T)
    )


# ================================================================
# 5. ODE SYSTEM
# ================================================================

def maize_faw_ode(t, y, params):
    """
    State variables:
        B(t): maize biomass, tonnes/ha
        P(t): FAW population in model units

    dB/dt = r B(1 - B/K) - alpha P B
    dP/dt = beta P B - mu P

    Climate variables are fixed parameters for each scenario.
    """

    B, P = y

    # Prevent small numerical negatives from propagating.
    B = max(float(B), 0.0)
    P = max(float(P), 0.0)

    r = params["r"]
    K = params["K"]
    alpha = params["alpha"]
    beta = params["beta"]
    mu = params["mu"]

    intervention = params["intervention"]

    # Intervention reduces the effective feeding coefficient.
    alpha_effective = alpha * (1.0 - intervention)

    dBdt = (
        r * B * (1.0 - B / K)
        - alpha_effective * P * B
    )

    dPdt = beta * P * B - mu * P

    return [dBdt, dPdt]


def make_parameters(
    T,
    rainfall,
    fertilizer,
    moisture,
    fertility,
    intervention=0.0,
    K=K_BASE
):
    return {
        "T": float(T),
        "K": float(K),
        "r": maize_growth_rate(
            T, rainfall, fertilizer, moisture, fertility
        ),
        "alpha": feeding_rate(T),
        "beta": faw_reproduction_rate(T),
        "mu": faw_mortality_rate(T),
        "intervention": float(
            np.clip(intervention, 0.0, 1.0)
        ),
        "rainfall": float(rainfall),
        "fertilizer": float(fertilizer),
        "moisture": float(moisture),
        "fertility": float(fertility)
    }


def simulate_model(
    params,
    B0,
    P0,
    t_end=T_END,
    n_points=301
):
    """Solve the ODE system over the growing season."""

    times = np.linspace(0.0, float(t_end), int(n_points))

    solution = solve_ivp(
        fun=lambda t, y: maize_faw_ode(t, y, params),
        t_span=(0.0, float(t_end)),
        y0=[max(float(B0), 0.0), max(float(P0), 0.0)],
        t_eval=times,
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
        max_step=1.0
    )

    if not solution.success:
        raise RuntimeError(
            "ODE solver failed: " + solution.message
        )

    B = np.maximum(solution.y[0], 0.0)
    P = np.maximum(solution.y[1], 0.0)

    return pd.DataFrame({
        "Day": solution.t,
        "Maize biomass (tonnes/ha)": B,
        "FAW population (model units)": P
    })


# ================================================================
# 6. EQUILIBRIUM AND JACOBIAN
# ================================================================

def equilibrium_analysis(params):
    """
    Equilibria for the autonomous system.

    Pest-free equilibrium:
        E0 = (K, 0)

    Coexistence equilibrium:
        B* = mu / beta
        P* = r/alpha * (1 - B*/K)

    The coexistence equilibrium is biologically feasible only
    when beta > 0, alpha > 0 and 0 < B* < K.
    """

    r = params["r"]
    K = params["K"]
    alpha = params["alpha"] * (
        1.0 - params["intervention"]
    )
    beta = params["beta"]
    mu = params["mu"]

    if mu > 0:
        R0 = beta * K / mu
    else:
        R0 = np.inf

    E0 = np.array([K, 0.0])

    coexistence = None

    if beta > 0 and alpha > 0:
        B_star = mu / beta
        P_star = (
            r / alpha * (1.0 - B_star / K)
            if K > 0 else -1.0
        )

        if 0 < B_star < K and P_star > 0:
            coexistence = np.array([B_star, P_star])

    def jacobian(B, P):
        J11 = r * (1.0 - 2.0 * B / K) - alpha * P
        J12 = -alpha * B
        J21 = beta * P
        J22 = beta * B - mu

        return np.array([
            [J11, J12],
            [J21, J22]
        ])

    J_E0 = jacobian(E0[0], E0[1])
    eig_E0 = np.linalg.eigvals(J_E0)

    coexistence_result = None

    if coexistence is not None:
        J_star = jacobian(
            coexistence[0], coexistence[1]
        )
        eig_star = np.linalg.eigvals(J_star)

        coexistence_result = {
            "equilibrium": coexistence,
            "jacobian": J_star,
            "eigenvalues": eig_star,
            "stable": bool(
                np.all(np.real(eig_star) < 0)
            )
        }

    return {
        "R0": R0,
        "E0": E0,
        "J_E0": J_E0,
        "eig_E0": eig_E0,
        "coexistence": coexistence_result
    }


def classify_eigenvalues(eigenvalues):
    real_parts = np.real(eigenvalues)

    if np.all(real_parts < -1e-8):
        return "Locally asymptotically stable"

    if np.all(real_parts > 1e-8):
        return "Unstable"

    if np.any(real_parts > 1e-8) and np.any(
        real_parts < -1e-8
    ):
        return "Saddle: unstable"

    return "Non-hyperbolic or inconclusive"


# ================================================================
# 7. FARM INPUTS
# ================================================================

st.sidebar.header(tr("settings"))

temperature = st.sidebar.slider(
    tr("temperature"),
    min_value=10.0,
    max_value=40.0,
    value=25.0,
    step=0.5,
    key="farm_temperature"
)

rainfall = st.sidebar.number_input(
    tr("rainfall"),
    min_value=0.0,
    max_value=3000.0,
    value=600.0,
    step=25.0
)

fertilizer = st.sidebar.number_input(
    tr("fertilizer"),
    min_value=0.0,
    max_value=1000.0,
    value=100.0,
    step=10.0
)

moisture = st.sidebar.slider(
    tr("moisture"),
    min_value=0,
    max_value=100,
    value=50,
    step=5
)

fertility = st.sidebar.slider(
    tr("fertility"),
    min_value=0.5,
    max_value=1.5,
    value=1.0,
    step=0.1
)

P0 = st.sidebar.number_input(
    tr("pests"),
    min_value=0.0,
    max_value=100000.0,
    value=P0_DEFAULT,
    step=10.0
)

B0_fraction = st.sidebar.slider(
    "Initial maize biomass as a fraction of K",
    min_value=0.01,
    max_value=1.0,
    value=0.10,
    step=0.01
)

B0 = B0_fraction * K_BASE

farm_acres = st.sidebar.number_input(
    tr("farm_size"),
    min_value=0.01,
    max_value=10000.0,
    value=1.0,
    step=0.25
)

intervention_percent = st.sidebar.slider(
    tr("efficacy"),
    min_value=0,
    max_value=100,
    value=0,
    step=5
)

intervention = intervention_percent / 100.0

intervention_cost = st.sidebar.number_input(
    tr("cost"),
    min_value=0.0,
    max_value=1000000.0,
    value=DEFAULT_INTERVENTION_COST,
    step=100.0
)

maize_price = st.sidebar.number_input(
    tr("price"),
    min_value=0.0,
    max_value=1000000.0,
    value=DEFAULT_MAIZE_PRICE,
    step=1000.0
)

growing_days = st.sidebar.slider(
    "Simulation duration (days)",
    min_value=30,
    max_value=240,
    value=120,
    step=10
)

# ================================================================
# 8. CURRENT FARM SCENARIO
# ================================================================

params = make_parameters(
    T=temperature,
    rainfall=rainfall,
    fertilizer=fertilizer,
    moisture=moisture,
    fertility=fertility,
    intervention=intervention
)

try:
    current_results = simulate_model(
        params,
        B0,
        P0,
        t_end=growing_days
    )
except Exception as error:
    st.error(f"Simulation failed: {error}")
    st.stop()

final_B = float(
    current_results["Maize biomass (tonnes/ha)"].iloc[-1]
)

final_P = float(
    current_results["FAW population (model units)"].iloc[-1]
)

farm_hectares = farm_acres * 0.404686
farm_production = final_B * farm_hectares

gross_revenue = farm_production * maize_price
intervention_total_cost = farm_acres * intervention_cost
net_revenue = gross_revenue - intervention_total_cost

# ================================================================
# 9. NAVIGATION TABS
# ================================================================

tab_names = tr("tabs")

tab_sim, tab_temp, tab_stability, tab_economics, tab_parameters = (
    st.tabs(tab_names)
)

# ================================================================
# 10. SIMULATION TAB
# ================================================================

with tab_sim:

    st.subheader(tr("results"))

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Temperature",
        f"{temperature:.1f} °C"
    )

    c2.metric(
        tr("yield"),
        f"{final_B:.3f} t/ha"
    )

    c3.metric(
        "Final FAW population",
        f"{final_P:.2f}"
    )

    c4.metric(
        "R₀",
        f"{equilibrium_analysis(params)['R0']:.3f}"
    )

    fig1, ax1 = plt.subplots()

    ax1.plot(
        current_results["Day"],
        current_results["Maize biomass (tonnes/ha)"],
        label="Maize biomass"
    )

    ax1.set_xlabel("Time (days)")
    ax1.set_ylabel("Maize biomass (tonnes/ha)")
    ax1.set_title("Maize biomass through the growing season")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    st.pyplot(fig1)
    plt.close(fig1)

    fig2, ax2 = plt.subplots()

    ax2.plot(
        current_results["Day"],
        current_results["FAW population (model units)"],
        label="FAW population"
    )

    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("FAW population (model units)")
    ax2.set_title("FAW population through the growing season")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    st.pyplot(fig2)
    plt.close(fig2)

    fig3, ax3 = plt.subplots()

    ax3.plot(
        current_results["Day"],
        current_results["Maize biomass (tonnes/ha)"],
        label="Maize biomass"
    )

    ax3.set_xlabel("Time (days)")
    ax3.set_ylabel("Maize biomass (tonnes/ha)")
    ax3.set_title("Maize biomass and FAW population")

    ax3_twin = ax3.twinx()

    ax3_twin.plot(
        current_results["Day"],
        current_results["FAW population (model units)"],
        linestyle="--",
        label="FAW population"
    )

    ax3_twin.set_ylabel("FAW population (model units)")

    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()

    ax3.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="best"
    )

    ax3.grid(True, alpha=0.25)

    st.pyplot(fig3)
    plt.close(fig3)

    st.markdown(f"### {tr('remarks')}")

    R0_current = equilibrium_analysis(params)["R0"]

    if temperature < 20:
        st.info(
            "Cool conditions: the selected temperature is below "
            "the central range of the supplied FAW calibration data. "
            "Check local maize growth and pest-development data."
        )
    elif temperature <= 30:
        st.info(
            "Moderate temperature scenario: the temperature lies "
            "within or near the supplied 20–30°C FAW calibration range."
        )
    elif temperature < T_MAX_MAIZE:
        st.warning(
            "Warm scenario: the maize thermal response approaches "
            "its upper-temperature boundary. Compare biomass and "
            "pest trajectories carefully."
        )
    else:
        st.warning(
            "At or above the model's upper maize thermal threshold, "
            "the assumed maize growth response is zero. This is a "
            "model assumption and should not be interpreted as a "
            "universal field threshold."
        )

    if rainfall < 300:
        st.warning(
            "Low rainfall input: the rainfall response factor "
            "reduces the modelled maize growth rate."
        )
    elif rainfall >= 600:
        st.info(
            "Rainfall is at or above the model's 600 mm reference. "
            "The rainfall response saturates rather than increasing "
            "without limit."
        )

    if R0_current > 1:
        st.warning(
            f"R₀ = {R0_current:.3f} is above one under the model's "
            "threshold definition. This indicates that the pest-free "
            "equilibrium can be unstable to pest invasion in the "
            "uncontrolled model, subject to the model assumptions."
        )
    else:
        st.success(
            f"R₀ = {R0_current:.3f} is at or below one. Under this "
            "model's threshold definition, sustained pest invasion "
            "is not predicted near the pest-free equilibrium."
        )

    st.caption(
        "Important: biomass is the model state, not a validated "
        "grain-yield forecast. Field calibration is needed before "
        "using these estimates for farm decisions."
    )

    st.download_button(
        label=tr("download"),
        data=current_results.to_csv(index=False).encode("utf-8"),
        file_name="maize_faw_simulation.csv",
        mime="text/csv"
    )


# ================================================================
# 11. TEMPERATURE SCENARIO COMPARISON
# ================================================================

with tab_temp:

    st.subheader(tr("temp_comparison"))

    st.write(
        "Compare the farmer's selected temperature with alternative "
        "temperatures while holding the other inputs fixed."
    )

    default_scenarios = [20.0, 25.0, 26.0, 28.0, 30.0]

    scenario_temperatures = st.multiselect(
        "Select temperatures (°C)",
        options=list(np.arange(10.0, 40.5, 0.5)),
        default=default_scenarios
    )

    include_current = st.checkbox(
        "Include my selected temperature",
        value=True
    )

    scenario_list = list(scenario_temperatures)

    if include_current and temperature not in scenario_list:
        scenario_list.append(temperature)

    scenario_list = sorted(set(scenario_list))

    scenario_rows = []
    scenario_curves = {}

    for T in scenario_list:

        scenario_params = make_parameters(
            T=T,
            rainfall=rainfall,
            fertilizer=fertilizer,
            moisture=moisture,
            fertility=fertility,
            intervention=intervention
        )

        try:
            sim = simulate_model(
                scenario_params,
                B0,
                P0,
                t_end=growing_days
            )

            B_end = float(
                sim["Maize biomass (tonnes/ha)"].iloc[-1]
            )

            P_end = float(
                sim["FAW population (model units)"].iloc[-1]
            )

            analysis = equilibrium_analysis(scenario_params)

            scenario_rows.append({
                "Temperature (°C)": T,
                "Maize growth rate (1/day)": scenario_params["r"],
                "FAW feeding coefficient": scenario_params["alpha"],
                "FAW reproduction coefficient": scenario_params["beta"],
                "FAW mortality coefficient": scenario_params["mu"],
                "Final biomass (tonnes/ha)": B_end,
                "Final FAW population": P_end,
                "R0": analysis["R0"]
            })

            scenario_curves[T] = sim

        except Exception as error:
            st.warning(
                f"Could not simulate {T:.1f}°C: {error}"
            )

    if scenario_rows:

        scenario_df = pd.DataFrame(scenario_rows)

        st.dataframe(
            scenario_df,
            use_container_width=True,
            hide_index=True
        )

        fig4, ax4 = plt.subplots()

        for T, sim in scenario_curves.items():
            ax4.plot(
                sim["Day"],
                sim["Maize biomass (tonnes/ha)"],
                label=f"{T:.1f}°C"
            )

        ax4.set_xlabel("Time (days)")
        ax4.set_ylabel("Maize biomass (tonnes/ha)")
        ax4.set_title("Maize biomass under different temperatures")
        ax4.grid(True, alpha=0.3)
        ax4.legend()

        st.pyplot(fig4)
        plt.close(fig4)

        fig5, ax5 = plt.subplots()

        ax5.plot(
            scenario_df["Temperature (°C)"],
            scenario_df["Final biomass (tonnes/ha)"],
            marker="o"
        )

        ax5.set_xlabel("Temperature (°C)")
        ax5.set_ylabel("Final biomass (tonnes/ha)")
        ax5.set_title("Harvest biomass estimate versus temperature")
        ax5.grid(True, alpha=0.3)

        st.pyplot(fig5)
        plt.close(fig5)

        fig6, ax6 = plt.subplots()

        ax6.plot(
            scenario_df["Temperature (°C)"],
            scenario_df["Final FAW population"],
            marker="o"
        )

        ax6.set_xlabel("Temperature (°C)")
        ax6.set_ylabel("Final FAW population (model units)")
        ax6.set_title("FAW population versus temperature")
        ax6.grid(True, alpha=0.3)

        st.pyplot(fig6)
        plt.close(fig6)

        st.download_button(
            label=tr("scenario_download"),
            data=scenario_df.to_csv(index=False).encode("utf-8"),
            file_name="maize_faw_temperature_scenarios.csv",
            mime="text/csv"
        )

    else:
        st.warning("Select at least one temperature scenario.")


# ================================================================
# 12. EQUILIBRIUM AND LOCAL STABILITY
# ================================================================

with tab_stability:

    st.subheader(tr("stability"))

    analysis = equilibrium_analysis(params)

    st.metric("Basic reproduction number (R₀)", f"{analysis['R0']:.5f}")

    st.markdown("### Pest-free equilibrium")

    st.latex(
        r"E_0=(K,0)"
    )

    st.write(
        "At this equilibrium, maize biomass is at the model's "
        "effective carrying capacity and the FAW population is zero."
    )

    st.write("Pest-free equilibrium coordinates:")

    st.write({
        "B*": float(analysis["E0"][0]),
        "P*": float(analysis["E0"][1])
    })

    st.write("Jacobian at the pest-free equilibrium:")

    st.dataframe(
        pd.DataFrame(
            analysis["J_E0"],
            index=["dB/dt", "dP/dt"],
            columns=["B", "P"]
        )
    )

    eig0 = analysis["eig_E0"]

    st.write("Eigenvalues at the pest-free equilibrium:")

    st.write([
        f"{np.real(x):.6f} "
        f"{'+' if np.imag(x) >= 0 else '-'} "
        f"{abs(np.imag(x)):.6f}i"
        for x in eig0
    ])

    st.write(
        "Classification:",
        classify_eigenvalues(eig0)
    )

    if analysis["coexistence"] is not None:

        st.markdown("### Coexistence equilibrium")

        st.latex(
            r"B^*=\frac{\mu}{\beta}, \qquad "
            r"P^*=\frac{r}{\alpha}"
            r"\left(1-\frac{\mu}{\beta K}\right)"
        )

        coexist = analysis["coexistence"]

        st.write({
            "B* (tonnes/ha)": float(
                coexist["equilibrium"][0]
            ),
            "P* (model units)": float(
                coexist["equilibrium"][1]
            )
        })

        st.write("Jacobian at coexistence equilibrium:")

        st.dataframe(
            pd.DataFrame(
                coexist["jacobian"],
                index=["dB/dt", "dP/dt"],
                columns=["B", "P"]
            )
        )

        st.write("Eigenvalues:")

        st.write([
            f"{np.real(x):.6f} "
            f"{'+' if np.imag(x) >= 0 else '-'} "
            f"{abs(np.imag(x)):.6f}i"
            for x in coexist["eigenvalues"]
        ])

        st.write(
            "Classification:",
            classify_eigenvalues(coexist["eigenvalues"])
        )

    else:

        st.info(
            "No positive coexistence equilibrium exists under the "
            "current parameter values. This can occur when the "
            "reproduction threshold is not met or the effective "
            "feeding coefficient is zero."
        )

    st.markdown("### Interpretation")

    if analysis["R0"] > 1:
        st.write(
            "Since R₀ > 1, the pest-free equilibrium is expected "
            "to be unstable to pest invasion for the untreated "
            "model under the standard threshold conditions."
        )
    elif analysis["R0"] < 1:
        st.write(
            "Since R₀ < 1, the pest-free equilibrium is locally "
            "stable against small pest introductions under the "
            "standard threshold conditions, provided maize growth "
            "is positive and the model assumptions hold."
        )
    else:
        st.write(
            "R₀ is approximately one. The threshold case requires "
            "careful interpretation and may not be classified using "
            "the reproduction number alone."
        )

    st.caption(
        "The coexistence and Jacobian calculations use the effective "
        "feeding coefficient after the selected intervention. "
        "R₀ is a model threshold, not a measured field infestation rate."
    )


# ================================================================
# 13. HARVEST, FARM PRODUCTION AND ECONOMICS
# ================================================================

with tab_economics:

    st.subheader(tr("yield"))

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Biomass at harvest (tonnes/ha)",
        f"{final_B:.3f}"
    )

    c2.metric(
        tr("production"),
        f"{farm_production:.3f} tonnes"
    )

    c3.metric(
        "Farm size",
        f"{farm_acres:.2f} acres"
    )

    st.markdown("### Economic scenario")

    st.write(
        "The following calculation assumes that the modelled final "
        "biomass can be valued at the entered maize price. This is "
        "only a simplified economic scenario: biomass is not "
        "automatically equivalent to harvested grain."
    )

    e1, e2, e3 = st.columns(3)

    e1.metric(
        tr("revenue"),
        f"KSh {gross_revenue:,.2f}"
    )

    e2.metric(
        "Intervention cost",
        f"KSh {intervention_total_cost:,.2f}"
    )

    e3.metric(
        tr("net"),
        f"KSh {net_revenue:,.2f}"
    )

    st.markdown("### Compare pest-management options")

    intervention_options = {
        "No intervention": 0.0,
        "25% effectiveness": 0.25,
        "50% effectiveness": 0.50,
        "75% effectiveness": 0.75,
        "90% effectiveness": 0.90
    }

    comparison_rows = []

    for option_name, efficacy in intervention_options.items():

        option_params = make_parameters(
            T=temperature,
            rainfall=rainfall,
            fertilizer=fertilizer,
            moisture=moisture,
            fertility=fertility,
            intervention=efficacy
        )

        option_sim = simulate_model(
            option_params,
            B0,
            P0,
            t_end=growing_days
        )

        option_B = float(
            option_sim["Maize biomass (tonnes/ha)"].iloc[-1]
        )

        option_production = option_B * farm_hectares
        option_revenue = option_production * maize_price

        option_cost = (
            farm_acres * intervention_cost
            if efficacy > 0 else 0.0
        )

        comparison_rows.append({
            "Option": option_name,
            "Assumed effectiveness (%)": efficacy * 100,
            "Final biomass (tonnes/ha)": option_B,
            "Farm production (tonnes)": option_production,
            "Gross revenue (KSh)": option_revenue,
            "Intervention cost (KSh)": option_cost,
            "Net revenue before other costs (KSh)": (
                option_revenue - option_cost
            )
        })

    economics_df = pd.DataFrame(comparison_rows)

    st.dataframe(
        economics_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download farm economics CSV",
        data=economics_df.to_csv(index=False).encode("utf-8"),
        file_name="maize_faw_farm_economics.csv",
        mime="text/csv"
    )

    st.info(
        "The intervention options represent assumed reductions in "
        "feeding pressure. They are not guarantees of pesticide "
        "performance. Verify the effectiveness and costs of any "
        "real intervention using local agricultural guidance."
    )


# ================================================================
# 14. MODEL PARAMETERS AND CALIBRATION DATA
# ================================================================

with tab_parameters:

    st.subheader(tr("parameters"))

    parameter_rows = [
        ("K", K_BASE, "Effective carrying capacity (tonnes/ha)"),
        ("B0 default", B0_DEFAULT, "Default initial maize biomass"),
        ("P0 default", P0_DEFAULT, "Default initial FAW population"),
        ("Simulation duration", T_END, "Default duration (days)"),
        ("Tmin maize", T_MIN_MAIZE, "Lower maize thermal threshold (°C)"),
        ("Topt maize", T_OPT_MAIZE, "Maize thermal optimum (°C)"),
        ("Tmax maize", T_MAX_MAIZE, "Upper maize thermal threshold (°C)"),
        ("rmax", R_MAX, "Maximum reference maize growth rate (1/day)"),
        ("alpha25", ALPHA_25, "Reference feeding coefficient"),
        ("c_beta", C_BETA, "FAW reproduction coefficient"),
        ("kw", K_WATER, "Rainfall response constant (mm)"),
        ("W reference", W_REFERENCE, "Reference rainfall (mm)")
    ]

    parameter_df = pd.DataFrame(
        parameter_rows,
        columns=["Parameter", "Value", "Description"]
    )

    st.dataframe(
        parameter_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### FAW calibration data supplied to the model")

    calibration_df = pd.DataFrame({
        "Temperature (°C)": T_DATA,
        "Maize rate calibration values": RM_DATA,
        "FAW development duration (days)": L_DATA,
        "FAW mortality proxy (1/day)": 1.0 / L_DATA
    })

    st.dataframe(
        calibration_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Model equations")

    st.latex(
        r"\frac{dB}{dt}=r(T,W,F,M,S)B"
        r"\left(1-\frac{B}{K}\right)-\alpha(T)PB"
    )

    st.latex(
        r"\frac{dP}{dt}=\beta(T)PB-\mu(T)P"
    )

    st.markdown("### Reproduction threshold")

    st.latex(
        r"R_0(T)=\frac{\beta(T)K}{\mu(T)}"
    )

    st.markdown("### Model assumptions and limitations")

    st.markdown(
        """
        - Temperature, rainfall, fertilizer, moisture and soil
          fertility are held constant during each simulation.
        - The model is an autonomous ODE system within each scenario.
        - Maize biomass and FAW population are the two dynamic states.
        - The effective carrying capacity is retained from the
          existing application.
        - The supplied FAW development data are available at
          20°C, 25°C and 30°C; estimates outside this range involve
          extrapolation.
        - The model uses a simplified FAW thermal response and
          development-duration-based mortality proxy.
        - Fertilizer, rainfall, soil-moisture and soil-fertility
          response factors are modelling assumptions and require
          local validation.
        - The model does not yet represent crop phenology, stage-
          structured FAW populations, irrigation schedules, nutrient
          dynamics, or a separately modelled grain harvest index.
        - Results are exploratory simulations, not guaranteed
          farm-yield forecasts.
        """
    )

    st.download_button(
        "Download model parameters CSV",
        data=parameter_df.to_csv(index=False).encode("utf-8"),
        file_name="maize_faw_model_parameters.csv",
        mime="text/csv"
    )


# ================================================================
# 15. FOOTER
# ================================================================

st.divider()

st.caption(
    "Maize–FAW Mathematical Model | Trans Nzoia County, Kenya | "
    "Python, Streamlit, NumPy, SciPy, Pandas and Matplotlib"
)


# In[ ]:




