"""Pluggable declarative ExperimentRegistry for known and generic physics experiments."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..kernel.schemas import InstrumentMetadataPolicy


@dataclass(frozen=True)
class ExperimentProfile:
    """Declarative specification for an experiment workflow in SciGuard."""

    experiment_type: str
    display_name: str
    description: str
    required_columns: set[str]
    optional_columns: set[str] = field(default_factory=set)
    instrument_columns: list[str] = field(default_factory=list)
    allows_dynamic_columns: bool = False
    normalize_missing_tokens: bool = False
    default_instrument_policy: InstrumentMetadataPolicy = "strict_ledger"
    compute_guidance: str = ""
    report_guidance: str = ""

    @property
    def all_known_columns(self) -> set[str]:
        return set(self.required_columns) | set(self.optional_columns)


class ExperimentRegistry:
    """Registry mapping experiment_type identifiers to ExperimentProfile definitions."""

    def __init__(self) -> None:
        self._profiles: dict[str, ExperimentProfile] = {}

    def register(self, profile: ExperimentProfile) -> None:
        self._profiles[profile.experiment_type] = profile

    def has(self, experiment_type: str) -> bool:
        return experiment_type in self._profiles

    def get(self, experiment_type: str) -> ExperimentProfile:
        if experiment_type not in self._profiles:
            raise KeyError(
                f"Unknown experiment_type '{experiment_type}'. Registered: {sorted(self._profiles.keys())}"
            )
        return self._profiles[experiment_type]

    def list_types(self) -> list[str]:
        return list(self._profiles.keys())

    def list_profiles(self) -> list[ExperimentProfile]:
        return list(self._profiles.values())

    def to_target_schemas(self) -> dict[str, dict[str, set[str]]]:
        return {
            p.experiment_type: {
                "required": set(p.required_columns),
                "optional": set(p.optional_columns),
            }
            for p in self._profiles.values()
        }


def _build_default_registry() -> ExperimentRegistry:
    reg = ExperimentRegistry()

    reg.register(
        ExperimentProfile(
            experiment_type="pendulum_g",
            display_name="单摆测重力加速度 (pendulum_g)",
            description="Simple pendulum oscillation measurements (L, cycles_n, total_time_s) to estimate g via OLS fit of T^2 vs L.",
            required_columns={
                "record_id",
                "experiment_date",
                "device_id",
                "timer_id",
                "length",
                "length_unit",
                "cycles_n",
                "total_time_s",
            },
            optional_columns={"operator", "notes"},
            instrument_columns=["device_id", "timer_id"],
            allows_dynamic_columns=False,
            normalize_missing_tokens=False,
            default_instrument_policy="strict_ledger",
            compute_guidance="Use standard v3.0 pendulum_g computation (T^2 vs L OLS, g = 4*pi^2/slope, Grubbs alpha=0.05).",
            report_guidance="Standard pendulum_g laboratory report with V3-CL-01..06 traceability.",
        )
    )

    reg.register(
        ExperimentProfile(
            experiment_type="metal_resistance",
            display_name="金属电阻温度特性 (metal_resistance)",
            description="Single resistance thermometer R(t) linear regression to estimate temperature coefficient alpha = slope / intercept.",
            required_columns={
                "record_id",
                "experiment_date",
                "device_id",
                "therm_id",
                "temperature",
                "temp_unit",
                "resistance_ohm",
            },
            optional_columns={"operator", "notes"},
            instrument_columns=["device_id", "therm_id"],
            allows_dynamic_columns=False,
            normalize_missing_tokens=False,
            default_instrument_policy="strict_ledger",
            compute_guidance="Use standard v3.0 metal_resistance computation (R vs t_C OLS, alpha = slope/intercept, Grubbs on residuals).",
            report_guidance="Standard metal_resistance laboratory report with V3-CL-01..06 traceability.",
        )
    )

    reg.register(
        ExperimentProfile(
            experiment_type="multi_sensor_thermometry",
            display_name="多通道温度传感器标定与对比 (multi_sensor_thermometry)",
            description="Multi-channel temperature calibration table sharing temperature (t/C or K) with >=3 sensor response columns (RTD, PTC, NTC, PN junction, LM35, AD590, thermocouple, thermopile, etc.).",
            required_columns={
                "record_id",
                "experiment_date",
                "temperature",
                "temp_unit",
            },
            optional_columns={"device_id", "therm_id", "operator", "notes"},
            instrument_columns=[],
            allows_dynamic_columns=True,
            normalize_missing_tokens=True,
            default_instrument_policy="data_only_no_ledger",
            compute_guidance=(
                "For multi_sensor_thermometry:\n"
                "1. Convert temperature to Celsius (`temp_c = t - 273.15` if `temp_unit` == 'K', else `t`).\n"
                "2. Identify ALL sensor response columns in the CSV (all columns EXCEPT metadata columns: "
                "`record_id, experiment_date, temperature, temp_unit, device_id, therm_id, operator, notes`).\n"
                "3. Do NOT drop whole rows when one channel has a blank cell; for EACH channel independently filter numeric pairs `(temp_c, val)`.\n"
                "4. Always guard `if valid_n < 3:` before `linregress` (record `status='insufficient_data'`). For `valid_n >= 3`, run `scipy.stats.linregress(x, y)` to obtain `linear_slope`, `linear_intercept`, `linear_r2 = fit.rvalue ** 2`, `linear_stderr = fit.stderr`. Also check 2nd-degree polynomial R2 for nonlinear sensors (e.g., NTC/PTC) and set `recommended_model` (`'linear'` if `linear_r2 >= 0.99` else `'nonlinear_poly2'`).\n"
                "5. Pick `best_linear_channel` (highest `linear_r2` among channels with `valid_n >= 3`). Set `primary_value_raw = float(channels[best_linear_channel]['linear_r2'])`, `u_a = float(channels[best_linear_channel]['linear_stderr'])`, `u_b = 0.0` when `instrument_metadata_policy == 'data_only_no_ledger'`, compute `u_c_raw = math.sqrt(u_a**2 + u_b**2)` (guard `u_c_raw > 0` before log10 rounding per [V3-CL-05]).\n"
                "6. Save multi-channel subplot comparison chart to `/workspace/out/fit_residuals.png`.\n"
                "7. Write `/workspace/out/compute_result.json` including `experiment_type='multi_sensor_thermometry'`, `active_rule_version`, `instrument_metadata_policy`, `clean_n` (total dataset rows), `channel_count`, `best_linear_channel`, `channels` dict keyed by exact CSV column name (each containing `valid_n`, `missing_n`, `linear_slope`, `linear_intercept`, `linear_r2`, `linear_stderr`, `recommended_model`, `status`), `missing_metadata_records`, `grubbs_outliers`, `primary_value_raw`, `primary_value_rounded`, `u_a`, `u_b`, `u_c_raw`, `u_c_rounded`, `u_c_sig_figs`, `plot_file`, `clause_trace`."
            ),
            report_guidance=(
                "Include a multi-channel comparison table covering EVERY sensor column (valid_n, missing_n, linear_slope, linear_r2, recommended_model), "
                "explicitly mention the best linear channel and nonlinear sensors, reference `fit_residuals.png`, and include mandatory ledger policy disclosure if `data_only_no_ledger`."
            ),
        )
    )

    reg.register(
        ExperimentProfile(
            experiment_type="iv_characteristic",
            display_name="伏安特性曲线测量 (iv_characteristic)",
            description="Voltage vs Current characterization (I-V curve) to estimate effective differential/ohmic resistance and linearity.",
            required_columns={
                "record_id",
                "experiment_date",
                "voltage",
                "voltage_unit",
                "current",
                "current_unit",
            },
            optional_columns={"device_id", "operator", "notes"},
            instrument_columns=[],
            allows_dynamic_columns=False,
            normalize_missing_tokens=True,
            default_instrument_policy="data_only_no_ledger",
            compute_guidance=(
                "For iv_characteristic:\n"
                "1. Normalize voltage to Volts (`mV` -> `*1e-3`, `uV` -> `*1e-6`, `V` -> `*1`) and current to Amperes (`mA` -> `*1e-3`, `uA` -> `*1e-6`, `A` -> `*1`).\n"
                "2. Guard `clean_n < 3`. Run iterative Grubbs (`alpha=0.05`) on OLS residuals of `V` vs `I` (`stats.linregress(currents_A, voltages_V)`).\n"
                "3. Set `primary_value_raw = float(fit.slope)` (effective resistance in Ohm), `fit_params = {'slope_ohm': fit.slope, 'intercept_v': fit.intercept, 'r_squared': fit.rvalue**2, 'ohmic': (fit.rvalue**2) >= 0.99}`.\n"
                "4. Compute `u_a = float(fit.stderr)`, `u_b = 0.0` when `data_only_no_ledger` (else lookup `device_id`), `u_c_raw = math.sqrt(u_a**2 + u_b**2)`, round per [V3-CL-05], save `/workspace/out/fit_residuals.png` and `/workspace/out/compute_result.json`."
            ),
            report_guidance="Report effective resistance (V vs I slope), R^2 ohmic linearity judgment, `fit_residuals.png`, and policy disclosure if `data_only_no_ledger`.",
        )
    )

    reg.register(
        ExperimentProfile(
            experiment_type="mechanics_linear_fit",
            display_name="通用力学线性拟合实验 (mechanics_linear_fit)",
            description="Linear mechanics experiments (Hooke's law, Young's modulus, air-track kinematics, etc.) fitting y_value vs x_value.",
            required_columns={
                "record_id",
                "experiment_date",
                "x_value",
                "x_unit",
                "y_value",
                "y_unit",
            },
            optional_columns={"device_id", "operator", "notes"},
            instrument_columns=[],
            allows_dynamic_columns=False,
            normalize_missing_tokens=True,
            default_instrument_policy="data_only_no_ledger",
            compute_guidance=(
                "For mechanics_linear_fit:\n"
                "1. Parse numeric `x_value` and `y_value` preserving raw units (do not mutate raw CSV; note units in `fit_params`).\n"
                "2. Guard `clean_n < 3`. Run iterative Grubbs (`alpha=0.05`) on OLS residuals of `y_value` vs `x_value`.\n"
                "3. Fit `stats.linregress(xs, ys)`. Set `primary_value_raw = float(fit.slope)`, `fit_params = {'slope': fit.slope, 'intercept': fit.intercept, 'r_squared': fit.rvalue**2}`.\n"
                "4. Compute `u_a = float(fit.stderr)`, `u_b = 0.0` when `data_only_no_ledger`, round per [V3-CL-05], save `/workspace/out/fit_residuals.png` and `/workspace/out/compute_result.json`."
            ),
            report_guidance="Report linear regression slope/intercept, R^2, Type A uncertainty `fit_residuals.png`, and ledger policy disclosure.",
        )
    )

    reg.register(
        ExperimentProfile(
            experiment_type="generic_physics",
            display_name="通用物理实验兜底模式 (generic_physics)",
            description="Dynamic schema fallback mode driven by DynamicExperimentSpec (x_column, y_columns, recommended_model) for any unregistered physics experiment.",
            required_columns={
                "record_id",
                "experiment_date",
            },
            optional_columns={"operator", "notes"},
            instrument_columns=[],
            allows_dynamic_columns=True,
            normalize_missing_tokens=True,
            default_instrument_policy="data_only_no_ledger",
            compute_guidance=(
                "For generic_physics:\n"
                "1. Follow `dynamic_spec` (`x_column`, `y_columns`, `recommended_model`, `polynomial_degree`).\n"
                "2. Preserve original units without unit conversion unless specified in statistical analysis; ignore blank cells per series without dropping entire rows.\n"
                "3. For EVERY `y_col` in `y_columns`, pair valid numeric `(x, y)` points (`valid_n >= 3` guard):\n"
                "   - If `recommended_model == 'linear'`: use `scipy.stats.linregress(xs, ys)`, compute `slope`, `intercept`, `r_squared = rvalue**2`, `stderr`.\n"
                "   - If `recommended_model == 'polynomial'`: use `np.polyfit(xs, ys, deg)`, compute `r_squared` and coefficients.\n"
                "   - If `recommended_model == 'exponential'`: filter `y > 0`, fit `linregress(xs, np.log(ys))` (`a = exp(intercept)`, `b = slope`, compute `r_squared`).\n"
                "   - Always compute `mean`, `std` (ddof=1) as well.\n"
                "4. Populate `/workspace/out/compute_result.json` with:\n"
                "   `experiment_type='generic_physics'`, `mode='Generic Physics (Statistical & Integrity Audit)'`, `active_rule_version`, `instrument_metadata_policy`, "
                "`clean_n` (total rows), `rows_total`, `missing_metadata_records=[]`, `grubbs_outliers=[]`, `x_column`, `y_columns`, `recommended_model`, "
                "`series_results` (dict keyed by `y_col` with `valid_n`, `missing_n`, `model`, `slope`, `intercept`, `r_squared`, `stderr`, `params`), "
                "`primary_value_raw` (for linear model use primary y_col's `slope`; for polynomial/exp/summary use primary parameter or R2), `primary_value_rounded`, "
                "`u_a`, `u_b=0.0`, `u_c_raw`, `u_c_rounded`, `u_c_sig_figs` (per [V3-CL-05]; if `u_c_raw <= 0`, emit `u_c_raw=1e-6`, `u_c_rounded=1e-6`, `u_c_sig_figs=1`), `plot_file='/workspace/out/fit_residuals.png'`, `clause_trace`.\n"
                "5. Save 2-panel fit & residual plot (or multi-series subplots) to `/workspace/out/fit_residuals.png`."
            ),
            report_guidance=(
                "MUST prominently include the exact label `Mode: Generic Physics (Statistical & Integrity Audit)`, "
                "document the DynamicExperimentSpec contract (`x_column`, `y_columns`, unit literals, `recommended_model`), "
                "report statistical results (`slope`, `intercept`, `R^2`), reference `fit_residuals.png`, and include the no-ledger `u_B` disclosure."
            ),
        )
    )

    reg.register(
        ExperimentProfile(
            experiment_type="youngs_modulus_optical_lever",
            display_name="拉伸法测金属丝杨氏模量（光杠杆法）",
            description=(
                "多表/分节实验：包含静态几何参数（金属丝原长 L、镜尺间距 D、光杠杆臂长 b）、"
                "多次重复测量（金属丝直径 d）及加减载光杠杆标尺读数对砝码质量 m 的线性拟合斜率 k，"
                "经 SI 单位归一化与 SymPy 间接物理公式 E = 8*g*L*D / (pi * d^2 * b * k) 求解杨氏模量与偏导不确定度。"
            ),
            required_columns=set(),
            optional_columns={"record_id", "experiment_date", "instrument_id", "delta_inst"},
            instrument_columns=["instrument_id", "delta_inst"],
            allows_dynamic_columns=True,
            normalize_missing_tokens=True,
            default_instrument_policy="external_ledger",
            compute_guidance=(
                "1. Split heterogeneous parameter/repeat and wide load-unload series tables losslessly via ExperimentDatasetBundle.\n"
                "2. Fit hysteresis mean column (e.g. n_avg_mm) vs load mass_kg linearly to obtain slope k.\n"
                "3. Normalize all physical inputs (L, D, b, d, k, g) synchronously to SI units (m, m/kg, m/s^2).\n"
                "4. Evaluate E = 8*g*L*D/(pi*d^2*b*k), symbolic partial derivatives, u_c(E), and variance weights via SymPy."
            ),
            report_guidance=(
                "Present the complete SI unit normalization table, explicit physical constant disclosure (e.g. g=9.80 m/s^2), "
                "SymPy symbolic partial derivatives and variance budget contributions summing to 100%, and final scientific value."
            ),
        )
    )

    reg.register(ExperimentProfile(
        experiment_type="thin_lens", display_name="薄透镜焦距（原始坐标）",
        description="实物实像共轭位置的双轴误差拟合，保留共享透镜读数的协方差。",
        required_columns={f"{prefix}_{role}_mm" for prefix in ("x", "ua") for role in ("object", "lens", "screen")},
        optional_columns={"record_id"}, default_instrument_policy="data_only_no_ledger",
    ))
    reg.register(ExperimentProfile(
        experiment_type="damped_pendulum_g", display_name="阻尼单摆测重力加速度",
        description="小角度线性黏滞阻尼模型，使用拟合协方差和已确认的摆长。",
        required_columns=set(), allows_dynamic_columns=True, default_instrument_policy="data_only_no_ledger",
    ))
    reg.register(ExperimentProfile(
        experiment_type="liquid_expansion", display_name="液体体膨胀系数",
        description="按温区拟合表观相对体积变化并加回容器体膨胀系数。",
        required_columns=set(), allows_dynamic_columns=True, default_instrument_policy="data_only_no_ledger",
    ))
    return reg


_DEFAULT_REGISTRY = _build_default_registry()


def get_default_registry() -> ExperimentRegistry:
    """Return the process-wide default ExperimentRegistry singleton."""
    return _DEFAULT_REGISTRY
