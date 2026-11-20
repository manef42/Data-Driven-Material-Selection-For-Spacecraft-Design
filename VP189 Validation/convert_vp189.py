"""Convert VP189_points.xlsx into the Microgravity_Database_converted.xlsx schema.

Outputs (all under ``data/``):
  VP189_converted.xlsx / .csv      full database-format copy, observed ignition and FSR kept
  VP189_ignition_input.csv         ignition labels and FSR masked (input for the classifiers)
  VP189_fsr_input.csv              Ignition = "Yes" on every row, FSR masked (input for the regressors)
  VP189_ignition_ground_truth.csv  held-out ignition labels used only for scoring
  VP189_fsr_ground_truth.csv       held-out FSR measurements (mm/s) used only for scoring
  material_properties_used.csv     thermal properties retrieved from the original database
  conversion_report.json           unit conversions, assumptions, and formula validation
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_INPUT = ROOT / "VP189_points_Manef_avec_FSR.xlsx"
DEFAULT_REFERENCE = ROOT / "Microgravity_Database_converted.xlsx"
DEFAULT_OUTPUT = HERE / "data"

CITATION = "VP189 parabolic flight campaign, DIAMONDS rig (new test data)"
DILUENT = "N2"

# VP189 material label -> material whose properties are reused from the original database.
MATERIAL_SOURCE = {
    "Cotton T-shirt material (Beefy-T)": "Beefy-T",
    "SIBAL": "SIBAL",
    "CFP40": "Whatman 44 filter paper",
}
MATERIAL_NOTES = {
    "Cotton T-shirt material (Beefy-T)": "Same fabric as the database 'Beefy-T' entry.",
    "SIBAL": "Same fabric as the database 'SIBAL' entry.",
    "CFP40": ("Not in the database; treated as cellulose filter paper (Whatman grade 40, "
              "0.21 mm) and given the database 'Whatman 44 filter paper' properties."),
}
PROPERTY_COLUMNS = (
    "fuel_density_kg_m3", "fuel_k_W_mK", "fuel_cp_J_kgK", "fuel_pyrolysis_T_K",
    "fuel_alpha_m2_s", "fuel_volumetric_heat_capacity_J_m3K",
    "core_density_kg_m3", "core_k_W_mK", "core_cp_J_kgK",
    "core_volumetric_heat_capacity_J_m3K",
)

# Gas-mixture constants that reproduce the derived columns of the original database.
GAS = {
    "R_J_molK": 8.314,
    "T_K": 293.0,
    "M_O2_kg_mol": 0.032,
    "M_N2_kg_mol": 0.028,
    "cp_O2_J_molK": 29.4,
    "cp_N2_J_molK": 29.1,
    "k_O2_W_mK": 0.0263,
    "k_N2_W_mK": 0.0259,
    "mu_Pa_s": 1.85e-5,
}

PRESSURE_HPA_TO_PA = 100.0
VELOCITY_MM_S_TO_M_S = 1e-3
NUMERIC_VP189 = ("oxygen_percent", "pressure_hpa", "velocity_mm_s", "gravity",
                 "ignition_power_w", "ignition_time_s", "fsr_mm_s")
OXYGEN_PERCENT_TO_FRACTION = 1e-2

# (banner, field) pairs of the original two-row header, in column order.
SCHEMA = [
    ("Citation", "Article (MLA)"), (None, "Authors"), (None, "DOI"),
    ("Sample", "Geometry of Sample"),
    (None, "Dimensions of sample (Wire is L m x D m; Cylinder is Core Diameter m x "
           "Outer Diameter m; Flat is L m x H m x W m; Spherical is D m)"),
    (None, "half_thickness"), (None, "characteristic_length_m"), (None, "Material of sample"),
    *[(None, column) for column in PROPERTY_COLUMNS],
    ("Flow", "Oxygen Concentration"), (None, "diluent"), (None, "gas_M"),
    (None, "gas_cp_mass"), (None, "gas_k"), (None, "gas_density_kg_m3"),
    (None, "gas_alpha_m2_s"), (None, "gas_nu_m2_s"), (None, "Reynolds"), (None, "Peclet"),
    (None, "Prandtl"), (None, "thermal_diffusion_time"), (None, "Pressure (Pa)"),
    (None, "Flow Velocity (m/s)"), (None, "Rig Name"), (None, "Internal Geometry"),
    (None, "Internal Dimensions "), (None, "Gravity"),
    ("Extra", "Facility"), (None, "Ignition Method"), (None, "Ignition Power (W)"),
    (None, "Ignition Time (s)"),
    ("Outputs", "Ignition"), (None, "Flame Length"), (None, "FSR (m/s)"), (None, "HRR"),
    (None, "Smoke/ Areosols"),
    ("Info", None),
]
FIELDS = [field if field is not None else banner for banner, field in SCHEMA]
DIMENSIONS = SCHEMA[4][1]

# VP189 header prefix (row 2 of the workbook) -> short name used in this script.
VP189_COLUMNS = {
    "Geometry of Sample": "geometry",
    "Dimensions of sample": "dimensions",
    "Material of sample": "material",
    "Oxygen Concentration": "oxygen_percent",
    "Pressure": "pressure_hpa",
    "Flow Velocity": "velocity_mm_s",
    "Rig Name": "rig",
    "Internal geometry": "internal_geometry",
    "Internal Dimensions": "internal_dimensions",
    "Gravity": "gravity",
    "Expireimental facility": "facility",
    "Ignition method": "ignition_method",
    "Ignition power": "ignition_power_w",
    "Ignition time": "ignition_time_s",
    "Ignition (Yes/No)": "ignition",
    "FSR": "fsr_mm_s",
}

_DIM = re.compile(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(mm|cm|m)\b", re.I)
_TO_M = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}


def two_significant(value: float) -> float:
    return float(f"{value:.2g}")


def gas_properties(oxygen: pd.Series, pressure_pa: pd.Series) -> pd.DataFrame:
    """Ideal-gas O2/N2 mixture properties exactly as encoded in the original database."""
    x = oxygen.astype(float)
    molar_mass = x * GAS["M_O2_kg_mol"] + (1 - x) * GAS["M_N2_kg_mol"]
    cp_mass = (x * GAS["cp_O2_J_molK"] + (1 - x) * GAS["cp_N2_J_molK"]) / molar_mass
    conductivity = x * GAS["k_O2_W_mK"] + (1 - x) * GAS["k_N2_W_mK"]
    density = pressure_pa.astype(float) * molar_mass / (GAS["R_J_molK"] * GAS["T_K"])
    alpha = conductivity / (density * cp_mass)
    nu = (GAS["mu_Pa_s"] / density).map(two_significant)
    return pd.DataFrame({
        "gas_M": molar_mass.round(6), "gas_cp_mass": cp_mass.round(6),
        "gas_k": conductivity.round(6), "gas_density_kg_m3": density.round(6),
        "gas_alpha_m2_s": alpha, "gas_nu_m2_s": nu, "Prandtl": nu / alpha,
        "_alpha": alpha, "_nu": nu,
    })


def validate_formulas(reference: pd.DataFrame) -> dict[str, object]:
    """Recompute the derived columns on comparable original rows and report agreement."""
    def number(column: str) -> pd.Series:
        return pd.to_numeric(reference[column], errors="coerce")

    oxygen, pressure = number("Oxygen Concentration"), number("Pressure (Pa)")
    velocity, length = number("Flow Velocity (m/s)"), number("characteristic_length_m")
    implied_t = pressure * number("gas_M") / (GAS["R_J_molK"] * number("gas_density_kg_m3"))
    comparable = ((reference["diluent"] == DILUENT) & implied_t.round(2).eq(GAS["T_K"])
                  & velocity.notna() & velocity.ne(0) & pressure.between(30_000, 150_000))
    gas = gas_properties(oxygen, pressure)
    predicted = {
        "gas_M": gas["gas_M"], "gas_cp_mass": gas["gas_cp_mass"], "gas_k": gas["gas_k"],
        "gas_density_kg_m3": gas["gas_density_kg_m3"], "gas_alpha_m2_s": gas["_alpha"],
        "gas_nu_m2_s": gas["_nu"], "Prandtl": gas["Prandtl"],
        "Reynolds": velocity.abs() * length / gas["_nu"],
        "Peclet": velocity.abs() * length / gas["_alpha"],
        "thermal_diffusion_time": number("half_thickness") ** 2 / number("fuel_alpha_m2_s"),
    }
    agreement = {}
    for column, values in predicted.items():
        close = np.isclose(values[comparable], number(column)[comparable], rtol=1e-4)
        agreement[column] = round(float(close.mean()), 4)
    return {
        "comparable_rows": int(comparable.sum()),
        "row_filter": ("diluent N2, implied gas temperature 293 K, nonzero flow, "
                       "pressure 30-150 kPa (the VP189 range)"),
        "fraction_matching_within_rtol_1e-4": agreement,
        "note": ("Residual mismatches come from oxygen fractions stored with extra decimals "
                 "in the original database; none of these cases occur in VP189."),
    }


def read_vp189(path: Path) -> pd.DataFrame:
    """Read the two-row-header VP189 workbook into short, typed columns."""
    raw = pd.read_excel(path, header=None)
    fields = raw.iloc[1].fillna("").astype(str).str.strip()
    columns = {}
    for prefix, name in VP189_COLUMNS.items():
        matches = [i for i, text in fields.items() if text.lower().startswith(prefix.lower())]
        if len(matches) != 1:
            raise ValueError(f"Expected one VP189 column starting with {prefix!r}, got {matches}")
        columns[name] = matches[0]
    data = raw.iloc[2:, list(columns.values())].copy()
    data.columns = list(columns)
    data.insert(0, "vp189_excel_row", data.index + 1)
    data = data.dropna(how="all", subset=list(columns)).reset_index(drop=True)
    for column in NUMERIC_VP189:
        data[column] = pd.to_numeric(data[column], errors="raise").astype(float)
    for column in data.columns.drop(["vp189_excel_row", *NUMERIC_VP189]):
        data[column] = data[column].map(lambda v: re.sub(r"\s+", " ", str(v)).strip()
                                        if pd.notna(v) else np.nan)
    return data


def dimensions_m(text: str) -> list[float]:
    values = [float(number) * _TO_M[unit.lower()] for number, unit in _DIM.findall(text)]
    if len(values) != 3:
        raise ValueError(f"Expected L x W x H dimensions for a flat sample, got {text!r}")
    return values


def format_dimensions(values: list[float]) -> str:
    return " x ".join(f"{value:g} m" for value in values)


def material_properties(reference: pd.DataFrame, materials: list[str]) -> pd.DataFrame:
    """Retrieve each VP189 material's properties from its source rows in the original DB."""
    rows = []
    for material in materials:
        if material not in MATERIAL_SOURCE:
            raise ValueError(f"No property source configured for VP189 material {material!r}")
        source = MATERIAL_SOURCE[material]
        matched = reference[reference["Material of sample"].astype(str).str.strip() == source]
        if matched.empty:
            raise ValueError(f"Source material {source!r} not found in the reference database")
        row = {"vp189_material": material, "database_source_material": source,
               "database_rows_used": len(matched)}
        consistent = True
        for column in PROPERTY_COLUMNS:
            values = pd.to_numeric(matched[column], errors="coerce").dropna()
            row[column] = float(values.mode().iloc[0])
            consistent &= values.nunique() == 1
        row["values_unanimous_across_source_rows"] = bool(consistent)
        row["source_papers"] = " | ".join(sorted(
            matched["Article (MLA)"].astype(str).str.slice(0, 60).unique()))
        row["note"] = MATERIAL_NOTES[material]
        expected_alpha = row["fuel_k_W_mK"] / (row["fuel_density_kg_m3"] * row["fuel_cp_J_kgK"])
        if not np.isclose(row["fuel_alpha_m2_s"], expected_alpha, rtol=1e-4):
            raise ValueError(f"Inconsistent fuel diffusivity retrieved for {source!r}")
        rows.append(row)
    return pd.DataFrame(rows)


def normalize_ignition(value: object) -> object:
    text = str(value).strip().lower() if pd.notna(value) else ""
    return {"yes": "Yes", "no": "No"}.get(text, np.nan)


def convert(vp: pd.DataFrame, properties: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=vp.index, columns=FIELDS, dtype=object)
    dims = vp["dimensions"].map(dimensions_m)
    oxygen = vp["oxygen_percent"] * OXYGEN_PERCENT_TO_FRACTION
    pressure = vp["pressure_hpa"] * PRESSURE_HPA_TO_PA
    velocity = vp["velocity_mm_s"] * VELOCITY_MM_S_TO_M_S
    half_thickness = dims.map(lambda d: d[2] / 2)
    length = dims.map(lambda d: d[0])
    gas = gas_properties(oxygen, pressure)
    props = properties.set_index("vp189_material").loc[vp["material"]].reset_index(drop=True)

    out["Article (MLA)"] = CITATION
    out["Geometry of Sample"] = vp["geometry"].str.capitalize()
    out[DIMENSIONS] = dims.map(format_dimensions)
    out["half_thickness"] = half_thickness
    out["characteristic_length_m"] = length
    out["Material of sample"] = vp["material"]
    for column in PROPERTY_COLUMNS:
        out[column] = props[column].to_numpy()
    out["Oxygen Concentration"] = oxygen.round(6)
    out["diluent"] = DILUENT
    for column in ("gas_M", "gas_cp_mass", "gas_k", "gas_density_kg_m3", "gas_alpha_m2_s",
                   "gas_nu_m2_s", "Prandtl"):
        out[column] = gas[column]
    out["Reynolds"] = velocity.abs() * length / gas["_nu"]
    out["Peclet"] = velocity.abs() * length / gas["_alpha"]
    out["thermal_diffusion_time"] = half_thickness ** 2 / out["fuel_alpha_m2_s"].astype(float)
    out["Pressure (Pa)"] = pressure
    out["Flow Velocity (m/s)"] = velocity.round(6)
    out["Rig Name"] = vp["rig"]
    out["Internal Geometry"] = vp["internal_geometry"]
    out["Internal Dimensions "] = vp["internal_dimensions"]
    out["Gravity"] = vp["gravity"]
    out["Facility"] = vp["facility"]
    out["Ignition Method"] = vp["ignition_method"]
    out["Ignition Power (W)"] = vp["ignition_power_w"]
    out["Ignition Time (s)"] = vp["ignition_time_s"]
    out["Ignition"] = vp["ignition"].map(normalize_ignition)
    out["FSR (m/s)"] = (vp["fsr_mm_s"] * VELOCITY_MM_S_TO_M_S).round(8)
    return out


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    banner = [banner or "" for banner, _ in SCHEMA]
    header = [field if field is not None else banner for banner, field in SCHEMA]
    body = pd.DataFrame([banner, header], columns=FIELDS)
    pd.concat([body, frame], ignore_index=True).to_csv(path, index=False, header=False,
                                                        encoding="utf-8")


def write_xlsx(frame: pd.DataFrame, path: Path) -> None:
    banner = [banner for banner, _ in SCHEMA]
    header = [field for _, field in SCHEMA]
    body = pd.DataFrame([banner, header], columns=FIELDS)
    pd.concat([body, frame], ignore_index=True).to_excel(path, index=False, header=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    reference = pd.read_excel(args.reference, header=1)
    if list(reference.columns[:len(FIELDS) - 1]) != FIELDS[:-1]:
        raise ValueError("Reference database header does not match the expected schema")
    vp = read_vp189(args.input)
    if not vp["pressure_hpa"].between(100, 2000).all():
        raise ValueError("VP189 pressures fall outside the plausible hPa range")
    if not vp["geometry"].str.lower().eq("flat").all():
        raise ValueError("Only flat VP189 samples are supported by the dimension parser")

    properties = material_properties(reference, sorted(vp["material"].unique()))
    converted = convert(vp, properties)
    numeric = [field for field in FIELDS if field not in {
        "Article (MLA)", "Authors", "DOI", "Geometry of Sample", DIMENSIONS,
        "Material of sample", "diluent", "Rig Name", "Internal Geometry",
        "Internal Dimensions ", "Facility", "Ignition Method", "Ignition", "Flame Length",
        "FSR (m/s)", "HRR", "Smoke/ Areosols", "Info"}]
    converted[numeric] = converted[numeric].apply(pd.to_numeric, errors="raise")
    if converted[numeric].isna().any().any():
        missing = converted[numeric].columns[converted[numeric].isna().any()].tolist()
        raise ValueError(f"Converted numeric columns contain missing values: {missing}")

    write_xlsx(converted, args.output_dir / "VP189_converted.xlsx")
    write_csv(converted, args.output_dir / "VP189_converted.csv")
    write_csv(converted.assign(**{"Ignition": np.nan, "FSR (m/s)": np.nan}),
              args.output_dir / "VP189_ignition_input.csv")
    write_csv(converted.assign(**{"Ignition": "Yes", "FSR (m/s)": np.nan}),
              args.output_dir / "VP189_fsr_input.csv")

    truth = pd.DataFrame({
        "source_row_number": vp["vp189_excel_row"],
        "material": vp["material"],
        "ignition_raw": vp["ignition"],
        "ignition_observed": converted["Ignition"],
        "ignition_binary": converted["Ignition"].map({"Yes": 1, "No": 0}),
    })
    truth.to_csv(args.output_dir / "VP189_ignition_ground_truth.csv", index=False)
    fsr_truth = pd.DataFrame({
        "source_row_number": vp["vp189_excel_row"],
        "material": vp["material"],
        "ignition_observed": converted["Ignition"],
        "fsr_observed_mm_s": vp["fsr_mm_s"],
    })
    fsr_truth.to_csv(args.output_dir / "VP189_fsr_ground_truth.csv", index=False)
    measured = fsr_truth.dropna(subset=["fsr_observed_mm_s"])
    properties.to_csv(args.output_dir / "material_properties_used.csv", index=False)

    conditions = ["Material of sample", "Oxygen Concentration", "Pressure (Pa)",
                  "Flow Velocity (m/s)", "Gravity"]
    unlabelled = truth.loc[truth["ignition_binary"].isna(),
                           ["source_row_number", "ignition_raw"]]
    report = {
        "input": str(args.input.resolve()),
        "reference_database": str(args.reference.resolve()),
        "rows_converted": int(len(converted)),
        "rows_by_material": {k: int(v) for k, v in
                             converted["Material of sample"].value_counts().items()},
        "ignition_label_counts": {("unlabelled" if pd.isna(k) else k): int(v) for k, v in
                                  truth["ignition_observed"].value_counts(dropna=False).items()},
        "unlabelled_rows": [{"source_row_number": int(r.source_row_number),
                             "raw_value": None if pd.isna(r.ignition_raw) else r.ignition_raw}
                            for r in unlabelled.itertuples()],
        "repeated_condition_rows": int(converted.duplicated(subset=conditions).sum()),
        "fsr_measured_rows": int(len(measured)),
        "fsr_measured_rows_by_ignition": {k: int(v) for k, v in measured["ignition_observed"]
                                          .fillna("unlabelled").value_counts().items()},
        "fsr_negative_values": [{"source_row_number": int(r.source_row_number),
                                 "fsr_mm_s": float(r.fsr_observed_mm_s)}
                                for r in measured[measured["fsr_observed_mm_s"] < 0].itertuples()],
        "unit_conversions": {
            "Oxygen Concentration": "percent -> mole fraction (x 0.01)",
            "Pressure": "hPa (mbar) -> Pa (x 100)",
            "Flow Velocity": "mm/s -> m/s (x 0.001); sign kept (+ coflow, - counterflow)",
            "Dimensions": "mm -> m; written as 'L m x W m x H m'",
            "half_thickness": "sample thickness / 2",
            "characteristic_length_m": "sample length (first dimension)",
            "FSR": "mm/s -> m/s (x 0.001)",
        },
        "derived_columns": {
            "gas_M": "x*M_O2 + (1-x)*M_N2",
            "gas_cp_mass": "(x*cp_O2 + (1-x)*cp_N2) / gas_M  (molar cp)",
            "gas_k": "x*k_O2 + (1-x)*k_N2",
            "gas_density_kg_m3": "P*gas_M / (R*T)",
            "gas_alpha_m2_s": "gas_k / (gas_density*gas_cp_mass)",
            "gas_nu_m2_s": "mu / gas_density, rounded to 2 significant figures",
            "Reynolds": "|U| * characteristic_length / gas_nu",
            "Peclet": "|U| * characteristic_length / gas_alpha",
            "Prandtl": "gas_nu / gas_alpha",
            "thermal_diffusion_time": "half_thickness^2 / fuel_alpha",
        },
        "gas_constants": GAS,
        "assumptions": {
            "diluent": f"{DILUENT} for every row (confirmed by user)",
            "gas_temperature_K": GAS["T_K"],
            "CFP40": MATERIAL_NOTES["CFP40"] + " (confirmed by user)",
            "core_properties": "equal to fuel properties (homogeneous samples, as in the database)",
            "citation": CITATION,
            "fsr_input_ignition": "Ignition set to 'Yes' on every row: the FSR champions were "
                                  "trained only on ignited rows (confirmed by user)",
            "ignition_input": "Ignition column blanked; labels kept only in the ground-truth file",
            "fsr_masking": "FSR blanked in both model inputs; measurements kept only in "
                           "VP189_fsr_ground_truth.csv",
            "unlabelled_rows": "'Not available' and blank outcomes are predicted but not scored",
        },
        "formula_validation_against_original_database": validate_formulas(reference),
    }
    (args.output_dir / "conversion_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"rows": len(converted), "output_dir": str(args.output_dir.resolve()),
                      "labels": report["ignition_label_counts"]}, indent=2))


if __name__ == "__main__":
    main()
