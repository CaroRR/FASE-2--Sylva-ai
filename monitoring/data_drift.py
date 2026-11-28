#!/usr/bin/env python3
"""
Comparación exploratoria de Data Drift para Sylva AI.

Compara las distribuciones de brillo, contraste y nitidez entre un conjunto
de referencia forestal y un conjunto actual (por ejemplo, un video urbano)
mediante la prueba de dos muestras Kolmogorov-Smirnov (KS).

También resume las resoluciones observadas en ambos conjuntos.

Importante:
- Un resultado significativo indica diferencias en las distribuciones de las
  características analizadas; no demuestra por sí solo degradación del modelo.
- Los cuadros consecutivos de un mismo video pueden estar correlacionados.
  Por tanto, esta primera comparación debe interpretarse como exploratoria.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp


PROJECT_DIR = Path(__file__).resolve().parent.parent

DEFAULT_REFERENCE = (
    PROJECT_DIR
    / "mlruns/1/338b72a9243040c5a325996b4c054f44/artifacts/reports/"
    "RECUPERACION-ERRORES-RB002_frames.csv"
)
DEFAULT_CURRENT = (
    PROJECT_DIR
    / "mlruns/1/807faf4c32054fc29f2f01680e3cef33/artifacts/reports/"
    "DATA-DRIFT-CIUDAD_frames.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_DIR / "monitoring_data/reports/data_drift_comparison.csv"
)

NUMERIC_FEATURES = [
    "brightness_mean",
    "contrast_std",
    "sharpness_laplacian_var",
]
RESOLUTION_FEATURES = ["width", "height"]


def load_dataset(path: Path, dataset_name: str) -> pd.DataFrame:
    """Carga el CSV y valida que contenga las variables requeridas."""
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo {dataset_name}: {path}")

    df = pd.read_csv(path)
    required_columns = NUMERIC_FEATURES + RESOLUTION_FEATURES
    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"Al CSV {dataset_name} le faltan las columnas: {', '.join(missing)}"
        )

    return df


def compare_numeric_features(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    alpha: float,
) -> list[dict]:
    """Aplica KS de dos muestras a las variables numéricas continuas."""
    results = []

    for feature in NUMERIC_FEATURES:
        reference_values = pd.to_numeric(
            reference[feature], errors="coerce"
        ).dropna()
        current_values = pd.to_numeric(
            current[feature], errors="coerce"
        ).dropna()

        if reference_values.empty or current_values.empty:
            raise ValueError(
                f"No hay suficientes valores válidos para comparar {feature}."
            )

        test = ks_2samp(
            reference_values,
            current_values,
            alternative="two-sided",
            method="auto",
        )

        results.append(
            {
                "variable": feature,
                "method": "Kolmogorov-Smirnov (2 muestras)",
                "n_reference": len(reference_values),
                "n_current": len(current_values),
                "mean_reference": reference_values.mean(),
                "mean_current": current_values.mean(),
                "ks_statistic": test.statistic,
                "p_value": test.pvalue,
                "alpha": alpha,
                "significant_difference": bool(test.pvalue < alpha),
                "interpretation": (
                    "Diferencia estadísticamente significativa"
                    if test.pvalue < alpha
                    else "Sin evidencia suficiente de diferencia"
                ),
            }
        )

    return results


def summarize_resolutions(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> list[dict]:
    """Resume las combinaciones de ancho y alto; no aplica KS a resolución."""
    results = []

    for dataset_name, dataset in (
        ("referencia_forestal", reference),
        ("conjunto_actual", current),
    ):
        counts = (
            dataset.groupby(RESOLUTION_FEATURES, dropna=False)
            .size()
            .reset_index(name="frames")
        )

        for _, row in counts.iterrows():
            results.append(
                {
                    "dataset": dataset_name,
                    "width": row["width"],
                    "height": row["height"],
                    "frames": int(row["frames"]),
                    "proportion": float(row["frames"] / len(dataset)),
                }
            )

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Comparación exploratoria de Data Drift para Sylva AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE,
        help="CSV de referencia forestal.",
    )
    parser.add_argument(
        "--current",
        type=Path,
        default=DEFAULT_CURRENT,
        help="CSV del conjunto actual que se desea comparar.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Ruta del CSV donde se guardarán los resultados.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Nivel de significancia estadística (por defecto: 0.05).",
    )
    args = parser.parse_args()

    if not 0 < args.alpha < 1:
        parser.error("--alpha debe ser un valor entre 0 y 1.")

    try:
        reference = load_dataset(args.reference, "de referencia")
        current = load_dataset(args.current, "actual")

        print("\nCOMPARACIÓN EXPLORATORIA DE DATA DRIFT — SYLVA AI")
        print("=" * 78)
        print(f"Referencia: {args.reference}")
        print(f"Conjunto actual: {args.current}")
        print(f"Cuadros de referencia: {len(reference)}")
        print(f"Cuadros actuales: {len(current)}")
        print(f"Nivel de significancia: {args.alpha}\n")

        results = compare_numeric_features(reference, current, args.alpha)
        results_df = pd.DataFrame(results)

        display_columns = [
            "variable",
            "n_reference",
            "n_current",
            "mean_reference",
            "mean_current",
            "ks_statistic",
            "p_value",
            "interpretation",
        ]
        print(results_df[display_columns].to_string(index=False, float_format="%.6f"))

        print("\nRESOLUCIONES OBSERVADAS")
        print("-" * 78)
        resolution_results = summarize_resolutions(reference, current)
        resolution_df = pd.DataFrame(resolution_results)
        print(resolution_df.to_string(index=False))

        args.output.parent.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(args.output, index=False)

        print(f"\nReporte estadístico guardado en: {args.output}")
        print(
            "\nNOTA: un p-value inferior a alpha indica evidencia de una "
            "diferencia entre distribuciones; no demuestra por sí solo "
            "degradación del modelo."
        )
        print(
            "La prueba es exploratoria: los cuadros consecutivos de un video "
            "pueden no ser observaciones independientes."
        )
        return 0

    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
