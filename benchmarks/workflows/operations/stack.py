"""Define raster stack benchmarks."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import numpy as np

import geoutils as gu
from benchmarks.workflows.config import (
    RASTER_SIZES,
    RuntimeConfig,
    raster_size_config,
)
from benchmarks.workflows.core import (
    Case,
    Operation,
    comparison,
    execution_cases,
    parameter_config,
    reference_case,
)
from benchmarks.workflows.io import write_constant_raster
from geoutils.operators.interpolator import (
    Interpolator,
    Linear,
    Nearest,
    RasterConvolution,
)
from geoutils.operators.reducer import (
    Maximum,
    Mean,
    Median,
    Minimum,
    Mode,
    Quantile,
    Reducer,
    RootMeanSquare,
    Sum,
)

ORDER = 40

# These operators implement the same statistic or interpolation kernel as the named GDAL warp method
GDAL_OPERATOR_METHODS: dict[str, Callable[[], Interpolator | Reducer]] = {
    "nearest": Nearest,
    "bilinear": Linear,
}
OPERATOR_CALLS = {
    "nearest": "Nearest()",
    "bilinear": "Linear()",
}


#########################################
# Define setup for stackion operation
#########################################


def stack_options(case: Case, config: RuntimeConfig) -> Mapping[str, Any]:
    """Define stack options."""

    options: dict[str, Any] = {}
    if case.engine == "operator":
        assert case.method is not None
        operator = GDAL_OPERATOR_METHODS[case.method]()
        options["resampling_method"] = operator
        if isinstance(operator, Reducer):
            options["coverage"] = "fractional"
    else:
        options["resampling_method"] = case.method
    return options


def prepare_stack(runner: Any, case: Case) -> None:
    """Prepare the raster to be stacked."""

    write_constant_raster(
        runner.path("/home/mbouchet/Documents/xDem_project/geoutils/source-raster.tif"), runner.config
    )
    write_constant_raster(
        runner.path("/home/mbouchet/Documents/xDem_project/geoutils/source-raster-bis.tif"), runner.config
    )


def run_stack(runner: Any, case: Case) -> float:
    """Run stack and ensure output computes (Dask/MP)."""

    raster = runner.make_raster("/home/mbouchet/Documents/xDem_project/geoutils/source-raster.tif")
    raster_bis = runner.make_raster("/home/mbouchet/Documents/xDem_project/geoutils/source-raster-bis.tif")

    options = stack_options(case, runner.config)

    # Fix the target size so GeoUtils and GDAL references write the same pixel count
    mp_config = runner._multiproc_config() if runner.backend == "multiprocessing" else None
    output = (
        gu.raster.stack([raster.rst, raster_bis.rst], **options)
        if runner.backend == "dask"
        else gu.raster.stack([raster, raster_bis], **options, mp_config=mp_config)
    )
    return runner._compute_raster(output)


STACK = Operation(
    "stack",
    prepare_stack,
    run_stack,
    stack_options,
    ("resampling_method",),
    label="Stack",
    order=5,
    large_data_cases=tuple(
        Case(method="nearest", engine="rasterio", execution=execution) for execution in ("dask", "multiprocessing")
    ),
)
OPERATIONS = (STACK,)


#####################################
# Define benchmarks and comparisons
#####################################


CASES = execution_cases(
    "nearest",
    "rasterio",
    executions=("inmem", "dask", "multiprocessing"),
    labels={"method": "Nearest", "engine": "Rasterio/GDAL"},
)
REFERENCE = reference_case(CASES, implementation="geoutils")

OPERATOR_CASES = tuple(
    Case(
        method=method,
        engine="operator",
        execution="inmem",
        labels={
            "engine": "GeoUtils operator",
            "api_resampling": OPERATOR_CALLS[method],
        },
    )
    for method in GDAL_OPERATOR_METHODS
)
OPERATOR_REFERENCES = tuple(
    replace(
        reference_case(case, implementation="gdal"),
        variant="operator",
        labels={"engine": "GDAL CLI"},
    )
    for case in OPERATOR_CASES
)

BENCHMARKS = (
    parameter_config(
        "raster_size",
        RASTER_SIZES,
        STACK,
        (*CASES, REFERENCE),
        raster_size_config,
        parameter_label="Size of raster (pixels per side)",
        parameter_title="raster size",
    ),
)
COMPARISONS = (comparison(BENCHMARKS[0], by="execution"),)
