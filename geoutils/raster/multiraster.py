# Copyright (c) 2026 GeoUtils developers
#
# This file is part of the GeoUtils project:
# https://github.com/glaciohack/geoutils
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Multiple rasters tools."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import rasterio as rio
import rasterio.warp
from packaging.version import Version

from geoutils._misc import deprecate
from geoutils._typing import NDArrayNum
from geoutils.exceptions import _warn
from geoutils.multiproc.mparray import MultiprocConfig
from geoutils.projtools import _get_bounds_projected, align_bounds, merge_bounds
from geoutils.raster.raster import Raster, RasterType, _default_nodata


def load_multiple_rasters(
    raster_paths: list[str], crop: bool = True, ref_grid: int | None = None, **kwargs: Any
) -> list[Raster]:
    """
    Function to load multiple rasters at once in a memory efficient way.
    First load metadata only.
    Optionally, crop all rasters to their intersection (default).
    Optionally, reproject all rasters to the grid of one raster set as reference (after optional crop).
    Otherwise, simply load the full rasters.

    :param raster_paths: List of paths to the rasters to be loaded.
    :param crop: If set to True, will only load rasters in the area they intersect.
    :param ref_grid: If set to an integer value, the raster with that index will be considered as the reference
        and all other rasters will be reprojected on the same grid (after optional crop).
    :param kwargs: Optional arguments to be passed to Raster.reproject, e.g. the resampling method.

    :returns: List of loaded Raster instances.
    """
    # If ref_grid is provided, need to reproject
    if isinstance(ref_grid, int):
        reproject = True
    # if no ref_grid provided, still need a reference CRS, use first by default
    elif ref_grid is None:
        ref_grid = 0
        reproject = False
    else:
        raise ValueError("`ref_grid` must be None or an integer")

    # Need to define a reference CRS for calculating intersection
    ref_crs = Raster(raster_paths[ref_grid], load_data=False).crs

    # First load all rasters metadata
    output_rst = []
    bounds = []
    for path in raster_paths:
        # Initialize raster
        rst = Raster(path, load_data=False)
        output_rst.append(rst)

        # Get bound in reference CRS
        bound = rst.get_bbox_projected(ref_crs)
        bounds.append(bound)

    # Second get the intersection of all raster bounds
    intersection = merge_bounds(bounds, merging_algorithm="intersection")

    # Optionally, crop the rasters
    if crop:
        # Check that intersection is not void (changed to NaN instead of empty tuple end 2022)
        if intersection == () or all(np.isnan(i) for i in intersection):
            _warn("Intersection is void, returning unloaded rasters.")
            return output_rst

        for i, rst in enumerate(output_rst):
            # Project the intersection edges using the configured densification
            new_bounds = _get_bounds_projected(rio.coords.BoundingBox(*intersection), in_crs=ref_crs, out_crs=rst.crs)
            # Ensure bounds align with the original ones, to avoid resampling at this stage
            new_bounds = align_bounds(rst.transform, new_bounds)
            output_rst[i] = output_rst[i].crop(new_bounds)

    # Optionally, reproject all rasters to the reference grid
    if reproject:
        ref_rst = output_rst[ref_grid]

        # Set output bounds - intersection if crop is True, otherwise use that of ref_grid
        if crop:
            # make sure new bounds align with reference's bounds (to avoid resampling ref)
            new_bounds = intersection
            new_bounds = align_bounds(ref_rst.transform, intersection)
            new_bounds = {"left": new_bounds[0], "bottom": new_bounds[1], "right": new_bounds[2], "top": new_bounds[3]}
        else:
            new_bounds = ref_rst.bbox

        # Reproject all rasters
        for index, rst in enumerate(output_rst):
            out_rst = rst.reproject(crs=ref_rst.crs, bounds=new_bounds, res=ref_rst.res, silent=True, **kwargs)
            if not out_rst.is_loaded:
                out_rst.load()
            output_rst[index] = out_rst

    # Load any output that remains deferred after metadata-only opening or cropping
    for rst in output_rst:
        if not rst.is_loaded:
            rst.load()

    return output_rst


def stack(
    rasters: list[RasterType],
    reference: int | RasterType = 0,
    resampling_method: str | rio.enums.Resampling = None,
    use_ref_bounds: bool = False,
    mp_config: MultiprocConfig | None = None,
) -> Raster:
    """
    Stack a list of rasters on their maximum extent into a multi-band raster.

    All input rasters are reprojected and resampled to a common grid defined by the reference raster.

    The input rasters can have any transform or CRS, and will be reprojected to the reference raster's CRS
    and resolution.
    The output multi-band raster has an extent that is the union of all raster extents, except if `use_ref_bounds` is
    used, and number of bands equals the sum of the bands from this raster and all additional rasters.

    Note that all rasters will be loaded once in memory. The data is only loaded for
    reprojection then deleted to optimize memory usage.

    :param rasters: List of rasters to be stacked.
    :param reference: Index of reference raster in the list or separate reference raster.
        Defaults to the first raster in the list.
    :param resampling_method: Resampling method for reprojection. Defaults to "linear". Can be configured
        globally with geoutils.config["raster_resampling_method"].
    :param use_ref_bounds: If True, will use reference bounds, otherwise will use maximum bounds of all rasters.

    :returns: The merged raster with same CRS and resolution (and optionally bounds) as the reference.
    """
    import dask.array as da
    import xarray as xr

    # Select reference raster
    if isinstance(reference, int):
        reference_raster = rasters[reference]
    elif isinstance(reference, Raster):
        reference_raster = reference
    else:
        raise ValueError("reference should be either an integer or geoutils.Raster object")

    """
    mp_backend = mp_config is not None
    # The check below can only run on Xarray
    dask_backend = da is not None and reference_raster._chunks is not None

    if mp_backend and dask_backend:
        raise ValueError(
            "Cannot use Multiprocessing and Dask simultaneously. To use Dask, remove mp_config parameter "
            "from reproject(). To use Multiprocessing, open the file without chunks."
        )
    """
    # Set output bounds
    if use_ref_bounds:
        dst_bounds = reference_raster.bbox
    else:
        dst_bounds = merge_bounds(
            [raster.get_bbox_projected(out_crs=reference_raster.crs) for raster in rasters],
            resolution=reference_raster.res[0],
            return_rio_bbox=True,
        )

    # lazy = da is not None and any(isinstance(r.data, da.Array) for r in rasters)

    from geoutils.raster.transformation import _check_reproj_nodata_dtype

    dtype, src_nodata, nodata = _check_reproj_nodata_dtype(
        source_raster=reference_raster, nodata=None, dtype=None, force_source_nodata=None
    )

    from contextlib import ExitStack

    with ExitStack() as temporary_files:
        # Make a data list and add all the reprojected rasters into it.
        data: list[NDArrayNum] = []
        # from contextlib import ExitStack, contextmanager

        # total_bands = sum(r.count for r in rasters)
        for raster in rasters:
            print("+1")
            reproj_mp_config = temporary_files.enter_context(mp_config.temporary()) if mp_config is not None else None

            # Reproject to reference grid
            # Omit an unset reference nodata so unchanged grids can be copied below
            reprojected_raster = raster.reproject(
                bounds=dst_bounds,
                res=reference_raster.res,
                crs=reference_raster.crs,
                dtype=reference_raster.data.dtype,
                nodata=reference_raster.nodata,
                resampling=resampling_method,
                silent=True,
                mp_config=reproj_mp_config,
            )

            if da is not None and isinstance(reprojected_raster.data, da.Array):
                reprojected_raster = reprojected_raster.fillna(nodata)

                if reprojected_raster.rst.count == 1:
                    reprojected_raster = reprojected_raster.expand_dims(dim={"band": [1]})
                data.append(reprojected_raster)
            else:
                nb_band = (
                    reprojected_raster.rst.count
                    if isinstance(reprojected_raster, xr.DataArray)
                    else reprojected_raster.count
                )
                if nb_band == 1:
                    data.append(reprojected_raster.data[:])
                else:
                    for b in range(nb_band):
                        data.append(reprojected_raster.data[b, :])
        if da is not None and isinstance(reference_raster.data, da.Array):
            res = xr.concat(data, dim="band")
            res.encoding = data[0].encoding.copy()
            res.rst.set_nodata(reference_raster.nodata)
            return res
        else:
            # Convert to masked array
            data = np.ma.asarray(data)
            if reference_raster.nodata is not None:
                nodata = reference_raster.nodata
            else:
                nodata = _default_nodata(data.dtype)
            data[np.isnan(data)] = nodata  # type: ignore
    print("ici", data)
    # Save as Raster - needed as some child classes may not accept multiple bands
    r = Raster.from_array(
        data=data,
        transform=rio.transform.from_bounds(*dst_bounds, width=data[0].shape[1], height=data[0].shape[0]),
        crs=reference_raster.crs,
        nodata=nodata,
    )
    print(type(r))
    return r


@deprecate(
    removal_version=Version("1.0.0"),
    details="Use gu.raster.stack() instead.",
)  # type: ignore
def stack_rasters(
    rasters: list[Raster],
    reference: int | Raster = 0,
    resampling_method: str | rio.enums.Resampling = None,
    use_ref_bounds: bool = False,
    mp_config: MultiprocConfig | None = None,
) -> Raster:
    return stack(rasters, reference, resampling_method, use_ref_bounds, mp_config)


def merge_rasters(
    rasters: list[Raster],
    reference: int | Raster = 0,
    merge_algorithm: Callable | list[Callable] = np.nanmean,  # type: ignore
    resampling_method: str | rio.enums.Resampling = None,
    use_ref_bounds: bool = False,
    mp_config: MultiprocConfig | None = None,
) -> Raster:
    """
    Spatially merge a list of rasters into one larger raster of their maximum extent.

    The input rasters can have any transform or CRS, and will be reprojected to the
    reference raster's CRS and resolution.
    The output merged raster has an extent that is the union of all raster extents,
    except if `use_ref_bounds` is used.

    Note that all rasters will be loaded once in memory. The data is only loaded for
    reprojection then deleted to optimize memory usage.

    :param rasters: List of rasters to be merged.
    :param reference: Index of reference raster in the list or separate reference raster.
        Defaults to the first raster in the list.
    :param merge_algorithm: Reductor function (or list of functions) to merge the rasters with. Defaults to the mean.
        If several algorithms are provided, each result is returned as a separate band.
    :param resampling_method: Resampling method for reprojection. Defaults to "linear". Can be configured
        globally with geoutils.config["raster_resampling_method"].
    :param use_ref_bounds: If True, will use reference bounds, otherwise will use maximum bounds of all rasters.

    :returns: The merged raster with same CRS and resolution (and optionally bounds) as the reference.
    """
    print("# merge rasters")

    # Make sure merge_algorithm is a list
    if not isinstance(merge_algorithm, (list, tuple)):
        merge_algorithm = [
            merge_algorithm,
        ]

    # Try to run the merge_algorithm with an arbitrary list. Raise an error if the algorithm is incompatible.
    for algo in merge_algorithm:
        try:
            algo([1, 2])
        except TypeError as exception:
            raise TypeError(f"merge_algorithm must be able to take a list as its first argument.\n\n{exception}")

    # Select reference raster
    if isinstance(reference, int):
        reference_raster = rasters[reference]
    elif isinstance(reference, Raster):
        reference_raster = reference
    else:
        raise ValueError("reference should be either an integer or geoutils.Raster object")

    # Reproject and stack all rasters
    raster_stack = stack(
        rasters,
        reference=reference,
        resampling_method=resampling_method,
        use_ref_bounds=use_ref_bounds,
        mp_config=mp_config,
    )
    import dask.array as da

    # Try to use the keyword axis=0 for the merging algorithm (if it's a numpy ufunc).
    merged_data = []
    is_dask = isinstance(raster_stack.data, da.Array)

    for algo in merge_algorithm:
        if is_dask:
            out = da.map_blocks(
                lambda x, algo=algo: algo(x, axis=0),
                raster_stack.data,
                drop_axis=0,
                dtype=raster_stack.dtype,
            )

            merged_data.append(out)
        else:
            try:
                merged_data.append(algo(raster_stack.data, axis=0))
                # If that doesn't work, use the slower np.apply_along_axis approach.
            except TypeError as exception:
                if not (
                    "'axis' is an invalid keyword" in str(exception)
                    or "got an unexpected keyword argument 'axis'" in str(exception)
                ):
                    raise exception

                merged_data.append(np.apply_along_axis(algo, axis=0, arr=raster_stack.data))
    if is_dask:
        if reference_raster.nodata is not None:
            nodata = reference_raster.nodata
        else:
            nodata = _default_nodata(merged_data.dtype)

        from geoutils.raster.xr_accessor import DataArrayRasterAccessor

        merged_raster = DataArrayRasterAccessor.from_array(
            data=np.reshape(merged_data, (len(merged_data),) + merged_data[0].shape),
            transform=raster_stack.rst.transform,
            crs=raster_stack.rst.crs,
            nodata=nodata,
        )

    else:
        # Convert to masked array, and set all Nans to nodata
        merged_data = np.ma.asarray(merged_data)
        if reference_raster.nodata is not None:
            nodata = reference_raster.nodata
        else:
            nodata = _default_nodata(merged_data.dtype)
        merged_data[np.isnan(merged_data)] = nodata

        # Save as Raster
        merged_raster = reference_raster.from_array(
            data=np.reshape(merged_data, (len(merged_data),) + merged_data[0].shape),
            transform=rio.transform.from_bounds(
                *raster_stack.bbox, width=merged_data[0].shape[1], height=merged_data[0].shape[0]
            ),
            crs=reference_raster.crs,
            nodata=nodata,
        )
    return merged_raster
