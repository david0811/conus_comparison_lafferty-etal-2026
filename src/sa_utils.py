import os
from glob import glob

import numpy as np
import xarray as xr
from fastnanquantile import xrcompat

from utils import roar_data_path as project_data_path


def read_loca(
    metric_id,
    grid,
    regrid_method,
    proj_slice,
    hist_slice,
    stationary,
    stat_name,
    fit_method,
    bootstrap,
    cols_to_keep,
    analysis_type,
    rel=False,
    n_boot_proj=100,
    n_boot_hist=1,
    _preprocess_func=lambda x: x,
):
    """
    Reads the LOCA GEV/trend data for a given metric.
    """
    # Get grid info
    if grid == "LOCA2":
        loca_grid_str = "original_grid"
        loca_regrid_str = ""
    elif grid == "GARD-LENS":
        loca_grid_str = "gard_grid"
        loca_regrid_str = f"_{regrid_method}"
    elif grid == "STAR-ESDM":
        loca_grid_str = "star_grid"
        loca_regrid_str = f"_{regrid_method}"

    # Get file info
    if stationary:
        boot_name = (
            f"nbootproj{n_boot_proj}_nboothist{n_boot_hist}" if bootstrap else "main"
        )
    else:
        boot_name = f"nboot{n_boot_proj}" if bootstrap else "main"
    if analysis_type == "extreme_value":
        if stationary and bootstrap:
            file_info = f"{proj_slice}_{hist_slice}_{stat_name}_{fit_method}_{boot_name}{loca_regrid_str}"
        else:
            file_info = (
                f"{proj_slice}_{stat_name}_{fit_method}_{boot_name}{loca_regrid_str}"
            )
    elif analysis_type == "trends":
        file_info = f"{proj_slice}_{boot_name}*{loca_regrid_str}"
    elif analysis_type == "averages":
        hist_name = f"_{hist_slice}" if hist_slice is not None else ""
        file_info = f"{proj_slice}{hist_name}{loca_regrid_str}"

    # Read all
    loca_ssp245_files = glob(
        f"{project_data_path}/{analysis_type}/{loca_grid_str}/{metric_id}/LOCA2_*_ssp245_{file_info}.nc"
    )
    loca_ssp370_files = glob(
        f"{project_data_path}/{analysis_type}/{loca_grid_str}/{metric_id}/LOCA2_*_ssp370_{file_info}.nc"
    )
    loca_ssp585_files = glob(
        f"{project_data_path}/{analysis_type}/{loca_grid_str}/{metric_id}/LOCA2_*_ssp585_{file_info}.nc"
    )

    ds_loca = xr.concat(
        [
            xr.combine_by_coords(
                [
                    _preprocess_func(xr.open_dataset(file)[cols_to_keep])
                    for file in loca_ssp245_files
                ]
            ),
            xr.combine_by_coords(
                [
                    _preprocess_func(xr.open_dataset(file)[cols_to_keep])
                    for file in loca_ssp370_files
                ]
            ),
            xr.combine_by_coords(
                [
                    _preprocess_func(xr.open_dataset(file)[cols_to_keep])
                    for file in loca_ssp585_files
                ]
            ),
        ],
        dim="ssp",
    )

    # Historical for EVA
    if analysis_type == "extreme_value":
        if hist_slice is not None:
            if not bootstrap:
                file_info = f"{hist_slice}_{stat_name}_{fit_method}_{boot_name}{loca_regrid_str}"
                loca_hist_files = glob(
                    f"{project_data_path}/{analysis_type}/{loca_grid_str}/{metric_id}/LOCA2_*_{file_info}.nc"
                )
                ds_loca_hist = xr.combine_by_coords(
                    [
                        _preprocess_func(xr.open_dataset(file)[cols_to_keep])
                        for file in loca_hist_files
                        if "obs" not in file
                    ]
                )
                ds_loca = xr.concat([ds_loca, ds_loca_hist], dim="ssp")
    else:
        # Normalize to relative change if desired, using historical average
        if rel:
            file_info = f"1950-2014{loca_regrid_str}"
            # Read all
            loca_ssp245_files = glob(
                f"{project_data_path}/averages/{loca_grid_str}/{metric_id}/LOCA2_*_ssp245_{file_info}.nc"
            )
            loca_ssp370_files = glob(
                f"{project_data_path}/averages/{loca_grid_str}/{metric_id}/LOCA2_*_ssp370_{file_info}.nc"
            )
            loca_ssp585_files = glob(
                f"{project_data_path}/averages/{loca_grid_str}/{metric_id}/LOCA2_*_ssp585_{file_info}.nc"
            )

            var_id = metric_id.split("_")[1]
            ds_loca_hist = xr.concat(
                [
                    xr.combine_by_coords(
                        [
                            _preprocess_func(xr.open_dataset(file)[var_id])
                            for file in loca_ssp245_files
                        ]
                    ),
                    xr.combine_by_coords(
                        [
                            _preprocess_func(xr.open_dataset(file)[var_id])
                            for file in loca_ssp370_files
                        ]
                    ),
                    xr.combine_by_coords(
                        [
                            _preprocess_func(xr.open_dataset(file)[var_id])
                            for file in loca_ssp585_files
                        ]
                    ),
                ],
                dim="ssp",
            )
            # Convert temperature to K if needed
            if var_id in ["tas", "tasmax", "tasmin"]:
                ds_loca = ds_loca + 273.15
                ds_loca_hist[var_id] = ds_loca_hist[var_id] + 273.15
            # Normalize by historical average
            ds_loca = ds_loca / ds_loca_hist[var_id]

    return ds_loca


def read_star(
    metric_id,
    grid,
    regrid_method,
    proj_slice,
    hist_slice,
    stationary,
    stat_name,
    fit_method,
    bootstrap,
    cols_to_keep,
    analysis_type,
    rel=False,
    n_boot_proj=100,
    n_boot_hist=1,
    _preprocess_func=lambda x: x,
):
    """
    Reads the STAR GEV/trend data for a given metric.
    """
    # Get grid info
    if grid == "LOCA2":
        star_grid_str = "loca_grid"
        star_regrid_str = f"_{regrid_method}"
    elif grid == "GARD-LENS":
        star_grid_str = "gard_grid"
        star_regrid_str = f"_{regrid_method}"
    elif grid == "STAR-ESDM":
        star_grid_str = "original_grid"
        star_regrid_str = ""

    # Get file info
    if stationary:
        boot_name = (
            f"nbootproj{n_boot_proj}_nboothist{n_boot_hist}" if bootstrap else "main"
        )
    else:
        boot_name = f"nboot{n_boot_proj}" if bootstrap else "main"

    if analysis_type == "extreme_value":
        if stationary and bootstrap:
            file_info = f"{proj_slice}_{hist_slice}_{stat_name}_{fit_method}_{boot_name}{star_regrid_str}"
        else:
            file_info = (
                f"{proj_slice}_{stat_name}_{fit_method}_{boot_name}{star_regrid_str}"
            )
    elif analysis_type == "trends":
        file_info = f"{proj_slice}_{boot_name}*{star_regrid_str}"
    elif analysis_type == "averages":
        hist_name = f"_{hist_slice}" if hist_slice is not None else ""
        file_info = f"{proj_slice}{hist_name}{star_regrid_str}"

    # Read all files
    star_proj_files = glob(
        f"{project_data_path}/{analysis_type}/{star_grid_str}/{metric_id}/STAR-ESDM_*_{file_info}.nc"
    )
    ds_star = xr.combine_by_coords(
        [
            _preprocess_func(xr.open_dataset(file)[cols_to_keep])
            for file in star_proj_files
        ]
    )

    # Read historical if desired
    if analysis_type == "extreme_value":
        if hist_slice is not None:
            if not bootstrap:
                file_info = f"{hist_slice}_{stat_name}_{fit_method}_{boot_name}{star_regrid_str}"
                star_hist_files = glob(
                    f"{project_data_path}/{analysis_type}/{star_grid_str}/{metric_id}/STAR-ESDM_*_{file_info}.nc"
                )
                ds_star_hist = xr.combine_by_coords(
                    [
                        _preprocess_func(xr.open_dataset(file)[cols_to_keep])
                        for file in star_hist_files
                    ]
                )
                ds_star = xr.concat([ds_star, ds_star_hist], dim="ssp")
    else:
        # Normalize if desired, using historical average
        if rel:
            file_info = f"1950-2014{star_regrid_str}"
            star_hist_files = glob(
                f"{project_data_path}/averages/{star_grid_str}/{metric_id}/STAR-ESDM_*_ssp245_{file_info}.nc"
            ) + glob(
                f"{project_data_path}/averages/{star_grid_str}/{metric_id}/STAR-ESDM_*_ssp585_{file_info}.nc"
            )

            # Read all historical
            var_id = metric_id.split("_")[1]
            ds_star_hist = xr.combine_by_coords(
                [
                    _preprocess_func(xr.open_dataset(file)[var_id])
                    for file in star_hist_files
                ]
            )
            # Convert temperature to K if needed
            if var_id in ["tas", "tasmax", "tasmin"]:
                ds_star = ds_star + 273.15
                ds_star_hist[var_id] = ds_star_hist[var_id] + 273.15
            # Normalize by historical average
            ds_star = ds_star / ds_star_hist[var_id]

    # Drop TaiESM1 -- too hot! (outputs were recalled)
    ds_star = ds_star.drop_sel(gcm="TaiESM1")

    return ds_star


def read_gard(
    metric_id,
    grid,
    regrid_method,
    proj_slice,
    hist_slice,
    stationary,
    stat_name,
    fit_method,
    bootstrap,
    cols_to_keep,
    analysis_type,
    rel=False,
    n_boot_proj=100,
    n_boot_hist=1,
    _preprocess_func=lambda x: x,
):
    """
    Reads the GARD GEV/trend data for a given metric.
    """
    # Get grid info
    if grid == "LOCA2":
        gard_grid_str = "loca_grid"
        gard_regrid_str = f"_{regrid_method}"
    elif grid == "GARD-LENS":
        gard_grid_str = "original_grid"
        gard_regrid_str = ""
    elif grid == "STAR-ESDM":
        gard_grid_str = "star_grid"
        gard_regrid_str = f"_{regrid_method}"

    # Get file info
    if stationary:
        boot_name = (
            f"nbootproj{n_boot_proj}_nboothist{n_boot_hist}" if bootstrap else "main"
        )
    else:
        boot_name = f"nboot{n_boot_proj}" if bootstrap else "main"
    if analysis_type == "extreme_value":
        if stationary and bootstrap:
            file_info = f"{proj_slice}_{hist_slice}_{stat_name}_{fit_method}_{boot_name}{gard_regrid_str}"
        else:
            file_info = (
                f"{proj_slice}_{stat_name}_{fit_method}_{boot_name}{gard_regrid_str}"
            )
    elif analysis_type == "trends":
        file_info = f"{proj_slice}_{boot_name}*{gard_regrid_str}"
    elif analysis_type == "averages":
        hist_name = f"_{hist_slice}" if hist_slice is not None else ""
        file_info = f"{proj_slice}{hist_name}{gard_regrid_str}"

    # Read all files
    gard_proj_files = glob(
        f"{project_data_path}/{analysis_type}/{gard_grid_str}/{metric_id}/GARD-LENS_*_{file_info}.nc"
    )
    ds_gard = xr.combine_by_coords(
        [
            _preprocess_func(xr.open_dataset(file)[cols_to_keep])
            for file in gard_proj_files
        ]
    )

    # Get hist if desired (only for main as boot already contains)
    if analysis_type == "extreme_value":
        if hist_slice is not None:
            if not bootstrap:
                file_info = f"{hist_slice}_{stat_name}_{fit_method}_{boot_name}{gard_regrid_str}"
                gard_hist_files = glob(
                    f"{project_data_path}/{analysis_type}/{gard_grid_str}/{metric_id}/GARD-LENS_*_{file_info}.nc"
                )
                ds_gard_hist = xr.combine_by_coords(
                    [
                        _preprocess_func(xr.open_dataset(file)[cols_to_keep])
                        for file in gard_hist_files
                    ]
                )
                ds_gard = xr.concat([ds_gard, ds_gard_hist], dim="ssp")
    else:
        # Normalize if desired, using historical average
        if rel:
            file_info = f"1950-2014{gard_regrid_str}"
            gard_hist_files = glob(
                f"{project_data_path}/averages/{gard_grid_str}/{metric_id}/GARD-LENS_*_ssp370_{file_info}.nc"
            )
            var_id = metric_id.split("_")[1]
            ds_gard_hist = xr.combine_by_coords(
                [
                    _preprocess_func(xr.open_dataset(file)[var_id])
                    for file in gard_hist_files
                ]
            )
            # Convert temperature to K if needed
            if var_id in ["tas", "tasmax", "tasmin"]:
                ds_gard = ds_gard + 273.15
                ds_gard_hist[var_id] = ds_gard_hist[var_id] + 273.15
            # Normalize by historical average
            ds_gard = ds_gard / ds_gard_hist[var_id]

    return ds_gard


def read_all(
    metric_id,
    grid,
    regrid_method,
    proj_slice,
    hist_slice,
    stationary,
    stat_name,
    fit_method,
    bootstrap,
    cols_to_keep,
    analysis_type,
    rel=False,
    n_boot_proj=100,
    n_boot_hist=1,
    _preprocess_func=lambda x: x,
):
    """
    Reads all the GEV data for a given metric.
    """
    ds_loca = read_loca(
        metric_id=metric_id,
        grid=grid,
        regrid_method=regrid_method,
        proj_slice=proj_slice,
        hist_slice=hist_slice,
        stationary=stationary,
        stat_name=stat_name,
        fit_method=fit_method,
        bootstrap=bootstrap,
        cols_to_keep=cols_to_keep,
        analysis_type=analysis_type,
        rel=rel,
        n_boot_proj=n_boot_proj,
        n_boot_hist=n_boot_hist,
        _preprocess_func=_preprocess_func,
    )
    ds_star = read_star(
        metric_id=metric_id,
        grid=grid,
        regrid_method=regrid_method,
        proj_slice=proj_slice,
        hist_slice=hist_slice,
        stationary=stationary,
        stat_name=stat_name,
        fit_method=fit_method,
        bootstrap=bootstrap,
        cols_to_keep=cols_to_keep,
        analysis_type=analysis_type,
        rel=rel,
        n_boot_proj=n_boot_proj,
        n_boot_hist=n_boot_hist,
        _preprocess_func=_preprocess_func,
    )
    ds_gard = read_gard(
        metric_id=metric_id,
        grid=grid,
        regrid_method=regrid_method,
        proj_slice=proj_slice,
        hist_slice=hist_slice,
        stationary=stationary,
        stat_name=stat_name,
        fit_method=fit_method,
        bootstrap=bootstrap,
        cols_to_keep=cols_to_keep,
        analysis_type=analysis_type,
        rel=rel,
        n_boot_proj=n_boot_proj,
        n_boot_hist=n_boot_hist,
        _preprocess_func=_preprocess_func,
    )

    return ds_loca, ds_star, ds_gard


def ensemble_gcm_range(ds, min_members, var_name):
    """
    GCM uncertainty: range across forced responses
    """
    combos_to_include = ds[var_name].count(dim=["member"]) >= min_members
    ds_forced = ds[var_name].mean(dim="member").where(combos_to_include)
    gcm_range = ds_forced.max(dim="gcm") - ds_forced.min(dim="gcm")
    return gcm_range.where(gcm_range != 0.0)


def ensemble_gcm_range95(ds, min_members, var_name):
    """
    GCM uncertainty: 95% range across forced responses
    """
    combos_to_include = ds[var_name].count(dim=["member"]) >= min_members
    ds_forced = ds[var_name].mean(dim="member").where(combos_to_include)
    # gcm_range95 = ds_forced.quantile([0.025, 0.975], dim="gcm").diff(dim="quantile").squeeze(dim="quantile", drop=True)
    gcm_range95 = (
        xrcompat.xr_apply_nanquantile(ds_forced, q=[0.025, 0.975], dim="gcm")
        .diff(dim="quantile")
        .squeeze(dim="quantile", drop=True)
    )
    return gcm_range95.where(gcm_range95 != 0.0).compute(scheduler="threads")


def compute_gcm_uc(ds_loca, ds_gard, ds_star, var_name, min_members=5):
    """
    Compute GCM uncertainty
    """
    # Compute for individual ensembles
    loca_gcm_range = ensemble_gcm_range95(ds_loca, min_members, var_name)
    # star_gcm_range = ensemble_gcm_range95(ds_star, min_members, var_name)
    gard_gcm_range = ensemble_gcm_range95(ds_gard, min_members, var_name)

    # Combine and average over SSPs, ensembles
    # Note: due to the regridding, there are some gridpoints where the
    # range is computed across only 1 ensemble, so we filter any below
    # the maximum count
    gcm_uc = xr.concat(
        [
            gard_gcm_range,
            # star_gcm_range,
            loca_gcm_range,
        ],
        dim="ensemble",
    )
    uq_maxs = (
        gcm_uc.count(dim=["ensemble", "ssp"])
        == gcm_uc.count(dim=["ensemble", "ssp"]).max()
    )
    gcm_uc = gcm_uc.where(uq_maxs).mean(dim=["ensemble", "ssp"])

    return gcm_uc


def ensemble_ssp_range(ds, var_name):
    """
    SSP uncertainty: range across ensemble means
    """
    ensemble_mean = ds[var_name].mean(dim=["member", "gcm"])
    ssp_range = ensemble_mean.max(dim="ssp") - ensemble_mean.min(dim="ssp")
    return ssp_range.where(ssp_range != 0.0)


def ensemble_ssp_range95(ds, var_name):
    """
    SSP uncertainty: 95% range across ensemble means
    """
    ensemble_mean = ds[var_name].mean(dim=["member", "gcm"])
    # ssp_range95 = ensemble_mean.quantile([0.025, 0.975], dim="ssp").diff(dim="quantile").squeeze(dim="quantile", drop=True)
    ssp_range95 = (
        xrcompat.xr_apply_nanquantile(ensemble_mean, q=[0.025, 0.975], dim="ssp")
        .diff(dim="quantile")
        .squeeze(dim="quantile", drop=True)
    )
    return ssp_range95.where(ssp_range95 != 0.0).compute(scheduler="threads")


def ensemble_ssp_range_by_gcm(ds, var_name, min_members=5):
    """
    SSP uncertainty: range across forced responses for each GCM
    """
    combos_to_include = ds[var_name].count(dim=["member"]) >= min_members
    ensemble_mean = ds[var_name].mean(dim=["member"]).where(combos_to_include)
    ssp_range = ensemble_mean.max(dim=["ssp"]) - ensemble_mean.min(dim=["ssp"])
    return ssp_range.where(ssp_range != 0.0)


def ensemble_ssp_range95_by_gcm(ds, var_name, min_members=5):
    """
    SSP uncertainty: 95% range across forced responses for each GCM
    """
    combos_to_include = ds[var_name].count(dim=["member"]) >= min_members
    ensemble_mean = ds[var_name].mean(dim=["member"]).where(combos_to_include)
    # ssp_range95 = ensemble_mean.quantile([0.025, 0.975], dim="ssp").diff(dim="quantile").squeeze(dim="quantile", drop=True)
    ssp_range95 = (
        xrcompat.xr_apply_nanquantile(ensemble_mean, q=[0.025, 0.975], dim="ssp")
        .diff(dim="quantile")
        .squeeze(dim="quantile", drop=True)
    )
    return ssp_range95.where(ssp_range95 != 0.0).compute(scheduler="threads")


def compute_ssp_uc(ds_loca, ds_gard, ds_star, var_name, by_gcm=False):
    """
    Compute SSP uncertainty
    """
    # Compute for individual ensembles
    if by_gcm:
        loca_ssp_range = ensemble_ssp_range95_by_gcm(ds_loca, var_name)
        star_ssp_range = ensemble_ssp_range95_by_gcm(ds_star, var_name)
        # gard_ssp_range = ensemble_ssp_range95_by_gcm(ds_gard, var_name)
    else:
        loca_ssp_range = ensemble_ssp_range95(ds_loca, var_name)
        star_ssp_range = ensemble_ssp_range95(ds_star, var_name)
        # gard_ssp_range = ensemble_ssp_range95(ds_gard, var_name)

    # Combine and average over ensembles
    # Again filter due to regridding issues
    ssp_uc = xr.concat(
        [
            loca_ssp_range,
            star_ssp_range,
            # gard_ssp_range
        ],
        dim="ensemble",
    )
    uq_maxs = ssp_uc.count(dim="ensemble") == ssp_uc.count(dim="ensemble").max()
    if by_gcm:
        ssp_uc = ssp_uc.where(uq_maxs).mean(dim=["ensemble", "gcm"])
    else:
        ssp_uc = ssp_uc.where(uq_maxs).mean(dim="ensemble")

    return ssp_uc


def ensemble_iv_range(ds, min_members, var_name):
    """
    Internal variability uncertainty: range across members
    """
    combos_to_include = ds[var_name].count(dim=["member"]) >= min_members
    iv_range = (ds[var_name].max(dim="member") - ds[var_name].min(dim="member")).where(
        combos_to_include
    )
    return iv_range.where(iv_range != 0.0)


def ensemble_iv_range95(ds, min_members, var_name):
    """
    Internal variability uncertainty: 95% range across members
    """
    combos_to_include = ds[var_name].count(dim=["member"]) >= min_members
    # iv_range95 = (
    #     ds[var_name]
    #     .where(combos_to_include)
    #     .quantile([0.025, 0.975], dim="member")
    #     .diff(dim="quantile").squeeze(dim="quantile", drop=True)
    # )
    iv_range95 = (
        xrcompat.xr_apply_nanquantile(
            ds[var_name].where(combos_to_include), q=[0.025, 0.975], dim="member"
        )
        .diff(dim="quantile")
        .squeeze(dim="quantile", drop=True)
    )
    return iv_range95.where(iv_range95 != 0.0).compute(scheduler="threads")


def compute_iv_uc(ds_loca, ds_gard, ds_star, var_name, min_members=5):
    """
    Compute internal variability uncertainty
    """
    # Compute for individual ensembles
    loca_iv_range = ensemble_iv_range95(ds_loca, min_members, var_name)
    # star_iv_range = ensemble_iv_range95(ds_star, min_members, var_name)
    gard_iv_range = ensemble_iv_range95(ds_gard, min_members, var_name)

    # Combine and average over ensembles
    iv_uc = xr.concat(
        [
            gard_iv_range,
            # star_iv_range,
            loca_iv_range,
        ],
        dim="ensemble",
    )
    # There are 19 GCM-SSPs total with > 5 members, so require at least 10 to estimates
    # of internal variability uncertainty (at each gridpoint) to calculate the average.
    # After checking, vasty majority of gridpoints have all (some issues with min_tasmin over
    # Florida and Southwest).
    include_mask = iv_uc.count(dim=["ensemble", "gcm", "ssp"]) > 10
    iv_uc = iv_uc.where(include_mask).mean(dim=["ensemble", "gcm", "ssp"])

    return iv_uc


def compute_dsc_uc(ds_loca, ds_gard, ds_star, var_name):
    # Get GCM/SSP/member combinations for which we can compute downscaling uncertainty
    ilat, ilon = (
        int(len(ds_loca["lat"]) / 2),
        int(len(ds_loca["lon"]) / 2),
    )  # test point for non-null values
    combos_to_include = (
        xr.concat(
            [
                ds_loca.isel(lat=ilat, lon=ilon),
                ds_star.isel(lat=ilat, lon=ilon),
                ds_gard.isel(lat=ilat, lon=ilon),
            ],
            dim="ensemble",
            join="outer",
        )[var_name].count(dim="ensemble")
        > 1
    ).to_dataframe()

    combos_to_include = combos_to_include[combos_to_include[var_name]].reset_index()

    # Get unique GCMs, SSPs, members
    gcms_include = np.sort(combos_to_include["gcm"].unique())
    ssps_include = np.sort(combos_to_include["ssp"].unique())
    members_include = np.sort(combos_to_include["member"].unique())

    # Construct empty dataset to fill in
    ensembles_include = ["GARD-LENS", "LOCA2", "STAR-ESDM"]
    ds = xr.Dataset(
        coords={
            "ensemble": ensembles_include,
            "gcm": gcms_include,
            "member": members_include,
            "ssp": ssps_include,
            "lat": ds_loca.lat,
            "lon": ds_loca.lon,
        },
    )

    # Combine all
    ds_combined = xr.merge(
        [
            xr.combine_by_coords(
                [ds, ds_star.load()], join="left", combine_attrs="drop_conflicts"
            ),
            xr.combine_by_coords(
                [ds, ds_gard.load()], join="left", combine_attrs="drop_conflicts"
            ),
            xr.combine_by_coords(
                [ds, ds_loca.load()], join="left", combine_attrs="drop_conflicts"
            ),
        ],
        combine_attrs="drop_conflicts",
    )

    # # Downscaling uncertainty
    # dsc_uc = ds_combined.max(dim="ensemble") - ds_combined.min(dim="ensemble")
    # # Filter at least 2 ensembles
    # dsc_uc = (
    #     dsc_uc[var_name]
    #     .where(ds_combined[var_name].count(dim="ensemble") > 1)
    #     .mean(dim=["gcm", "ssp", "member"])
    # )
    # Downscaling uncertainty -- 95% range
    # dsc_uc = ds_combined.quantile([0.025, 0.975], dim="ensemble").diff(dim="quantile").squeeze(dim="quantile", drop=True)
    dsc_uc = (
        xrcompat.xr_apply_nanquantile(
            ds_combined[var_name], q=[0.025, 0.975], dim="ensemble"
        )
        .diff(dim="quantile")
        .squeeze(dim="quantile", drop=True)
    )
    dsc_uc = dsc_uc.where(ds_combined[var_name].count(dim="ensemble") > 1).mean(
        dim=["gcm", "ssp", "member"]
    )

    return dsc_uc


def ensemble_fit_range(ds, var_name):
    """
    Fit uncertainty: 95 % range
    """
    return ds[var_name].sel(quantile="q975") - ds[var_name].sel(quantile="q025")


def compute_fit_uc(ds_loca, ds_gard, ds_star, var_name):
    """
    Compute fit uncertainty
    """
    # Stack and take median
    ds_stacked = xr.concat(
        [
            ds_loca.stack(z=("ensemble", "gcm", "ssp", "member")),
            ds_star.stack(z=("ensemble", "gcm", "ssp", "member")),
            ds_gard.stack(z=("ensemble", "gcm", "ssp", "member")),
        ],
        dim="z",
    )

    uc_fit_mean = ensemble_fit_range(ds_stacked, var_name).mean(dim="z")
    uc_fit_median = ensemble_fit_range(ds_stacked, var_name).median(dim="z")

    return uc_fit_mean, uc_fit_median


def compute_tot_uc_main(ds_loca, ds_gard, ds_star, var_name):
    """
    Computes total uncertainty (full range).
    Need to do via stacking a new dimension since we can't merge all.
    """
    # Stack along new dimension
    ds_stacked = xr.concat(
        [
            ds_loca[var_name].stack(z=("ensemble", "gcm", "ssp", "member")).load(),
            ds_star[var_name].stack(z=("ensemble", "gcm", "ssp", "member")).load(),
            ds_gard[var_name].stack(z=("ensemble", "gcm", "ssp", "member")).load(),
        ],
        dim="z",
    )

    # Select main quantile if present
    if "quantile" in ds_stacked.dims:
        ds_stacked = ds_stacked.sel(quantile="main")

    # Measures of uncertainty
    uc_99w = (
        xrcompat.xr_apply_nanquantile(
            ds_stacked,
            q=[0.005, 0.995],
            dim="z",
        )
        .diff(dim="quantile")
        .squeeze(dim="quantile", drop=True)
        .compute(scheduler="threads")
    )
    uc_95w = (
        xrcompat.xr_apply_nanquantile(
            ds_stacked,
            q=[0.025, 0.975],
            dim="z",
        )
        .diff(dim="quantile")
        .squeeze(dim="quantile", drop=True)
        .compute(scheduler="threads")
    )

    uc_range = ds_stacked.max(dim="z") - ds_stacked.min(dim="z")

    return uc_99w, uc_95w, uc_range


# def compute_tot_uc_bootstrap(ds_loca, ds_gard, ds_star, var_name):
#     """
#     Computes total uncertainty (full range).
#     Need to do via stacking a new dimension since we can't merge all.
#     """
#     # Average of upper/lower quantiles
#     ds_upper = xr.concat(
#         [
#             ds_loca[var_name]
#             .sel(quantile="q975")
#             .stack(z=("ensemble", "gcm", "ssp", "member")),
#             ds_star[var_name]
#             .sel(quantile="q975")
#             .stack(z=("ensemble", "gcm", "ssp", "member")),
#             ds_gard[var_name]
#             .sel(quantile="q975")
#             .stack(z=("ensemble", "gcm", "ssp", "member")),
#         ],
#         dim="z",
#     )

#     ds_lower = xr.concat(
#         [
#             ds_loca[var_name]
#             .sel(quantile="q025")
#             .stack(z=("ensemble", "gcm", "ssp", "member")),
#             ds_star[var_name]
#             .sel(quantile="q025")
#             .stack(z=("ensemble", "gcm", "ssp", "member")),
#             ds_gard[var_name]
#             .sel(quantile="q025")
#             .stack(z=("ensemble", "gcm", "ssp", "member")),
#         ],
#         dim="z",
#     )

#     # Measures of uncertainty
#     uc_99w = ds_upper.quantile(0.995, dim="z") - ds_lower.quantile(0.005, dim="z")
#     uc_95w = ds_upper.quantile(0.975, dim="z") - ds_lower.quantile(0.025, dim="z")
#     uc_range = ds_upper.max(dim="z") - ds_lower.min(dim="z")

#     return uc_99w, uc_95w, uc_range


def uc_all(
    metric_id,
    grid,
    regrid_method,
    stationary,
    stat_name,
    fit_method,
    col_name_main,
    col_name_boot,
    proj_slice,
    hist_slice,
    time_name,
    return_metric=False,
    analysis_type="extreme_value",
    rel=False,
    n_boot_proj=100,
    n_boot_hist=1,
    include_fit_uc=True,
    include_main_uc=True,
    _preprocess_func_main=lambda x: x,
    _preprocess_func_boot=lambda x: x,
    filter_vals=None,
):
    """
    Perform the UC for all.
    """
    hist_name = f"_{hist_slice}" if hist_slice is not None else ""
    rel_str = "_rel" if rel else ""
    save_path = f"{project_data_path}/results/{metric_id}{rel_str}_{proj_slice}{hist_name}_{col_name_boot}_{time_name}_{fit_method}_{stat_name}_{grid}grid_{regrid_method}.nc"
    if os.path.exists(save_path):
        print(f"File already exists at {save_path}, skipping.")
        return None

    if include_main_uc:
        # Read all: main
        ds_loca, ds_star, ds_gard = read_all(
            metric_id=metric_id,
            grid=grid,
            regrid_method=regrid_method,
            proj_slice=proj_slice,
            hist_slice=hist_slice,
            stationary=stationary,
            stat_name=stat_name,
            fit_method=fit_method,
            bootstrap=False,
            cols_to_keep=[col_name_main],
            analysis_type=analysis_type,
            rel=rel,
            n_boot_proj=n_boot_proj,
            n_boot_hist=n_boot_hist,
            _preprocess_func=_preprocess_func_main,
        )

        # For consistency
        if "quantile" not in ds_star.dims:
            ds_star = ds_star.expand_dims({"quantile": ["main"]})
        if "quantile" not in ds_loca.dims:
            ds_loca = ds_loca.expand_dims({"quantile": ["main"]})
        if "quantile" not in ds_gard.dims:
            ds_gard = ds_gard.expand_dims({"quantile": ["main"]})

        # Drop quantile dim and rechunk
        ds_loca = (
            ds_loca.sel(quantile="main")
            .drop_vars("quantile")
            .chunk({"lat": 50, "lon": 100, "ssp": -1, "gcm": -1, "member": -1})
        )
        ds_star = (
            ds_star.sel(quantile="main")
            .drop_vars("quantile")
            .chunk({"lat": 50, "lon": 100, "ssp": -1, "gcm": -1, "member": -1})
        )
        ds_gard = (
            ds_gard.sel(quantile="main")
            .drop_vars("quantile")
            .chunk({"lat": 50, "lon": 100, "ssp": -1, "gcm": -1, "member": -1})
        )

        # Filter values if desired
        if filter_vals is not None:
            ds_loca = ds_loca.where(ds_loca[col_name_main] >= filter_vals[0])
            ds_loca = ds_loca.where(ds_loca[col_name_main] <= filter_vals[1])

            ds_gard = ds_gard.where(ds_gard[col_name_main] >= filter_vals[0])
            ds_gard = ds_gard.where(ds_gard[col_name_main] <= filter_vals[1])

            ds_star = ds_star.where(ds_star[col_name_main] >= filter_vals[0])
            ds_star = ds_star.where(ds_star[col_name_main] <= filter_vals[1])

        # For the best fit results, future and historical are stored separately
        # so we need to subtract if change is desired (indicated by hist_slice is not None)
        if analysis_type == "extreme_value":
            if hist_slice is not None:
                ds_loca = ds_loca - ds_loca.sel(ssp="historical")
                ds_loca = ds_loca.drop_sel(ssp="historical")

                ds_gard = ds_gard - ds_gard.sel(ssp="historical")
                ds_gard = ds_gard.drop_sel(ssp="historical")

                ds_star = ds_star - ds_star.sel(ssp="historical")
                ds_star = ds_star.drop_sel(ssp="historical")

        # Compute GCM uncertainty
        gcm_uc = compute_gcm_uc(ds_loca, ds_gard, ds_star, col_name_main)

        # Compute SSP uncertainty
        ssp_uc = compute_ssp_uc(ds_loca, ds_gard, ds_star, col_name_main)

        ssp_uc_by_gcm = compute_ssp_uc(
            ds_loca, ds_gard, ds_star, col_name_main, by_gcm=True
        )

        # Compute internal variability uncertainty
        iv_uc = compute_iv_uc(ds_loca, ds_gard, ds_star, col_name_main)

        # Compute downscaling uncertainty
        dsc_uc = compute_dsc_uc(ds_loca, ds_gard, ds_star, col_name_main)

        # Compute total uncertainty
        uc_99w_main, uc_95w_main, uc_range_main = compute_tot_uc_main(
            ds_loca, ds_gard, ds_star, col_name_main
        )

        del ds_loca, ds_star, ds_gard  # memory management

    # Fit uncertainty
    if include_fit_uc:
        # Read all: bootstrap
        ds_loca, ds_star, ds_gard = read_all(
            metric_id=metric_id,
            grid=grid,
            regrid_method=regrid_method,
            proj_slice=proj_slice,
            hist_slice="1950-2014",
            stationary=stationary,
            stat_name=stat_name,
            fit_method=fit_method,
            bootstrap=True,
            cols_to_keep=[col_name_boot],
            analysis_type=analysis_type,
            rel=rel,
            n_boot_proj=n_boot_proj,
            n_boot_hist=n_boot_hist,
            _preprocess_func=_preprocess_func_boot,
        )

        # Compute fit uncertainty
        fit_uc_mean, fit_uc_median = compute_fit_uc(
            ds_loca, ds_gard, ds_star, col_name_boot
        )
        # Store fit uc if desried individually
        if not include_main_uc:
            uc = xr.merge(
                [
                    fit_uc_mean.rename("fit_uc_mean"),
                    fit_uc_median.rename("fit_uc_median"),
                ]
            )
            uc.to_netcdf(save_path.replace(".nc", "_fituc.nc"))
            return None
    else:
        fit_uc_mean = xr.zeros_like(uc_99w_main)
        fit_uc_median = xr.zeros_like(uc_99w_main)

    uc = xr.merge(
        [
            ssp_uc_by_gcm.rename("ssp_uc_by_gcm"),
            ssp_uc.rename("ssp_uc"),
            gcm_uc.rename("gcm_uc"),
            iv_uc.rename("iv_uc"),
            dsc_uc.rename("dsc_uc"),
            fit_uc_mean.rename("fit_uc_mean"),
            fit_uc_median.rename("fit_uc_median"),
            uc_99w_main.rename("uc_99w_main"),
            uc_95w_main.rename("uc_95w_main"),
            uc_range_main.rename("uc_range_main"),
        ]
    )

    if return_metric:
        return uc, ds_loca, ds_star, ds_gard
    else:
        uc.to_netcdf(save_path)
        print(f"Saved to {save_path}")


def summary_stats_main(
    metric_id,
    grid,
    regrid_method,
    stationary,
    stat_name,
    fit_method,
    col_name,
    col_name_boot,
    proj_slice,
    hist_slice,
    time_name,
    analysis_type="extreme_value",
    rel=False,
    _preprocess_func=lambda x: x,
    filter_vals=None,
):
    """
    Calculates summary statistics (mean, median, etc) on the main fit results
    (not accounting for bootstrap).
    """
    rel_str = "_rel" if rel else ""
    save_path = f"{project_data_path}/results/summary_{metric_id}{rel_str}_{proj_slice}_{hist_slice}_{col_name_boot}_{time_name}_{fit_method}_{stat_name}_{grid}grid_{regrid_method}.nc"

    if os.path.exists(save_path):
        print(f"File already exists at {save_path}, skipping.")
        return None

    # Read all: main
    ds_loca, ds_star, ds_gard = read_all(
        metric_id=metric_id,
        grid=grid,
        regrid_method=regrid_method,
        proj_slice=proj_slice,
        hist_slice=hist_slice,
        stationary=stationary,
        stat_name=stat_name,
        fit_method=fit_method,
        bootstrap=False,
        cols_to_keep=[col_name],
        analysis_type=analysis_type,
        rel=rel,
        _preprocess_func=_preprocess_func,
    )

    # Here we drop the quantile dimension
    if "quantile" in ds_star.dims:
        ds_star = ds_star.sel(quantile="main").drop_vars("quantile")
    if "quantile" in ds_gard.dims:
        ds_gard = ds_gard.sel(quantile="main").drop_vars("quantile")
    if "quantile" in ds_loca.dims:
        ds_loca = ds_loca.sel(quantile="main").drop_vars("quantile")

    # Filter values if desired
    if filter_vals is not None:
        ds_loca = ds_loca.where(ds_loca[col_name] >= filter_vals[0])
        ds_loca = ds_loca.where(ds_loca[col_name] <= filter_vals[1])

        ds_gard = ds_gard.where(ds_gard[col_name] >= filter_vals[0])
        ds_gard = ds_gard.where(ds_gard[col_name] <= filter_vals[1])

        ds_star = ds_star.where(ds_star[col_name] >= filter_vals[0])
        ds_star = ds_star.where(ds_star[col_name] <= filter_vals[1])

    # For the stationary best fit results, future and historical are stored separately
    # so we need to subtract if change is desired (indicated by hist_slice is not None)
    if analysis_type == "extreme_value":
        if hist_slice is not None:
            ds_loca = ds_loca - ds_loca.sel(ssp="historical")
            ds_loca = ds_loca.drop_sel(ssp="historical")

            ds_gard = ds_gard - ds_gard.sel(ssp="historical")
            ds_gard = ds_gard.drop_sel(ssp="historical")

            ds_star = ds_star - ds_star.sel(ssp="historical")
            ds_star = ds_star.drop_sel(ssp="historical")

    # For xrcompat
    ds_loca = ds_loca[col_name]
    ds_gard = ds_gard[col_name]
    ds_star = ds_star[col_name]

    ds_summary = xr.concat(
        [
            xr.concat(
                [
                    ds_loca.mean(dim="member")
                    .mean(dim="gcm")
                    .assign_coords(quantile="mean"),
                    xrcompat.xr_apply_nanquantile(
                        ds_loca, q=0.5, dim=["gcm", "member"]
                    ).assign_coords(quantile="median"),
                    xrcompat.xr_apply_nanquantile(
                        ds_loca, q=0.01, dim=["gcm", "member"]
                    ).assign_coords(quantile="q01"),
                    xrcompat.xr_apply_nanquantile(
                        ds_loca, q=0.025, dim=["gcm", "member"]
                    ).assign_coords(quantile="q025"),
                    xrcompat.xr_apply_nanquantile(
                        ds_loca, q=0.975, dim=["gcm", "member"]
                    ).assign_coords(quantile="q975"),
                    xrcompat.xr_apply_nanquantile(
                        ds_loca, q=0.99, dim=["gcm", "member"]
                    ).assign_coords(quantile="q99"),
                ],
                dim="quantile",
                coords="minimal",
            ),
            xr.concat(
                [
                    ds_gard.mean(dim="member")
                    .mean(dim="gcm")
                    .assign_coords(quantile="mean"),
                    xrcompat.xr_apply_nanquantile(
                        ds_gard, q=0.5, dim=["gcm", "member"]
                    ).assign_coords(quantile="median"),
                    xrcompat.xr_apply_nanquantile(
                        ds_gard, q=0.01, dim=["gcm", "member"]
                    ).assign_coords(quantile="q01"),
                    xrcompat.xr_apply_nanquantile(
                        ds_gard, q=0.025, dim=["gcm", "member"]
                    ).assign_coords(quantile="q025"),
                    xrcompat.xr_apply_nanquantile(
                        ds_gard, q=0.975, dim=["gcm", "member"]
                    ).assign_coords(quantile="q975"),
                    xrcompat.xr_apply_nanquantile(
                        ds_gard, q=0.99, dim=["gcm", "member"]
                    ).assign_coords(quantile="q99"),
                ],
                dim="quantile",
                coords="minimal",
            ),
            xr.concat(
                [
                    ds_star.mean(dim=["gcm", "member"]).assign_coords(quantile="mean"),
                    xrcompat.xr_apply_nanquantile(
                        ds_star, q=0.5, dim=["gcm", "member"]
                    ).assign_coords(quantile="median"),
                    xrcompat.xr_apply_nanquantile(
                        ds_star, q=0.01, dim=["gcm", "member"]
                    ).assign_coords(quantile="q01"),
                    xrcompat.xr_apply_nanquantile(
                        ds_star, q=0.025, dim=["gcm", "member"]
                    ).assign_coords(quantile="q025"),
                    xrcompat.xr_apply_nanquantile(
                        ds_star, q=0.975, dim=["gcm", "member"]
                    ).assign_coords(quantile="q975"),
                    xrcompat.xr_apply_nanquantile(
                        ds_star, q=0.99, dim=["gcm", "member"]
                    ).assign_coords(quantile="q99"),
                ],
                dim="quantile",
                coords="minimal",
            ),
        ],
        dim="ensemble",
    )

    # Store
    ds_summary.to_netcdf(save_path)
    print(f"Saved to {save_path}")
