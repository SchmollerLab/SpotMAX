import itertools

import numpy as np
import pandas as pd
import skimage.measure

from spotmax import core, pipe, transformations, ZYX_FIT_COLS

SHAPE = (12, 64, 64)
ZYX_VOXEL_SIZE = np.array([0.3, 0.07, 0.07])
ZYX_SPOT_MIN_VOL_UM = np.array([0.6, 0.21, 0.21])
SPOTS_ZYX_RADII_PXL = ZYX_SPOT_MIN_VOL_UM / ZYX_VOXEL_SIZE

def run_spotfit(spots_zyx, peaks_zyx=None, **kwargs):
    """Run spotFIT on one cell with detected spots at `spots_zyx` and a
    gaussian peak at each coordinate in `peaks_zyx` (default: each unique
    coordinate in `spots_zyx`). Return `df_spotfit_iter0`."""
    if peaks_zyx is None:
        peaks_zyx = set(spots_zyx)

    lab = np.zeros(SHAPE, np.uint8)
    lab[:, 6:58, 6:58] = 1
    rp = skimage.measure.regionprops(lab)
    delta_tol = transformations.get_expand_obj_delta_tolerance(
        SPOTS_ZYX_RADII_PXL
    )
    expanded_obj = transformations.get_expanded_obj(rp[0], delta_tol, lab)

    zz, yy, xx = np.indices(SHAPE)
    img = np.random.default_rng(0).normal(10.0, 2.0, SHAPE)
    for z, y, x in peaks_zyx:
        img += 100*np.exp(-((zz-z)**2/2 + (yy-y)**2/4.5 + (xx-x)**2/4.5))
    img = np.clip(img, 0, None)

    zyx = np.array(spots_zyx)
    zyx_local = zyx - np.array(expanded_obj.crop_obj_start)
    index = pd.MultiIndex.from_tuples(
        [(1, spot_id) for spot_id in range(1, len(zyx)+1)],
        names=['Cell_ID', 'spot_id']
    )
    df_spots = pd.DataFrame({
        'z': zyx[:, 0], 'y': zyx[:, 1], 'x': zyx[:, 2],
        'z_local_expanded': zyx_local[:, 0],
        'y_local_expanded': zyx_local[:, 1],
        'x_local_expanded': zyx_local[:, 2],
    }, index=index)

    _, df_spotfit_iter0 = pipe.spotfit(
        core.SpotFIT(), img, df_spots, ZYX_VOXEL_SIZE, ZYX_SPOT_MIN_VOL_UM,
        spots_zyx_radii_pxl=SPOTS_ZYX_RADII_PXL, delta_tol=delta_tol,
        rp=rp, lab=lab, return_df=True, show_progress=False, verbose=False,
        logger_func=lambda *args: None, **kwargs
    )
    return df_spotfit_iter0

def test_spotsize_values_aligned_with_spot_ids():
    # Spot 1 has the same center as spot 2, so spotSIZE drops it.
    # The remaining spots must get the same values as without spot 1
    df = run_spotfit([(6, 20, 20), (6, 20, 20), (6, 44, 44)])
    df_ref = run_spotfit([(6, 20, 20), (6, 44, 44)])

    cols = [
        'spotsize_yx_radius_pxl', 'spotsize_z_radius_pxl',
        'spotsize_surface_median', 'spotsize_surface_std', 'spot_B_min'
    ]
    np.testing.assert_allclose(df[cols].to_numpy(), df_ref[cols].to_numpy())

def test_well_fitted_spots_have_small_nrmse():
    df = run_spotfit([(6, 20, 20), (6, 23, 20), (6, 44, 44)])

    assert (df['NRMSE_fit'] < 0.2).all()

def test_check_merge_keeps_one_spot_per_peak():
    # Two detected spots on each of two peaks, each peak in its own mask
    spots_masks = np.zeros(SHAPE, bool)
    spots_masks[4:9, 17:26, 17:26] = True
    spots_masks[4:9, 41:50, 41:50] = True

    df = run_spotfit(
        [(6, 20, 20), (6, 20, 22), (6, 44, 44), (6, 44, 46)],
        peaks_zyx=[(6, 20, 21), (6, 44, 45)],
        spots_masks_check_merge=spots_masks
    )

    spot_ids = set(df.index.get_level_values('spot_id'))
    assert len(spot_ids & {1, 2}) == 1
    assert len(spot_ids & {3, 4}) == 1

def test_spot_boxed_in_by_neighbours_is_not_dropped():
    # The center spot (14) of a 3x3x3 grid cannot grow further because its 
    # neighbours surround it. It must be kept and fitted anyway
    grid = [
        (6+dz, 30+dy, 30+dx) 
        for dz, dy, dx in itertools.product((-2, 0, 2), (-4, 0, 4), (-4, 0, 4))
    ]
    spots_zyx = [*grid, (6, 50, 50)]
    
    df = run_spotfit(spots_zyx).droplevel(['frame_i', 'Cell_ID'])
    
    assert sorted(df.index) == list(range(1, len(spots_zyx)+1))
    assert np.isfinite(df[ZYX_FIT_COLS].to_numpy()).all()
    np.testing.assert_allclose(df.loc[14, ZYX_FIT_COLS], (6, 30, 30), atol=0.5)
    assert df.at[14, 'spot_B_min'] < df.at[14, 'spotsize_limit']
    assert df.at[14, 'A_fit'] > 0
    # Spots 5 and 23 are boxed in only for a few steps, then grow again
    assert (df.loc[[5, 23], 'spotsize_yx_radius_pxl'] == 7.5).all()
