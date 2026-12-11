import numpy as np
import pandas as pd

from spotmax import features

def test_add_closest_spot_info_skips_nan_coords_and_other_frames():
    index = pd.MultiIndex.from_tuples(
        [(0, 1, 1), (0, 1, 2), (0, 1, 3), (1, 1, 1)],
        names=['frame_i', 'Cell_ID', 'spot_id']
    )
    # Spot 3 was not fitted (NaN). Frame 1 has a single spot right next to
    # spot 1 of frame 0, which must not be used as its closest spot
    df = pd.DataFrame({
        'z_fit': [0, 0, np.nan, 0],
        'y_fit': [0, 3, np.nan, 0],
        'x_fit': [0, 4, np.nan, 1],
    }, index=index)

    df = features.add_closest_spot_info(df, suffix='_fit')

    distances = df['distance_to_closest_spot_fit_um'].to_numpy()
    np.testing.assert_array_equal(distances, [5, 5, np.nan, np.nan])
    closest_ids = df['closest_spot_id_fit'].tolist()
    assert closest_ids[:2] == [2, 1]
    assert pd.isna(closest_ids[2]) and pd.isna(closest_ids[3])
