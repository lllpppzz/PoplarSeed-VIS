"""Check all 384 analytic references and compare two rasterization resolutions."""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import ellipse_phantoms as phantom


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs='?', default=Path(__file__).resolve().parent/'results')
    out = parser.parse_args().results
    cases = pd.read_csv(out/'ellipse_cases_64.csv').set_index('case')
    coarse = pd.read_csv(out/'ellipse_cases_32.csv').set_index('case').loc[cases.index]
    assert len(cases)==384 and cases.index.is_unique
    errors = {}
    for variable in ['length','width','area']:
        unit = 'mm2' if variable == 'area' else 'mm'
        key = f'{variable}_error_{unit}'
        delta = cases[f'{variable}_est_{unit}'] - cases[f'{variable}_true_{unit}']
        np.testing.assert_allclose(delta, cases[key], atol=1e-12)
        errors[variable] = dict(
            mae=float(delta.abs().mean()),
            mean_signed=float(delta.mean()),
            mean_absolute_relative_percent=float((100*delta.abs()/cases[f'{variable}_true_{unit}']).mean()))
    np.testing.assert_allclose(cases.area_true_mm2, np.pi*cases.length_true_mm*cases.width_true_mm/4)
    np.testing.assert_allclose(cases.area_est_mm2, cases.estimated_pixels*phantom.PIXEL_MM**2)
    np.testing.assert_allclose(cases.IoU, cases.intersection/cases.union)
    np.testing.assert_allclose(cases.Dice, 2*cases.intersection/(cases.estimated_pixels+cases.reference_pixels))
    yy, xx = np.indices((phantom.SIDE,phantom.SIDE))
    reference_counts = []
    for row in cases.itertuples():
        cx = (phantom.SIDE-1)/2+row.offset_x_px
        cy = (phantom.SIDE-1)/2+row.offset_y_px
        angle = np.deg2rad(row.angle_deg)
        c, s = np.cos(angle), np.sin(angle)
        major = row.length_true_mm/(2*phantom.PIXEL_MM)
        minor = row.width_true_mm/(2*phantom.PIXEL_MM)
        # Independent direct-axis test; the renderer's reference uses a conic.
        distance = ((c*(xx-cx)+s*(yy-cy))/major)**2 + ((-s*(xx-cx)+c*(yy-cy))/minor)**2
        reference_counts.append(np.count_nonzero(distance <= 1+1e-14))
    np.testing.assert_array_equal(reference_counts,cases.reference_pixels)
    summary = dict(n_cases=len(cases), n_unique_pixel_geometries=192, n_intensity_pairs=2,
        render_samples_per_pixel=4096, primary_summary=errors,
        mean_IoU=float(cases.IoU.mean()), mean_Dice=float(cases.Dice.mean()),
        minimum_IoU=float(cases.IoU.min()), minimum_Dice=float(cases.Dice.min()),
        reference_pixel_counts_passed=len(cases),
        mean_IoU_difference_32_minus_64=float(coarse.IoU.mean()-cases.IoU.mean()),
        max_single_case_relative_to_coarser_render={
            name:float((cases[name]-coarse[name]).abs().max()) for name in
            ['IoU','Dice','length_est_mm','width_est_mm','area_est_mm2']})
    (out/'ellipse_validation.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    main()
