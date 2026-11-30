"""Digital geometry check for the unchanged PoplarSeed-VIS measurement code."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd


AXES_MM = [
    (1.60, 0.70), (2.80, 0.35), (2.50, 0.90), (2.90, 1.02),
    (3.20, 0.60), (3.50, 1.32), (4.00, 1.00), (2.30, 1.60),
]
ANGLES_DEG = [0, 15, 30, 45, 60, 75]
OFFSETS_PX = [(0, 0), (0.25, 0), (0, 0.50), (0.50, 0.25)]
FOREGROUND_RGB = {'lower contrast': (148, 133, 112), 'higher contrast': (184, 146, 72)}
BACKGROUND_RGB = np.array([128, 128, 128])
PIXEL_MM = 0.020
SIDE = 230


def point_reference(x, y, a, b, c, s):
    # Test pixel centres against the implicit quadratic, independently of RGB.
    qxx = c**2/a**2 + s**2/b**2
    qxy = 2*c*s*(1/a**2 - 1/b**2)
    qyy = s**2/a**2 + c**2/b**2
    return qxx*x*x + qxy*x*y + qyy*y*y <= 1.0 + 1e-14


def pixel_coverage(x, y, a, b, c, s, samples):
    """Average equal-area midpoint samples across each square boundary pixel."""
    u = c*x + s*y
    v = -s*x + c*y
    radius = np.hypot(u/a, v/b)
    # Only pixels in this annulus can cross the ellipse. Half the pixel diagonal
    # divided by the shortest semiaxis bounds the change in normalized radius.
    margin = np.sqrt(0.5)/min(a,b)
    edge = np.abs(radius - 1) <= margin
    coverage = np.asarray(radius < 1, dtype=float)
    ex, ey = x[edge], y[edge]
    fraction = np.zeros(len(ex))
    step = (np.arange(samples) + 0.5)/samples - 0.5
    for dy in step:
        xx = ex[:, None] + step
        yy = ey[:, None] + dy
        inside = ((c*xx + s*yy)/a)**2 + ((-s*xx + c*yy)/b)**2 <= 1
        fraction += np.count_nonzero(inside, axis=1)
    coverage[edge] = fraction / (samples*samples)
    return coverage


def compare(core, coverage, true_mask, tone, length, width):
    rgb = np.rint(BACKGROUND_RGB + coverage[...,None]*(np.asarray(tone) - BACKGROUND_RGB))
    mask, _ = core.segment_seed(rgb.astype(np.uint8), threshold=8)
    measured = core.morphology(mask)
    intersection = np.count_nonzero(mask & true_mask)
    union = np.count_nonzero(mask | true_mask)
    area = np.pi*length*width/4
    return dict(length_true_mm=length, width_true_mm=width, area_true_mm2=area,
        length_est_mm=measured['length_mm'], width_est_mm=measured['width_mm'],
        area_est_mm2=measured['area_mm2'],
        length_error_mm=measured['length_mm']-length, width_error_mm=measured['width_mm']-width,
        area_error_mm2=measured['area_mm2']-area, reference_pixels=int(true_mask.sum()),
        estimated_pixels=int(mask.sum()), intersection=int(intersection), union=int(union),
        IoU=intersection/union, Dice=2*intersection/(mask.sum()+true_mask.sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',type=Path); p.add_argument('output',type=Path)
    p.add_argument('--samples',type=int,default=32,help='Samples along each pixel side')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.dataset/'code'))
    import phenotype_core as core
    assert core.PX_X==PIXEL_MM and core.PX_Y==PIXEL_MM
    yy,xx=np.indices((SIDE,SIDE))
    rows=[]
    for k, ((length,width),angle,(dx,dy)) in enumerate(product(AXES_MM,ANGLES_DEG,OFFSETS_PX)):
        c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        x,y=xx-(SIDE-1)/2-dx,yy-(SIDE-1)/2-dy
        a,b=length/(2*PIXEL_MM),width/(2*PIXEL_MM)
        ref=point_reference(x,y,a,b,c,s)
        assert ref.any() and not (ref[0].any() or ref[-1].any() or ref[:,0].any() or ref[:,-1].any())
        coverage=pixel_coverage(x,y,a,b,c,s,args.samples)
        for name,tone in FOREGROUND_RGB.items():
            result=compare(core,coverage,ref,tone,length,width)
            rows.append(dict(case=f'{k+1:03d}_{name.replace(" ","_")}', angle_deg=angle,
                offset_x_px=dx,offset_y_px=dy,foreground=name,foreground_RGB='/'.join(map(str,tone)),**result))
    df=pd.DataFrame(rows)
    df.to_csv(args.output/f'ellipse_cases_{args.samples}.csv',index=False)
    stats=[]
    for group,part in [('all',df),*df.groupby('foreground')]:
        row=dict(group=group,n=len(part),unique_geometries=part['case'].str[:3].nunique())
        for key in ['IoU','Dice']:
            row.update({key+'_mean':part[key].mean(),key+'_min':part[key].min(),
                        key+'_p05':part[key].quantile(.05),key+'_median':part[key].median()})
        for key,true_key in [('length_error_mm','length_true_mm'),('width_error_mm','width_true_mm'),
                             ('area_error_mm2','area_true_mm2')]:
            errors=part[key]
            row.update({key+'_mean_signed':errors.mean(),key+'_mae':errors.abs().mean(),
                        key+'_p95_abs':errors.abs().quantile(.95),key+'_max_abs':errors.abs().max(),
                        key+'_mean_abs_percent':(100*errors.abs()/part[true_key]).mean()})
        stats.append(row)
    out=pd.DataFrame(stats)
    out.to_csv(args.output/f'ellipse_summary_{args.samples}.csv',index=False)
    print(out[['group','n','IoU_mean','Dice_mean','length_error_mm_mae','width_error_mm_mae','area_error_mm2_mae']].to_string(index=False))


if __name__=='__main__':
    main()
