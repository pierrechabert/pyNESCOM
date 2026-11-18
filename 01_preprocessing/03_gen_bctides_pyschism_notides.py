from datetime import datetime
import numpy as np

from pyschism.mesh import Hgrid
from pyschism.forcing.bctides import Bctides

if __name__ == '__main__':
    start_date = datetime(2021, 9, 1)
    rnday = 122
    # no tides : set to type 2 (constant eta and the boundary) 
    # see https://schism-dev.github.io/schism/master/input-output/bctides.html
    bctypes = [[4, 4, 0, 0], ] 
    constituents = 'major'
    database = 'fes2014'
    earth_tidal_potential = True
    ethconst = [0.]
    vthconst = [0.]
    tthconst = [np.nan]
    sthconst = [np.nan]
    tobc = [0.5]
    sobc = [0.5]
    outdir = './'
    hgrid = Hgrid.open("./hgrid.gr3", crs="epsg:4326")

    bctides = Bctides(
            hgrid = hgrid,
            flags = bctypes,
            ethconst = ethconst,
            vthconst = vthconst,
            tthconst = tthconst,
            sthconst = sthconst
            )

    bctides.write(
        outdir, 
        start_date=start_date, 
        rnday=rnday, 
        overwrite=True,
    )

