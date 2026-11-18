from datetime import datetime
import logging

from pyschism.mesh.hgrid import Hgrid
from pyschism.forcing.hycom.hycom2schism import OpenBoundaryInventory

logging.basicConfig(
    format="[%(asctime)s] %(name)s %(levelname)s: %(message)s",
    force=True,
)
logger = logging.getLogger('pyschism')
logger.setLevel(logging.INFO)

if __name__ == "__main__":
    hgrid=Hgrid.open('./hgrid.gr3', crs='epsg:4326')
    vgrid='./vgrid.in'
    outdir='./'
    start_date=datetime(2021, 9, 1)
    rnday=122

    #boundary
    bnd=OpenBoundaryInventory(hgrid, vgrid)

    bnd.fetch_data(outdir, start_date, rnday, elev2D=True, TS=False, UV=True)#, ocean_bnd_ids=[0,1,2])
