from pyschism.mesh import Hgrid
from pyschism.mesh.gridgr3 import Shapiro

if __name__ == '__main__':

    hgrid = Hgrid.open('./hgrid.gr3', crs='epsg:4326')

    shapiro_max = 0.5
    threshold_slope = 0.5
    depths = [-99999, 20, 50]  # tweaks in shallow waters
    shapiro_vals1 = [0.2, 0.2, 0.05]  # tweaks in shallow waters
    regions = []  # tweaks in regions, the order matters
    shapiro_vals2 = []  # tweaks in regions, the order matters
    i_set_add_s = []

    shapiro = Shapiro.slope_filter(
        hgrid, shapiro_vals1, depths, shapiro_max, threshold_slope,
        regions, shapiro_vals2, i_set_add_s, lonc=-70, latc=40.0)
    shapiro.write('shapiro.gr3', overwrite=True)
