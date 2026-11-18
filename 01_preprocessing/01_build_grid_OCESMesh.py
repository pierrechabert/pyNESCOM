from pathlib import Path
from copy import deepcopy
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from shapely import union
from shapely.geometry import box, Point
from shapely import geometry, ops
from pyproj import CRS
import ocsmesh
from shapely import validation
from os import listdir
from os.path import isfile, join
import fiona
import geopandas as gpd
import numpy as np
from matplotlib import colors
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.axes as maxes
import ocsmesh.utils as outils
import pygeos

def _patched_get_verts_in_shape(mesh, shape, from_box=False, num_adjacent=0):
    """Fixed version: passes single geometry to sindex.query"""
    from ocsmesh.utils import select_adjacent

    coords = mesh.vert2['coord']
    pt_series = gpd.GeoSeries(
        gpd.points_from_xy(coords[:, 0], coords[:, 1])
    )

    shp_series = gpd.GeoSeries(shape)

    # fix: query one geometry at a time instead of passing the whole GeoSeries
    in_shp_idx = np.concatenate([
        pt_series.sindex.query(geom, predicate="intersects")
        for geom in shp_series.values
    ]).astype(int)

    in_shp_idx = np.unique(in_shp_idx)
    in_shp_idx = select_adjacent(mesh, in_shp_idx, num_layers=num_adjacent)

    return in_shp_idx

def plot_mesh_edge(msh_t_obj, ax=None, **kwargs):
    crd = msh_t_obj.vert2['coord']
    cnn = msh_t_obj.tria3['index']
    
    if ax == None:
        fig, ax = plt.subplots()
    ax.triplot(crd[:, 0], crd[:, 1], cnn, **kwargs)
    ax.set_aspect(1)
    return ax
    
def plot_mesh_vals(msh_t_obj, ax=None, colorbar=True, clim=None, **kwargs):
    crd = msh_t_obj.vert2['coord']
    cnn = msh_t_obj.tria3['index']
    val = msh_t_obj.value.flatten()
    
    if ax == None:
        fig, ax = plt.subplots()
    mappable = ax.tricontourf(crd[:, 0], crd[:, 1], cnn, val, **kwargs)
    if colorbar:
        if clim is not None:
            mappable.set_clim(*clim)
        cb = plt.colorbar(mappable)

    ax.set_aspect(1)

    return ax

# path to where the grid will be saved
savepath = './'
# datapath to the NOAA CUDEM files: 
datapath = './'
filesCUDEM = [f for f in listdir(datapath) if isfile(join(datapath, f))]

# from rater DEMs
rasters = [ocsmesh.Raster(p) for p in filesCUDEM]

## base shape
domain_crs = CRS.from_user_input('epsg:4326')

# we build the geometry object for our domain
p1xa, p1ya = -74.4, 42.2
p1xb, p1yb = -74.3, 40.3
p2x, p2y = -73, 38
p3x, p3y = -64, 41
p4x, p4y = -65.6, 46.3
p5x, p5y = -70, 44.5

p1a = geometry.Point(p1xa, p1ya)
p1b = geometry.Point(p1xb, p1yb)
p2 = geometry.Point(p2x, p2y)
p3 = geometry.Point(p3x, p3y)
p4 = geometry.Point(p4x, p4y)
p5 = geometry.Point(p5x, p5y)

pointsglobal = [p1a, p1b, p2, p3, p4, p5]

polyglobal = geometry.Polygon([[p.x, p.y] for p in pointsglobal])
polyglobal

# create the domain 

domain_bbox1 = polyglobal

domain_bboxBoF1 = box(-65.5, 44.8, -63.2, 45.5) 
domain_bboxBoF2 = box(-65.5, 44.8, -64.1, 46) 

domain_bbox2 = union(domain_bbox1, domain_bboxBoF1)
domain_bbox3 = union(domain_bbox2, domain_bboxBoF2)

PtGoM1 = Point(-65, 45.4).buffer(0.7)
domain_bbox4 = union(domain_bbox3, PtGoM1)

domain = domain_bbox4

base_shape = domain.buffer(0.01 * domain.area / domain.length)

## creates the geometry object (definition of the domain to be meshed)
geom = ocsmesh.Geom(
    deepcopy(rasters),
    zmin=None, 
    zmax=10,
    base_shape=base_shape,
    base_shape_crs=domain_crs
)

domain_poly = geom.get_multipolygon()
domain_poly
valid_domain = validation.make_valid(domain_poly) 
geom2 = ocsmesh.Geom(valid_domain, crs=4326)
geom2.msh_t()

# intermediary plot of the domains 
domains_list = [domain_bbox0, domain_bboxBoF1, domain_bbox1, domain_bbox2, domain_bboxBoF2, domain_bbox3, PtGoM1, domain_bbox4, PtGoM2, domain, valid_domain]

color = ['r', 'b', 'yellow', 'g', 'purple', 'cyan', 'cornflowerblue', 'pink', 'orange', 'k', 'lightgreen']

plt.figure()
ax = plt.gca()
for i in range(len(domains_list)):
    domain_tmp = domains_list[i]
    gpd.GeoSeries(domain_tmp).boundary.plot(ax=ax, color=color[i])

plt.figure(); ax=plt.gca()
gpd.GeoSeries(valid_domain).boundary.plot(ax=ax, color=color[i])


# we build the mesh grid:
target_size_min, target_size_max = 250, 5000 # in meters

# creates the hfun object
hfun = ocsmesh.Hfun(
    deepcopy(rasters),
    hmin=target_size_min,
    hmax=target_size_max,
    base_shape=base_shape,
    base_shape_crs=domain_crs,
)


# refines the grid around the level of 0m with a targe size of grid cell of 100m.
hfun.add_contour(
    level=0,
    target_size=target_size_min,
    expansion_rate= 0.001 
)

hfun.add_constant_value(
    value=target_size_min,
    lower_bound=0,
)

# creates the mesh
driver = ocsmesh.JigsawDriver(geom2, hfun, initial_mesh=False)

mesh = driver.run()

# plot
plot_mesh_edge(mesh.msh_t, lw=0.2)


# mesh boundaries 
mesh.interpolate(rasters, method='linear')
mesh.boundaries.auto_generate(-10)

mesh.boundaries.open()

# plot of the boundaries
mesh.boundaries.open().plot(color='b', label='Ocean')
plt.figure(figsize=(12,8)); ax1 = plt.gca()
mesh.boundaries.land().plot(ax=ax1, color='r', label='Land', lw=0.1)
mesh.boundaries.open().plot(ax=ax1, color='b', label='Ocean')
plt.figure(figsize=(12,8)); ax1 = plt.gca()
mesh.boundaries.open().plot(ax=ax1, color='b', label='Ocean')
mesh.boundaries.interior().plot(ax=ax1, color='g', label='Islands')
mesh.boundaries.land().plot(ax=ax1, color='r', label='Land')
plt.legend(loc=2)


# we define several areas of interest where the mesh will be higher resolution:
add_HR_NarragansettBay = True
if add_HR_NarragansettBay :
    # Narragansett Bay coordinates
    x1NarraBay, x2NarraBay = 2.7e5, 3.4e5
    y1NarraBay, y2NarraBay = 4.59e6, 4.65e6
        
    ax1 = plt.gca()
    
    ## a higher resolution over Narragansett Bay
    test_polygon_1 = geometry.Polygon(geometry.LineString([
        [x1NarraBay, y1NarraBay],
        [x2NarraBay, y1NarraBay],
        [x2NarraBay, y2NarraBay],
        [x1NarraBay, y2NarraBay],
    ]))
    
    gpd.GeoSeries(test_polygon_1).plot(ax=ax1, color='r', alpha=0.4)
    
    hfun2 = ocsmesh.Hfun(mesh)
    
    hfun3 = deepcopy(hfun2)
    hfun3.size_from_mesh()
    hfun4 = deepcopy(hfun3)

    # apply patch
    outils.get_verts_in_shape = _patched_get_verts_in_shape

    hfun4.add_patch(
        test_polygon_1,
        expansion_rate=0.01,  
        target_size=target_size_min
    )

    hfun4_msh_t = hfun4.msh_t()
    
    ax2 = plot_mesh_vals(hfun4_msh_t, cmap='RdYlGn_r')
    plot_mesh_edge(hfun4_msh_t, lw=0.2, color='g', ax=ax2)
    
    ## creates the 2nd mesh with the rectangular shape with increased resolution
    driver2 = ocsmesh.JigsawDriver(geom2, hfun4, initial_mesh=False)
    mesh2 = driver2.run()
    
    mesh2.interpolate(rasters, method='linear')
    mesh2.boundaries.auto_generate(-10)

    mesh = mesh2


# same for 3CRS focus sites:
add_HR_3CRSStudyAreas = True
target_size_min_3CRSareas = 25
if add_HR_3CRSStudyAreas:
    # PVD coordinates
    x1PVD, x2PVD = 2.96e5, 3.04e5
    y1PVD, y2PVD = 4.627e6, 4.64e6

    # Rockland coordinates
    x1RKL, x2RKL = 4.9e5, 4.94e5
    y1RKL, y2RKL = 4.88e6, 4.886e6

    # Bath coordinates
    x1BTH, x2BTH = 4.30e5, 4.36e5
    y1BTH, y2BTH = 4.859e6, 4.870e6

    # Galilee coordinates
    x1GAL, x2GAL = 2.88e5, 2.92e5
    y1GAL, y2GAL = 4.582e6, 4.589e6

    ax1 = plt.gca()
    
    test_polygon_area1b = geometry.Polygon(geometry.LineString([
        [x1BTHb, y1BTHb],
        [x2BTHb, y1BTHb],
        [x2BTHb, y2BTHb],
        [x1BTHb, y2BTHb],
    ]))
    
    test_polygon_area1 = geometry.Polygon(geometry.LineString([
        [x1BTH, y1BTH],
        [x2BTH, y1BTH],
        [x2BTH, y2BTH],
        [x1BTH, y2BTH],
    ]))
    
    test_polygon_area2 = geometry.Polygon(geometry.LineString([
        [x1GAL, y1GAL],
        [x2GAL, y1GAL],
        [x2GAL, y2GAL],
        [x1GAL, y2GAL],
    ]))
    test_polygon_area3 = geometry.Polygon(geometry.LineString([
        [x1PVD, y1PVD],
        [x2PVD, y1PVD],
        [x2PVD, y2PVD],
        [x1PVD, y2PVD],
    ]))
    test_polygon_area4 = geometry.Polygon(geometry.LineString([
        [x1RKL, y1RKL],
        [x2RKL, y1RKL],
        [x2RKL, y2RKL],
        [x1RKL, y2RKL],
    ]))
    
    gpd.GeoSeries(test_polygon_area1b).plot(ax=ax1, color='r', alpha=0.4)
    gpd.GeoSeries(test_polygon_area1).plot(ax=ax1, color='r', alpha=0.4)
    gpd.GeoSeries(test_polygon_area2).plot(ax=ax1, color='r', alpha=0.4)
    gpd.GeoSeries(test_polygon_area3).plot(ax=ax1, color='r', alpha=0.4)
    gpd.GeoSeries(test_polygon_area4).plot(ax=ax1, color='r', alpha=0.4)
    
    hfun2 = ocsmesh.Hfun(mesh)
    
    hfun3 = deepcopy(hfun2)
    hfun3.size_from_mesh()
    hfun4 = deepcopy(hfun3)

    # apply patch
    outils.get_verts_in_shape = _patched_get_verts_in_shape
    
    hfun4.add_patch(
        test_polygon_area1b,
        expansion_rate=0.5,
        target_size=target_size_min_3CRSareas_b
    )
        
    hfun4.add_patch(
        test_polygon_area1,
        expansion_rate=0.5, 
        target_size=target_size_min_3CRSareas
    )
    
    hfun4.add_patch(
        test_polygon_area2,
        expansion_rate=0.5, 
        target_size=target_size_min_3CRSareas
    )
    hfun4.add_patch(
        test_polygon_area3,
        expansion_rate=0.5,
        target_size=target_size_min_3CRSareas
    )
    hfun4.add_patch(
        test_polygon_area4,
        expansion_rate=0.5, 
        target_size=target_size_min_3CRSareas
    )
    
    hfun4_msh_t = hfun4.msh_t()
    
    ax2 = plot_mesh_vals(hfun4_msh_t, cmap='RdYlGn_r')
    plot_mesh_edge(hfun4_msh_t, lw=0.2, color='g', ax=ax2)
    
    driver3 = ocsmesh.JigsawDriver(geom2, hfun4, initial_mesh=False)
    mesh3 = driver3.run()
    
    mesh3.interpolate(rasters, method='linear')
    mesh3.boundaries.auto_generate(-10)

    mesh = mesh3


# we print the number of mesh elements and nodes
mesharr = mesh.elements.array()
meshnodes = mesh.nodes.coords()

print('Mesh number of: elements:', mesharr.shape, ', nodes:', meshnodes.shape)

# saves the grid file.
mesh.write(savepath + 'NE_mesh.2dm', format='2dm', overwrite=True)
mesh.write(savepath + 'NE_mesh.gr3', format='grd', overwrite=True)

