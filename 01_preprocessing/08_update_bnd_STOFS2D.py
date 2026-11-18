import matplotlib.pyplot as plt
import numpy as np
from pylib import *
import xarray as xr
import datetime
import pandas as pd


def closest_indices(lons, lats, lon_EastCoast, lat_EastCoast, is1Darray=False):

    if is1Darray==False:
        idx_lon_EastCoast, idx_lat_EastCoast = np.zeros((lon_EastCoast.shape[0]), dtype=np.int32), np.zeros((lon_EastCoast.shape[0]), dtype=np.int32)
        
        for i in range(lon_EastCoast.shape[0]):
            lon0, lat0 = lon_EastCoast[i], lat_EastCoast[i]
            
            # Compute distance squared (to avoid unnecessary sqrt computation)
            dist_sq = (lons - lon0)**2 + (lats - lat0)**2
            
            # Get the index of the minimum distance
            min_idx = np.unravel_index(np.argmin(dist_sq), dist_sq.shape)
        
            idx_lon_EastCoast[i], idx_lat_EastCoast[i] = int(min_idx[0]), int(min_idx[1])
            
            toreturn = idx_lon_EastCoast, idx_lat_EastCoast
            
    if is1Darray==True:
        idx_EastCoast = np.zeros((lon_EastCoast.shape[0]), dtype=np.int32)
        
        for i in range(lon_EastCoast.shape[0]):
            lon0, lat0 = lon_EastCoast[i], lat_EastCoast[i]
            
            # Compute distance squared (to avoid unnecessary sqrt computation)
            dist_sq = (lons - lon0)**2 + (lats - lat0)**2
            
            # Get the index of the minimum distance
            min_idx = np.unravel_index(np.argmin(dist_sq), dist_sq.shape)
        
            idx_EastCoast[i] = int(min_idx[0])
            
            toreturn = idx_EastCoast
            
    return(toreturn)


def stofs2d_filenames(day, cycle_hour):
    """Return the elevation and velocity file names for a given day and cycle."""
    prefix = '%s_stofs_2d_glo.t%02dz.fields.cwl' % (day.strftime('%Y%m%d'), cycle_hour)
    return prefix + '.nc', prefix + '.vel.nc'


def read_boundary_chunk(day, cycle_hour):
    """Read one STOFS2D cycle and extract time, zeta, u, v at the open-boundary nodes."""
    fname, fname_uv = stofs2d_filenames(day, cycle_hour)

    with xr.open_dataset(datapath_bndfrc + fname) as ds, \
         xr.open_dataset(datapath_bndfrc + fname_uv) as ds_uv:

        idx_bndy = closest_indices(ds.x.values, ds.y.values,
                                   lons_bndy[0], lats_bndy[0], is1Darray=True)
        idx_bndy_uv = closest_indices(ds_uv.x.values, ds_uv.y.values,
                                      lons_bndy[0], lats_bndy[0], is1Darray=True)

        time = ds.time.values
        zeta = ds.zeta.values[:, idx_bndy]
        velx = ds_uv.horizontalVelX.values[:, idx_bndy_uv]
        vely = ds_uv.horizontalVelY.values[:, idx_bndy_uv]

        print('    %s  shapes %s %s  mean zeta %.7f, nan(zeta) %i, mean velX %.7f'
              % (fname_uv, ds.zeta.shape, ds_uv.horizontalVelX.shape,
                 np.nanmean(zeta), np.isnan(zeta).sum(), np.nanmean(velx)))

    return time, zeta, velx, vely


# datapath where elev2D.th.nc and uv3D.th.nc are
rundirpath = './'

# datapath where STOFS2D files are
datapath_bndfrc = './STOFS2D/'

# we get the boundary nodes locations from the child grid:
hgrid = read(rundirpath + '/hgrid.gr3')
lons_bndy, lats_bndy = hgrid.x[hgrid.iobn], hgrid.y[hgrid.iobn]
bndy = np.linspace(1, lons_bndy[0].shape[0], lons_bndy[0].shape[0])
print(lons_bndy.shape, lats_bndy.shape)

# path location of the run_2025
rundirpath = './'
start_date = '2025-01-01'
end_date = '2025-12-31'

# time information
end_date = pd.Timestamp(end_date) + pd.Timedelta(days=1)
time_step = 3600 # in seconds

# loop to build the elev2D and uv3D from STOFS2D
# Each chunk is a (time, zeta, velX, velY) tuple of arrays with time as first axis.
chunks = []

for day in pd.date_range(start_date, end_date, freq='D'):
    print(day.strftime('%Y-%m-%d'))

    for cycle_hour in CYCLE_HOURS:
        chunk = read_boundary_chunk(day, cycle_hour)

        # 1) Very first file: keep only its last record (initial time, t = 0).
        if not chunks:
            chunk = tuple(a[-1:] for a in chunk)

        # 2) Every other file: keep all 6 hourly records.
        chunks.append(chunk)

    # 3) Last day: add the first 5 hourly records of the next day's 00z cycle.
    if day == pd.Timestamp(end_date):
        print('end date, we add the last 5 hours')
        chunk = read_boundary_chunk(day + pd.Timedelta(days=1), 0)
        chunks.append(tuple(a[:-1] for a in chunk))


# Time in seconds since the start, one record per hour.
time_since0ss = np.arange(len(timess), dtype='float64') * time_step 

# we add a bias from initial simulations compared to TG (NAVD88) while STOFS2D frc is (MSL) vertical datum.
biasTG = -0.06
if add_bias_TG_NAVD88:
    zetas -= biasTG

# we build the zetas (= elev2D) array as required natively by schism
zetas = zetas[:, :, np.newaxis, np.newaxis]

# we build the uv3D as formatted for SCHISM uv3D.th.nc, the 0 axis is 0 velocities
uv3D_corr_time_series = np.zeros((time_since0ss.shape[0], horizontalVelXs.shape[1], 2, 2))

# 3 rd axis is a replicate
uv3D_corr_time_series[:, :, 0, 0] = horizontalVelXs
uv3D_corr_time_series[:, :, 1, 0] = horizontalVelXs
uv3D_corr_time_series[:, :, 0, 1] = horizontalVelYs
uv3D_corr_time_series[:, :, 1, 1] = horizontalVelYs


# *_INI are copies of the initial files that will be replaced/erased later.
ds_elev2D = xr.open_dataset(rundirpath + 'elev2D_INI.th.nc')
ds_uv3D = xr.open_dataset(rundirpath + 'uv3D_INI.th.nc')
ds_elev2D_INI = xr.open_dataset(rundirpath + 'elev2D_INI.th.nc')

# we export these new elev2D and uv3D in the schism-native files:
# create new dataset with different dimensions/values
ds_elev2D_updated = xr.Dataset(
    data_vars={
        'time_series': (
            ['time', 'nOpenBndNodes', 'nLevels', 'nComponents'],
            zetas,
        ),
        'time_step': (
            ['one'],
            np.array([time_step]),
            {'long_name': 'time step (sec)'}
        ),
    },
    coords={
        'time': ('time', time_since0ss, {'long_name': 'time (sec)'}),
        'one': np.array([1])})


# copy global attributes from original
ds_elev2D_updated.attrs = ds_elev2D.attrs.copy()

# copy variable attributes
for var in ds_elev2D_updated.data_vars:
    if var in ds_elev2D:
        print(var, ds_elev2D[var].attrs)
        ds_elev2D_updated[var].attrs = ds_elev2D[var].attrs



ds_elev2D_updated.attrs['dims'] = np.array([
    zetas.shape[1],   # nOpenBndNodes
    zetas.shape[2],   # nLevels
    zetas.shape[3],   # nComponents
    1,                # one
    zetas.shape[0],   # time
])

ds_elev2D_updated.to_netcdf(rundirpath + 'elev2D_updated.th.nc')
# then in rundirpath, do:
# rm elev2D.th.nc
# cp elev2D_updated.th.nc elev2D.th.nc


# same for uv3D: create new dataset with different dimensions/values
ds_uv3D_updated = xr.Dataset(
    data_vars={
        'time_series': (
            ['time', 'nOpenBndNodes', 'nLevels', 'nComponents'],
            uv3D_corr_time_series,
        ),
        'time_step': (
            ['one'],
            np.array([time_step]),
            {'long_name': 'time step (sec)'}
        ),
    },
    coords={
        'time': ('time', time_since0ss, {'long_name': 'time (sec)'}),
        'one': np.array([1])})


# copy global attributes from original
ds_uv3D_updated.attrs = ds_uv3D.attrs

# copy variable attributes
for var in ds_uv3D_updated.data_vars:
    if var in ds_uv3D:
        ds_uv3D_updated[var].attrs = ds_uv3D[var].attrs


ds_uv3D_updated.attrs['dims'] = np.array([
    uv3D_corr_time_series.shape[1],   # nOpenBndNodes
    uv3D_corr_time_series.shape[2],   # nLevels
    uv3D_corr_time_series.shape[3],   # nComponents
    1,                # one
    uv3D_corr_time_series.shape[0],   # time
])

ds_uv3D_updated.to_netcdf(rundirpath + 'uv3D_updated.th.nc')

# then in rundirpath, do:
# rm uv3D.th.nc
# cp uv3D_updated.th.nc uv3D.th.nc

