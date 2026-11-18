import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import cmocean 
import matplotlib.dates 
from scipy.stats import pearsonr
from pandas.tseries.offsets import MonthEnd

def find_nearest_gridpoint(lats, lons, lat0, lon0, field_test=None):
    """lats, lons are 2D"""
    dist2 = (lats - lat0) ** 2 + (lons - lon0) ** 2
    if field_test is not None:
        # Mask out gridpoints where field_test is NaN so they can't be selected
        dist2 = np.where(np.isnan(field_test), np.inf, dist2)            
    idx = np.unravel_index(np.nanargmin(dist2), dist2.shape)
    return idx

## 1) Datapaths
datapath_OSOM = './OSOM/'
datapath_allOceanModels = './'


# OSOM's grid is loaded separately
grid_OSOM = datapath_OSOM + './OSOM_grd.nc'
ds_OSOM_grd = xr.open_dataset(grid_OSOM)
lons = ds_OSOM_grd['lon_rho'].values
lats = ds_OSOM_grd['lat_rho'].values

## 2) Choices to make
#year_ofanalysiss = ['2021']
year_ofanalysiss = ['2021','2022']

station_choices = ['Newport_RI']
#station_choices = ['Newport_RI','Providence_RI']

savefiles = False
#savefiles = True

## 3) OSOM processing
for year_ofanalysis in year_ofanalysiss:
    for station_choice in station_choices:
        cnt0 = 1
        
        fname = 'OSOM_sln_zeta%s.nc' % (year_ofanalysis)

        ds = xr.open_dataset(datapath_OSOM + fname)
        
        if station_choice=='Newport_RI':
            lat0, lon0 = 41.50, -71.32
            
        if station_choice=='Portland_ME':
            lat0, lon0 = 43.65, -70.24

        if station_choice=='Providence_RI':
            lat0, lon0 = 41.80, -71.40
            
        if station_choice=='Boston_MA':
            lat0, lon0 = 42.35, -71.05
        
        idxx, idxy = find_nearest_gridpoint(lats, lons, lat0, lon0, field_test=ds.zeta[0,:,:].values)                
        
        print(fname, lons.shape, lats.shape, ds.zeta.shape, ds.zeta[:, :, :].shape)

        elev_tmp = ds.zeta[:, idxx, idxy].values
        time_tmp = ds.ocean_time[:].values
        
        if cnt0>1:
            elev = np.hstack((elev, elev_tmp))
            time = np.hstack((time, time_tmp))
        if cnt0==1:
            elev = elev_tmp
            time = time_tmp
            cnt0 = 2
        
        time = matplotlib.dates.date2num(time)
        time = matplotlib.dates.num2date(time)
        time = np.array(time)
        

        # because it is on a 1h30 time step we interpolate it on NOAA TG hourly time series
        time_TG = np.load(datapath_allOceanModels + './TG/time_stacked_TG_%s_%s.npy'%(year_ofanalysis, station_choice), allow_pickle=True)
        time_TG_datenum = matplotlib.dates.date2num(time_TG)
        time_datenum = matplotlib.dates.date2num(time)
        elev_interp = np.interp(time_TG_datenum, time_datenum, elev)
        
	# plot
        plt.figure(figsize=(12,4))
        plt.plot(time, elev)
        plt.plot(time_TG, elev_interp, lw=.5)
        plt.xlabel('Time'); plt.ylabel('Total sea level (m)'); plt.title('OSOM ' + station_choice)
        
        if savefiles:
            np.save(datapath_allOceanModels + 'time_stacked_OSOM_%s_%s_1h30.npy'%(year_ofanalysis, station_choice), time)
            np.save(datapath_allOceanModels + 'array_stacked_OSOM_twl_%s_%s_1h30.npy'%(year_ofanalysis, station_choice), elev)
            
            np.save(datapath_allOceanModels + 'time_stacked_OSOM_%s_%s_interp1hTGs.npy'%(year_ofanalysis, station_choice), time_TG)
            np.save(datapath_allOceanModels + 'array_stacked_OSOM_twl_%s_%s_interp1hTGs.npy'%(year_ofanalysis, station_choice), elev_interp) 

