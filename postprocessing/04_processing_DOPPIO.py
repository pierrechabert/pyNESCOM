import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import utide
import cmocean 
import matplotlib.dates 
from scipy.stats import pearsonr

def find_nearest_gridpoint(lats, lons, lat0, lon0, field_test=None):
    """lats, lons are 2D"""
    dist2 = (lats - lat0) ** 2 + (lons - lon0) ** 2
    if field_test is not None:
        # Mask out gridpoints where field_test is NaN so they can't be selected
        dist2 = np.where(np.isnan(field_test), np.inf, dist2)            
    idx = np.unravel_index(np.nanargmin(dist2), dist2.shape)
    return idx

## 1) Datapaths
datapath_DOPPIO = './DOPPIO/data/'
datapath_allOceanModels = './'
# from  https://tds.marine.rutgers.edu/thredds/catalog/roms/doppio/catalog.html?dataset=DopAnV3R3-ini2007_da_history

## 2) Choices to make

year_ofanalysiss = ['2021']
#year_ofanalysiss = ['2021','2022','2023','2024']

station_choices = ['Newport_RI']
#station_choices = ['Newport_RI','Portland_ME','Boston_MA']

savefiles = False
#savefiles = True

## 3) DOPPIO processing
for year_ofanalysis in year_ofanalysiss:
    for station_choice in station_choices:

        for mm in range(1,12+1):
        #for mm in range(1,4):
            fname = 'doppio_zeta_hourly_%s_%02d.nc' % (year_ofanalysis, mm)

            ds = xr.open_dataset(datapath_DOPPIO + fname)
            lons, lats = ds.lon_rho.values, ds.lat_rho.values
    
            if station_choice=='Newport_RI':
                lat0, lon0 = 41.50, -71.32
                
            if station_choice=='Portland_ME':
                lat0, lon0 = 43.65, -70.24

            if station_choice=='Providence_RI':
                lat0, lon0 = 41.80, -71.40
                
            if station_choice=='Boston_MA':
                lat0, lon0 = 42.35, -71.05
            
            idxx, idxy = find_nearest_gridpoint(lats, lons, lat0, lon0, field_test=ds.zeta[0,:,:].values)

            print(ds.lon_rho.shape, ds.lat_rho.shape, ds.zeta.shape, ds.ocean_time.shape)
            
            print(lon0, lat0, ds.lon_rho[idxx, idxy].values, ds.lat_rho[idxx, idxy].values, np.mean(ds.zeta[:, idxx, idxy].values))
            
            elev_tmp = ds.zeta[:, idxx, idxy].values
            time_tmp = ds.ocean_time[:].values
            if mm==1:
                elev = elev_tmp
                time = time_tmp
            if mm>1:
                elev = np.hstack((elev, elev_tmp))
                time = np.hstack((time, time_tmp))

        time = matplotlib.dates.date2num(time)
        time = matplotlib.dates.num2date(time)
        time = np.array(time)
        
        # plot 
        plt.figure(figsize=(12,4))
        plt.plot(time, elev)
        plt.xlabel('Time'); plt.ylabel('Total sea level (m)'); plt.title('DOPPIO ' + station_choice)

        if savefiles:
            np.save(datapath_allOceanModels + 'time_stacked_DOPPIO_%s_%s.npy'%(year_ofanalysis, station_choice), time)
            np.save(datapath_allOceanModels + 'array_stacked_DOPPIO_twl_%s_%s.npy'%(year_ofanalysis, station_choice), elev)

