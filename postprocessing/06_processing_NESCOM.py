import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import cmocean 
import matplotlib.dates 
import datetime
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
datapath_NESCOM = './NESCOM/'
datapath_allOceanModels = './'

## 2) Choices to make
year_ofanalysiss = ['2025']
#year_ofanalysiss = ['2021','2022','2023','2024','2025']

station_choices = ['Newport_RI']
#station_choices = ['Newport_RI','Portland_ME','Providence_RI','Boston_MA']

savefiles = False
#savefiles = True

## 3) NESCOM processing
for year_ofanalysis in year_ofanalysiss:
    for station_choice in station_choices:

        fname = 'run_%s/outputs/run_NE_%s_elev.npz' % (year_ofanalysis, year_ofanalysis)
        
        ds = np.load(datapath_NESCOM + fname)
        
        if station_choice=='Newport_RI':
            idx_Stat = 10 # Newport, RI
            lat0, lon0 = 41.50, -71.32
            
        if station_choice=='Portland_ME':
            idx_Stat = 11 # Portland, ME
            lat0, lon0 = 43.65, -70.24
        
        if station_choice=='Providence_RI':
            idx_Stat = 12 # Providence, RI
            lat0, lon0 = 41.80, -71.40
            
        if station_choice=='Boston_MA':
            idx_Stat = 1 # Boston, MA
            lat0, lon0 = 42.35, -71.05

        time = ds['time']
        elev = ds['elev'][:, idx_Stat]

        print(fname, time.shape, elev.shape)
        
        time = matplotlib.dates.num2date(time)
        time = np.array(time)

	# plot
        plt.figure(figsize=(12,4))
        plt.plot(time, elev)
        plt.xlabel('Time'); plt.ylabel('Total sea level (m)'); plt.title('NESCOM' + station_choice)
        
        if savefiles:
            np.save(datapath_allOceanModels + 'time_stacked_NESCOM_%s_%s.npy'%(year_ofanalysis, station_choice), time)
            np.save(datapath_allOceanModels + 'array_stacked_NESCOM_twl_%s_%s.npy'%(year_ofanalysis, station_choice), elev)

