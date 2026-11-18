import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import utide
import cmocean 
import matplotlib.dates 

'''
This script exports tide gauges time series for a year and station 
of interest, from already downloaded tide gauge. The export is made
to match the exports of other models.
'''

## 1) Datapaths
datapathTG_2000_2024 = './TideGauges_2000_2024/'
datapathTG_2025 = './TideGauges_2025/'
datapath_allOceanModels = './TG/'

## 2) Choices to make
year_ofanalysiss = ['2021']
#year_ofanalysiss = ['2021','2022','2023','2024','2025']

station_choices = ['Newport_RI']
#station_choices = ['Newport_RI','Portland_ME','Providence_RI','Boston_MA']

savefiles = False
#savefiles = True

## 3) NOAA Tide Gauges processing
for year_ofanalysis in year_ofanalysiss:
    for station_choice in station_choices:
        
        datapathTG = datapathTG_2000_2024
        if year_ofanalysis=='2025':
            datapathTG = datapathTG_2025
        
        ds_TG = pd.read_parquet(datapathTG + station_choice + '.gz', engine='pyarrow')
        time_TG, elev_TG = ds_TG.date_time[:].values, ds_TG.value[:]

        year = int(year_ofanalysis)
        t1, t2 = np.datetime64('%s-01-01' %(year)), np.datetime64('%s-01-01' %(year+1))
        idx_t1, idx_t2 = np.searchsorted(time_TG, t1), np.searchsorted(time_TG, t2)
        if idx_t2==time_TG.shape[0]:
            idx_t2 -= 1
            
        if station_choice=='Newport_RI':
            diff_MLLW_NAVD88_datums = 2.04 * 0.3048   #in meters
            lat0, lon0 = 41.50, -71.32
                
        if station_choice=='Portland_ME':
            diff_MLLW_NAVD88_datums = 5.26 * 0.3048   #in meters
            lat0, lon0 = 43.65, -70.24
        
        if station_choice=='Providence_RI':
            diff_MLLW_NAVD88_datums = 2.47 * 0.3048   #in meters
            lat0, lon0 = 41.80, -71.40 
                
        if station_choice=='Boston_MA':
            diff_MLLW_NAVD88_datums = 5.51 * 0.3048   #in meters
            lat0, lon0 = 42.35, -71.05
        

        print('Time NOAA Tide Gauges:', time_TG[idx_t1], time_TG[idx_t2], time_TG[idx_t1: idx_t2].shape)
        
        elev_TG = elev_TG[idx_t1: idx_t2]
        time_TG = time_TG[idx_t1: idx_t2]
        
        time_TG = matplotlib.dates.date2num(time_TG)
        time_TG = matplotlib.dates.num2date(time_TG)
        time_TG = np.array(time_TG)
        
        elev_TG -= diff_MLLW_NAVD88_datums
        
	# plot
        plt.figure(figsize=(12,4));
        plt.plot(time_TG, elev_TG)
        plt.xlabel('Time'); plt.ylabel('Total sea level (m)'); plt.title('NOAA Tide Gauge ' + station_choice)
        
        if savefiles:
            np.save(datapath_allOceanModels + 'time_stacked_TG_%s_%s.npy'%(year_ofanalysis, station_choice), time_TG)
            np.save(datapath_allOceanModels + 'array_stacked_TG_twl_%s_%s.npy'%(year_ofanalysis, station_choice), elev_TG)

