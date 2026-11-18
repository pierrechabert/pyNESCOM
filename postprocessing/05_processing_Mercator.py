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
datapath_Mercator = './cmems_mod_glo_phy_anfc/'
datapath_allOceanModels = './'
# from Mercator dataset : dataset_id = "cmems_mod_glo_phy_anfc_0.083deg_PT1H-m"
# from https://data.marine.copernicus.eu/product/GLOBAL_ANALYSISFORECAST_PHY_001_024/services

## 2) Choices to make
year_ofanalysiss = ['2025']
#year_ofanalysiss = ['2022','2023','2024','2025']

station_choices = ['Newport_RI']
#station_choices = ['Newport_RI','Portland_ME','Boston_MA']

savefiles = False
#savefiles = True

## 3) MERCATOR processing
for year_ofanalysis in year_ofanalysiss:
    for station_choice in station_choices:
        cnt0 = 1
        
	# dataset starts in June 2022
        mm0 = 1
        if year_ofanalysis=='2022':
            mm0 = 6

        for mm in range(mm0,12+1):
            # to get the last day of the month:
            dte_tmp = '%s%02d' % (year_ofanalysis, mm)
            dte_tmp2 = pd.to_datetime(dte_tmp, format="%Y%m") + MonthEnd(0)
            last_day_month = dte_tmp2.day
            
            for dd in range(1, last_day_month+1):   
                fname = 'cmems_mod_glo_phy_anfc_%s/subset_%s-%02d-%02d.nc' % (year_ofanalysis, year_ofanalysis, mm, dd)

                ds = xr.open_dataset(datapath_Mercator + fname)
                lons0, lats0 = ds.longitude.values, ds.latitude.values
                lons, lats = np.meshgrid(lons0, lats0)
                
                if station_choice=='Newport_RI':
                    lat0, lon0 = 41.50, -71.32
                    
                if station_choice=='Portland_ME':
                    lat0, lon0 = 43.65, -70.24
    
                if station_choice=='Providence_RI':
                    lat0, lon0 = 41.80, -71.40
                    
                if station_choice=='Boston_MA':
                    lat0, lon0 = 42.35, -71.05
                
                idxx, idxy = find_nearest_gridpoint(lats, lons, lat0, lon0, field_test=ds.zos[0, 0,:,:].values)                
                print(fname, lons.shape, lats.shape, ds.zos.shape, ds.zos[:-1, 0, :, :].shape)
    
                elev_tmp = ds.zos[:-1, 0, idxx, idxy].values
                time_tmp = ds.time[:-1].values
                
                if cnt0>1:
                    elev_res = np.hstack((elev_res, elev_tmp))
                    time = np.hstack((time, time_tmp))
                if cnt0==1:
                    elev_res = elev_tmp
                    time = time_tmp
                    cnt0 = 2

        time = matplotlib.dates.date2num(time)
        time = matplotlib.dates.num2date(time)
        time = np.array(time)

        # plot: Mercator does not have tides, this is directly the non-tidal residual sea level
        plt.figure(figsize=(12,4))
        plt.plot(time, elev_res)
        plt.xlabel('Time'); plt.ylabel('Non-tidal residual sea level (m)'); plt.title('Mercator ' + station_choice)

        if savefiles:
            np.save(datapath_allOceanModels + 'time_stacked_Mercator_%s_%s.npy'%(year_ofanalysis, station_choice), time)
            np.save(datapath_allOceanModels + 'array_stacked_Mercator_%s_%s.npy'%(year_ofanalysis, station_choice), elev_res)

