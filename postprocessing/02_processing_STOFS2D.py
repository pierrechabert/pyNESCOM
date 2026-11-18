import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import utide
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
datapath_STOFS2D = './STOFS2D/'
datapath_allOceanModels = './'

## 2) Choices to make
year_ofanalysiss = ['2021']
#year_ofanalysiss = ['2021','2022','2023','2024','2025']

station_choices = ['Newport_RI']
#station_choices = ['Newport_RI','Portland_ME','Providence_RI','Boston_MA']

savefiles = False
#savefiles = True

## 3) STOFS2D processing
for year_ofanalysis in year_ofanalysiss:
    for station_choice in station_choices:
        cnt0 = 1

        for mm in range(1,12+1):
            # to get the last day of the month:
            dte_tmp = '%s%02d' % (year_ofanalysis, mm)
            dte_tmp2 = pd.to_datetime(dte_tmp, format="%Y%m") + MonthEnd(0)
            last_day_month = dte_tmp2.day
            
            for dd in range(1, last_day_month+1):   
                for hh in [0, 6, 12, 18]:
                    fname = '%s%02d%02d_stofs_2d_glo.t%02dz.fields.cwl.nc' % (year_ofanalysis, mm, dd, hh)
                    if year_ofanalysis=='2021' and mm==8 and dd==25:
                        fname = '%s%02d%02d_stofs_2d_glo.t%02dz.fields.cwl.nc' % (year_ofanalysis, mm, dd-1, hh)

                    ds = xr.open_dataset(datapath_STOFS2D + fname)
                    lons, lats = ds.x.values, ds.y.values
                    
                    if station_choice=='Newport_RI':
                        lat0, lon0 = 41.50, -71.32
                        
                    if station_choice=='Portland_ME':
                        lat0, lon0 = 43.65, -70.24
            
                    if station_choice=='Providence_RI':
                        lat0, lon0 = 41.80, -71.40
                        
                    if station_choice=='Boston_MA':
                        lat0, lon0 = 42.35, -71.05
        
                    idxx = find_nearest_gridpoint(lats, lons, lat0, lon0, field_test=ds.zeta[0, :].values)[0]               
                    print(fname, lons.shape, lats.shape, ds.zeta.shape, lat0, lon0, lats[idxx], lons[idxx])

                    elev_tmp = ds.zeta[:, idxx].values
                    time_tmp = ds.time[:].values
                    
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
        
        # plot
	plt.figure(figsize=(12,4))
        plt.plot(time, elev)
        plt.xlabel('Time'); plt.ylabel('Total sea level (m)'); plt.title('STOFS2D ' + station_choice)
        
        if savefiles:
            np.save(datapath_allOceanModels + 'time_stacked_STOFS2D_%s_%s.npy'%(year_ofanalysis, station_choice), time)
            np.save(datapath_allOceanModels + 'array_stacked_STOFS2D_twl_%s_%s.npy'%(year_ofanalysis, station_choice), elev)
