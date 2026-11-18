import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cmocean 
import cartopy
from cartopy import crs as ccrs, feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.axes as maxes
from pylib import read_schism_hgrid, read
from scipy.interpolate import griddata
from matplotlib import colors
import matplotlib.tri as mtri
import datetime
import matplotlib
import matplotlib.colors as mcolors

def plot(x, y, z, u=None, v=None, title=None, gd=None, levels=None, plotonly=False, ax=None, cbarticks=None):
    
    if levels is None:
        levels = np.linspace(-.1, .1, 21)
        cbarticks = [-.1, -.05, 0, .05, .1]
    cmap = cmocean.cm.balance

    n_x, n_y = 100, 100

    if plotonly==False:
        lon_min, lon_max, lat_min, lat_max = x.min(), x.max(), y.min(), y.max()
        
        print(lon_min, lon_max, lat_min, lat_max)
        
        X = np.linspace(lon_min, lon_max, n_x)
        Y = np.linspace(lat_min, lat_max, n_y)
        XX, YY = np.meshgrid(X, Y)
        
        ZZz = griddata((x.ravel(), y.ravel()), z.ravel(), (XX.ravel(), YY.ravel()))
        if u is not None:
            ZZu = griddata((x, y), u, (XX.ravel(), YY.ravel()))
            ZZv = griddata((x, y), v, (XX.ravel(), YY.ravel()))
            
            SPEED = np.sqrt(ZZu**2 + ZZv**2)
        
        ZZz = ZZz.reshape(XX.shape)
        if u is not None:
            ZZu = ZZu.reshape(XX.shape)
            ZZv = ZZv.reshape(XX.shape)
            SPEED = SPEED.reshape(XX.shape)
            
        ZZz[ZZz>.5] = np.nan
        if u is not None:
            ZZz[np.abs(ZZu)>.5] = np.nan
            ZZz[np.abs(ZZv)>.5] = np.nan
        condmask = np.isnan(ZZz)
        ZZzm = np.ma.masked_where(condmask, ZZz)
        if u is not None:
            ZZum = np.ma.masked_where(condmask, ZZu)
            ZZvm = np.ma.masked_where(condmask, ZZv)
            SPEEDm = np.ma.masked_where(condmask, SPEED)
            
            ZZum = np.ma.masked_where(condmask, ZZu).filled(0)
            ZZvm = np.ma.masked_where(condmask, ZZv).filled(0)
    
        # --- mask your regular grid using the mesh itself, no polygon needed ---
        tri_idx = trifinder(XX.ravel(), YY.ravel()).reshape(XX.shape)
        in_domain = tri_idx >= 0     # -1 = outside the mesh entirely (land, islands, out of domain)
    
        if u is not None:
            ZZum2 = np.ma.masked_where(~in_domain | np.isnan(ZZum), ZZum)
            ZZvm2 = np.ma.masked_where(~in_domain | np.isnan(ZZvm), ZZvm)
        ZZzm2 = np.ma.masked_where(~in_domain | np.isnan(ZZzm), ZZzm)
        
        XX2 = np.ma.masked_where(~in_domain | np.isnan(XX), XX)
        YY2 = np.ma.masked_where(~in_domain | np.isnan(YY), YY)

    if plotonly==True:
        XX, YY, ZZzm2 = x, y, z
        XX2, YY2 = XX.reshape((n_x, n_y)), YY.reshape((n_x, n_y))
        ZZum, ZZvm = u, v
        ZZum2, ZZvm2 = u, v


    if ax==None:
        plt.figure(figsize=(10,10))
        ax = plt.subplot(1,1,1, projection=ccrs.PlateCarree())
    plt.title(title)
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=.5, color='gray', linewidth=1)
    gl.right_labels = False; gl.top_labels = False
    gl.yformatter = LATITUDE_FORMATTER
    ax.coastlines(resolution='10m', color='black', linewidth=1)
    ax.add_feature(cfeature.LAND, facecolor='lightgray', zorder=3)

    cm = plt.contourf(XX2, YY2, ZZzm2, levels=levels, extend='both', cmap=cmap)

    if u is not None:
        q = plt.quiver(XX2[::3], YY2[::3], ZZum2[::3], ZZvm2[::3], scale=3)
    
        ax.quiverkey(
            q, X=0.9, Y=0.1,        # position in AXES coordinates (0-1), here top-right, just above plot
            U=0.1,                    # the reference vector magnitude (1 m/s here)
            label='0.1 m s$^{-1}$',
        )
        
        strm = ax.streamplot(
            XX2, YY2, ZZum2, ZZvm2, color='orange')#density=3,arrowsize=1,transform=ccrs.PlateCarree())

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", axes_class=maxes.Axes, pad=0.1)
    cbar = plt.colorbar(cm, cax=cax, label='SSH (m)')   
    if cbarticks is not None:
        cbar.set_ticks(cbarticks)    

    ax.set_extent([XX2.min(), XX2.max(), YY2.min(), YY2.max()])
    return()


### we load the NESCOM grid to get the boundary of the domain:
gd = read_schism_hgrid('./hgrid.gr3')

xlim1, xlim2 = gd.x.min(), gd.x.max()
ylim1, ylim2 = gd.y.min(), gd.y.max()

xlims = [xlim1, xlim2, ylim1, ylim2]


### we build a 100x100 grid over NESCOM domain
lon_min, lon_max, lat_min, lat_max = xlim1, xlim2, ylim1, ylim2

X = np.linspace(lon_min, lon_max, n_x)
Y = np.linspace(lat_min, lat_max, n_y)
XX, YY = np.meshgrid(X, Y)


### load STOFS2D file one day

STOFS2D_zeta_DAY = []
STOFS2D_u_DAY = []
STOFS2D_v_DAY = []

for i in ['06','12','18','00']:
    if i!='00':
        ds_avg_STOFS2D_DAY = xr.open_dataset('./STOFS2D/%s_stofs_2d_glo.t%sz.fields.cwl.nc' % (daystr,i))
        ds_avg_STOFS2D_DAYuv = xr.open_dataset('./STOFS2D/%s_stofs_2d_glo.t%sz.fields.cwl.vel.nc' % (daystr,i))
    if i=='00':
        ds_avg_STOFS2D_DAY = xr.open_dataset('./STOFS2D/%s_stofs_2d_glo.t%sz.fields.cwl.nc' % (daystr_p1,i))
        ds_avg_STOFS2D_DAYuv = xr.open_dataset('./STOFS2D/%s_stofs_2d_glo.t%sz.fields.cwl.vel.nc' % (daystr_p1,i))

    
    # remove nans for triangulation
    STOFS2D_x0 = ds_avg_STOFS2D_DAY.x.values
    STOFS2D_y0 = ds_avg_STOFS2D_DAY.y.values
    STOFS2D_zeta0 = np.nanmean(ds_avg_STOFS2D_DAY.zeta.values, axis=0)
    STOFS2D_u0 = np.nanmean(ds_avg_STOFS2D_DAYuv.horizontalVelX.values, axis=0)
    STOFS2D_v0 = np.nanmean(ds_avg_STOFS2D_DAYuv.horizontalVelY.values, axis=0)
    print(ds_avg_STOFS2D_DAY.time.values)
    
    STOFS2D_x = STOFS2D_x0[(~np.isnan(STOFS2D_x0))&(~np.isnan(STOFS2D_y0))&(~np.isnan(STOFS2D_zeta0))]
    STOFS2D_y = STOFS2D_y0[(~np.isnan(STOFS2D_x0))&(~np.isnan(STOFS2D_y0))&(~np.isnan(STOFS2D_zeta0))]
    STOFS2D_zeta = STOFS2D_zeta0[(~np.isnan(STOFS2D_x0))&(~np.isnan(STOFS2D_y0))&(~np.isnan(STOFS2D_zeta0))]
    STOFS2D_u = STOFS2D_u0[(~np.isnan(STOFS2D_x0))&(~np.isnan(STOFS2D_y0))&(~np.isnan(STOFS2D_zeta0))]
    STOFS2D_v = STOFS2D_v0[(~np.isnan(STOFS2D_x0))&(~np.isnan(STOFS2D_y0))&(~np.isnan(STOFS2D_zeta0))]

    STOFS2D_zeta2 = griddata((STOFS2D_x, STOFS2D_y), STOFS2D_zeta, (NESCOM_x, NESCOM_y))
    STOFS2D_u2 = griddata((STOFS2D_x, STOFS2D_y), STOFS2D_u, (NESCOM_x, NESCOM_y))
    STOFS2D_v2 = griddata((STOFS2D_x, STOFS2D_y), STOFS2D_v, (NESCOM_x, NESCOM_y))

    STOFS2D_zeta_DAY.append(STOFS2D_zeta2)
    STOFS2D_u_DAY.append(STOFS2D_u2)
    STOFS2D_v_DAY.append(STOFS2D_v2)

STOFS2D_zeta_DAY = np.nanmean(np.stack(STOFS2D_zeta_DAY), axis=0)
STOFS2D_u_DAY = np.nanmean(np.stack(STOFS2D_u_DAY), axis=0)
STOFS2D_v_DAY = np.nanmean(np.stack(STOFS2D_v_DAY), axis=0)
print(STOFS2D_zeta_DAY.shape)



### we load one day of NESCOM out2d elevation
idxdd = day_of_year

NESCOM_zeta_avg = []
NESCOM_hVelX_avg, NESCOM_hVelY_avg = [], []
ds_avg_NESCOM_tmp = xr.open_dataset('./outputs/out2d_%s.nc' % (date_year, idxdd))
ds_avg_NESCOM_tmpX = xr.open_dataset('./horizontalVelX_%s.nc' % (date_year, idxdd))
ds_avg_NESCOM_tmpY = xr.open_dataset('./horizontalVelY_%s.nc' % (date_year, idxdd))

idxhh = 0
#print(ds_avg_NESCOM_tmp.time[idxhh].values)
print(ds_avg_NESCOM_tmp.time[:].values)

# remove nans for triangulation
NESCOM_x0 = ds_avg_NESCOM_tmp.SCHISM_hgrid_node_x.values
NESCOM_y0 = ds_avg_NESCOM_tmp.SCHISM_hgrid_node_y.values
NESCOM_zeta0 = np.nanmean(ds_avg_NESCOM_tmp.elevation[:,:].values, axis=0)
NESCOM_hVelX0 = np.nanmean(ds_avg_NESCOM_tmpX.horizontalVelX[:,:,0].values, axis=0)
NESCOM_hVelY0 = np.nanmean(ds_avg_NESCOM_tmpY.horizontalVelY[:,:,0].values, axis=0)

print(NESCOM_x0.shape, NESCOM_y0.shape, NESCOM_zeta0.shape)

NESCOM_x = NESCOM_x0[(~np.isnan(NESCOM_x0))&(~np.isnan(NESCOM_y0))&(~np.isnan(NESCOM_hVelX0))&(~np.isnan(NESCOM_hVelY0))&(~np.isnan(NESCOM_zeta0))]
NESCOM_y = NESCOM_y0[(~np.isnan(NESCOM_x0))&(~np.isnan(NESCOM_y0))&(~np.isnan(NESCOM_hVelX0))&(~np.isnan(NESCOM_hVelY0))&(~np.isnan(NESCOM_zeta0))]
NESCOM_hVelX = NESCOM_hVelX0[(~np.isnan(NESCOM_x0))&(~np.isnan(NESCOM_y0))&(~np.isnan(NESCOM_hVelX0))&(~np.isnan(NESCOM_hVelY0))&(~np.isnan(NESCOM_zeta0))]
NESCOM_hVelY = NESCOM_hVelY0[(~np.isnan(NESCOM_x0))&(~np.isnan(NESCOM_y0))&(~np.isnan(NESCOM_hVelX0))&(~np.isnan(NESCOM_hVelY0))&(~np.isnan(NESCOM_zeta0))]
NESCOM_zeta = NESCOM_zeta0[(~np.isnan(NESCOM_x0))&(~np.isnan(NESCOM_y0))&(~np.isnan(NESCOM_hVelX0))&(~np.isnan(NESCOM_hVelY0))&(~np.isnan(NESCOM_zeta0))]

NESCOM_hVelX_avg.append(NESCOM_hVelX)
NESCOM_hVelY_avg.append(NESCOM_hVelY)
NESCOM_zeta_avg.append(NESCOM_zeta)

NESCOM_zeta_avg = np.nanmean(np.stack(NESCOM_zeta_avg), axis=0)
NESCOM_hVelX_avg = np.nanmean(np.stack(NESCOM_hVelX_avg), axis=0)
NESCOM_hVelY_avg = np.nanmean(np.stack(NESCOM_hVelY_avg), axis=0)
print(NESCOM_hVelY_avg.shape)

NESCOM_zeta_avg_DAYv1 = NESCOM_zeta_avg
NESCOM_hVelX_avg_DAYv1, NESCOM_hVelY_avg_DAYv1 = NESCOM_hVelX_avg, NESCOM_hVelY_avg


### DOPPIO ONLY ONE time step

idxtt1 = (date_day-1) * 24 + 1 
idxtt2 = idxtt1 + 24

ds_avg_hVel_DOPPIO = xr.open_dataset('./DOPPIO/data/doppio_ubar_hourly_%s_%02d.nc' % (date_year, date_month))
ds_avg_DOPPIO = xr.open_dataset('./DOPPIO/data/doppio_zeta_hourly_%s_%02d.nc' % (date_year, date_month))


u1 = np.nanmean(ds_avg_hVel_DOPPIO.ubar[idxtt1:idxtt2].values, axis=0).ravel()
v1 = np.nanmean(ds_avg_hVel_DOPPIO.vbar[idxtt1:idxtt2].values, axis=0).ravel()
z1 = np.nanmean(ds_avg_DOPPIO.zeta[idxtt1:idxtt2].values, axis=0).ravel()

ZZu = griddata((ds_avg_hVel_DOPPIO.lon_u.values.ravel(), ds_avg_hVel_DOPPIO.lat_u.values.ravel()), u1, (XX.ravel(), YY.ravel()))
ZZv = griddata((ds_avg_hVel_DOPPIO.lon_v.values.ravel(), ds_avg_hVel_DOPPIO.lat_v.values.ravel()), v1, (XX.ravel(), YY.ravel()))
ZZz = griddata((ds_avg_DOPPIO.lon_rho.values.ravel(), ds_avg_DOPPIO.lat_rho.values.ravel()), z1, (XX.ravel(), YY.ravel()))

SPEED = np.sqrt(ZZu**2 + ZZv**2)

ZZu = ZZu.reshape(XX.shape)
ZZv = ZZv.reshape(XX.shape)
ZZz = ZZz.reshape(XX.shape)
SPEED = SPEED.reshape(XX.shape)

ZZum = np.ma.masked_where(condmask, ZZu)
ZZvm = np.ma.masked_where(condmask, ZZv)
ZZzm = np.ma.masked_where(condmask, ZZz)
SPEEDm = np.ma.masked_where(condmask, SPEED)

ZZum = np.ma.masked_where(condmask, ZZu).filled(0)
ZZvm = np.ma.masked_where(condmask, ZZv).filled(0)
ZZzm = np.ma.masked_where(condmask, ZZz).filled(0)

# --- mask your regular grid using the mesh itself, no polygon needed ---
tri_idx = trifinder(XX.ravel(), YY.ravel()).reshape(XX.shape)
in_domain = tri_idx >= 0     # -1 = outside the mesh entirely (land, islands, out of domain)

DOPPIO_u_DAY = np.ma.masked_where(~in_domain | np.isnan(ZZum), ZZum)
DOPPIO_v_DAY = np.ma.masked_where(~in_domain | np.isnan(ZZvm), ZZvm)
DOPPIO_z_DAY = np.ma.masked_where(~in_domain | np.isnan(ZZzm), ZZzm)

DOPPIO_x, DOPPIO_y = XX, YY


### load Mercator only one year
ds_avg_Mercator_DAY = xr.open_dataset('./cmems_mod_glo_phy_anfc/cmems_mod_glo_phy_anfc_%s/subset_%s-%02d-%02d.nc'% (date_year, date_year, date_month, date_day))

bias_Mercator_NAVD88 = 0.4275 # from our analysis , avg at Newport, RI for ~2.5 years

# remove nans for triangulation
Mercator_x00 = ds_avg_Mercator_DAY.longitude.values
Mercator_y00 = ds_avg_Mercator_DAY.latitude.values
Mercator_x0, Mercator_y0 = np.meshgrid(Mercator_x00, Mercator_y00)
Mercator_u0 = np.nanmean(ds_avg_Mercator_DAY.uo[1:,0,:,:].values, axis=0)
Mercator_v0 = np.nanmean(ds_avg_Mercator_DAY.vo[1:,0,:,:].values, axis=0)
Mercator_zeta0 = np.nanmean(ds_avg_Mercator_DAY.zos[1:,0,:,:].values, axis=0) + bias_Mercator_NAVD88

print(ds_avg_Mercator_DAY.time[1:].values)
print(Mercator_x0.shape, Mercator_y0.shape, Mercator_zeta0.shape)

Mercator_x = Mercator_x0
Mercator_y = Mercator_y0
Mercator_uDAY = Mercator_u0
Mercator_vDAY = Mercator_v0
Mercator_zetaDAY = Mercator_zeta0



### plot maps averaged over ONE DAY - NEW ENGLAND
plt.figure(figsize=(12,8))

levels = np.linspace(-.4, .4, 21)
cbarticks = [-.4,-.2,0,.2,.4]

ax = plt.subplot(2,2,1, projection=ccrs.PlateCarree())
x, y, z = Mercator_x.ravel(), Mercator_y.ravel(), Mercator_zetaDAY.ravel()
u, v = Mercator_uDAY.ravel(), Mercator_vDAY.ravel()
plot(x, y, z, u, v, title='Mercator %s' % daystr, ax=ax, levels=levels, cbarticks=cbarticks)

ax = plt.subplot(2,2,2, projection=ccrs.PlateCarree())
x, y, z = DOPPIO_x.ravel(), DOPPIO_y.ravel(), DOPPIO_z_DAY
u, v = DOPPIO_u_DAY, DOPPIO_v_DAY
plot(x, y, z, u, v, title='DOPPIO %s' % daystr, plotonly=True, ax=ax, levels=levels, cbarticks=cbarticks)

ax = plt.subplot(2,2,3, projection=ccrs.PlateCarree())
x, y, z = NESCOM_x, NESCOM_y, STOFS2D_zeta_DAY
u, v = STOFS2D_u_DAY, STOFS2D_v_DAY
plot(x, y, z, u, v, title='STOFS2D %s' % daystr, ax=ax, levels=levels, cbarticks=cbarticks)

ax = plt.subplot(2,2,4, projection=ccrs.PlateCarree())
x, y, z = NESCOM_x, NESCOM_y, NESCOM_zeta_avg_DAYv1
u, v = NESCOM_hVelX_avg_DAYv1, NESCOM_hVelY_avg_DAYv1
plot(x, y, z, u, v, title='NESCOM %s' % daystr, ax=ax, 
savepath0 = './'
#plt.savefig(savepath0 + 'SSH_comparison_allmodels_%s.png' % daystr, dpi=300, bbox_inches='tight')
