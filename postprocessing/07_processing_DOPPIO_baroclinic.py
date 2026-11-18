import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import cmocean 
import cartopy
import gsw
from pathlib import Path
import datetime
from scipy.signal import butter, filtfilt
from cartopy import crs as ccrs, feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.axes as maxes
        
'''
This scripts calculates the baroclinic (steric) component of the (DOPPIO) sea level
from temperature and salinity water columns the nearest to tide gauge stations.
'''

def butter_lowpass_30h(times, values, cutoff_hours=30, order=4):
    
    # Infer hourly sampling (in hours)
    dt = (times[1] - times[0]).total_seconds() / 3600.0
    fs = 1.0 / dt  # cycles per hour
    nyq = 0.5 * fs
    normal_cutoff = (1.0 / cutoff_hours) / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, values)

savepath = './'

# loop over the water columns the closest to the 3 stations:
stations = ['PortlandME', 'BostonMA', 'NewPortRI']
RMS_ratios = np.zeros(len(stations))

plt.figure(figsize=(7,4))

for s in range(len(stations)):

    station_tmp = stations[s]
    
    datapath_DOPPIO = './DOPPIO/data/doppio_temp_hourly_near%s/' % station_tmp
    
    # ---- load the monthly point files -------------------------------------------
    p = xr.open_mfdataset(sorted(Path(datapath_DOPPIO).glob("doppio_temp_hourly_*.nc")),
                          combine="by_coords", data_vars="minimal",
                          coords="minimal", compat="override").load()
    
    zeta = p.zeta.values.astype(float)               # (t,)
    temp = p.temp.values.astype(float)               # (t, 40)
    salt = p.salt.values.astype(float)
    h, hc = float(p.h), float(p.hc)
    lat, lon = float(p.lat_rho), float(p.lon_rho)
    s_w, Cs_w = p.s_w.values, p.Cs_w.values
    s_r, Cs_r = p.s_rho.values, p.Cs_r.values

    print('Check dimensions')
    print(zeta.shape, temp.shape, salt.shape)
    print(h, hc)
    print(lat, lon)
    print(s_w.shape, Cs_w.shape)
    print(s_r.shape, Cs_r.shape)
    print('end check dimensions')
    
    assert not np.isnan(temp).any(), "NaNs: dry/masked point or missing records"
    
    # ---- layer depths -----------------------------------------------------------
    VTRANSFORM = 2          # CHECK in the original file: ds.Vtransform (DOPPIO is normally 2)
    
    def zlev(s, Cs):
        if VTRANSFORM == 2:
            S = (hc * s + h * Cs) / (hc + h)
            return zeta[:, None] + (zeta[:, None] + h) * S[None, :]
        z0 = hc * s + (h - hc) * Cs                  # Vtransform = 1
        return z0[None, :] + zeta[:, None] * (1 + z0[None, :] / h)
    
    z_w, z_r = zlev(s_w, Cs_w), zlev(s_r, Cs_r)
    Hz = np.diff(z_w, axis=1)                        # (t, 40), must be > 0
    
    # sanity checks on the vertical grid
    assert np.allclose(z_w[:, 0], -h) and np.allclose(z_w[:, -1], zeta)
    assert (Hz > 0).all()
    
    # ---- density ----------------------------------------------------------------
    pres = gsw.p_from_z(z_r, lat)                    # dbar
    SA = gsw.SA_from_SP(salt, pres, lon, lat)
    CT = gsw.CT_from_pt(SA, temp)
    rho = gsw.rho(SA, CT, pres)                      # in-situ density, kg/m3
    
    # ---- steric (baroclinic) and bottom-pressure (barotropic) parts -------------
    rho_ref = rho.mean()                             # local time-mean, avoids the rho0-mismatch bias
    print(rho.shape, rho_ref, Hz.shape)
    eta_steric = -((rho - rho_ref) / rho_ref * Hz).sum(axis=1)
    eta_bp = zeta - eta_steric
    
    # ---- anomalies, tide removed ------------------------------------------------
    dt = 1.0                                         # hours
    #b, a = butter(4, (1/40) / (0.5/dt), btype="low")
    b, a = butter(4, (1/30) / (0.5/dt), btype="low")
    def prep(x):
        return filtfilt(b, a, x - x.mean())
    
    z, st, bp = prep(zeta), prep(eta_steric), prep(eta_bp)
    cut = slice(48, -48)                             # drop filter edge effects
    z, st, bp = z[cut], st[cut], bp[cut]
    t = p.ocean_time.values[cut]
    
    
    # ---- metrics ----------------------------------------------------------------
    print(station_tmp)

    
    RMS_zeta = np.std(z)
    RMS_bp = np.std(bp)
    RMS_steric = np.std(st)
    
    RMS_ratio = RMS_steric / RMS_zeta
    RMS_ratios[s] = RMS_ratio
    
    corr = np.corrcoef(z, st)[0, 1]
    
    F_steric = np.cov(z, st)[0, 1] / z.var(ddof=1)
    F_bp = np.cov(z, bp)[0, 1] / z.var(ddof=1)


    print('rms [cm]: zeta %.2f  bp %.2f  steric %.2f' %
          (100 * RMS_zeta, 100 * RMS_bp, 100 * RMS_steric))

    print(np.sqrt(np.mean(np.square(z))) * 100)
    print(np.std(z) * 100)
    print(np.mean(z))
    print(np.sqrt(np.mean(np.square(bp))) * 100)
    print(np.std(bp) * 100)
    print(np.mean(bp))
    print(np.sqrt(np.mean(np.square(st))) * 100)
    print(np.std(st) * 100)
    print(np.mean(st))
    
    print('rms [cm]: zeta %.2f  bp %.2f  steric %.2f' %
          (100 * RMS_zeta, 100 * RMS_bp, 100 * RMS_steric))

    
    print('rms ratio steric/zeta: %.3f' % RMS_ratio)
    print('corr(zeta, steric): %.2f' % corr)
    print('F_steric: %.3f   F_bp: %.3f' % (F_steric, F_bp))

    
    ci = 'C%s' % (2 + s)
    labi = (station_tmp[:-2] + ', ' + station_tmp[-2:])
    labi = labi + '; $RMS_{tot}=%.3f; RMS_{bc}=%.3f$ (m)' % (RMS_zeta, RMS_steric)
    
    # plot
    plt.title("Baroclinic (steric) component")
    plt.plot(t, st, c=ci, label=labi); 
    plt.ylabel("Low-pass residual sea level (m)"); 
    plt.xlabel('Time'); plt.legend(); plt.tight_layout(); 
    plt.ylim(-.05, .05); plt.axhline(0, c='grey')
    plt.legend(); plt.xticks(rotation=15)
    plt.xlim(datetime.datetime(2021,1,1), datetime.datetime(2025,1,1))

#plt.savefig(savepath + 'baroclinic_component_timeseries.png', dpi=300, bbox_inches='tight')
plt.show()


# we plot an example of time series of the decomposition of sea level into the baroclinc and barotropic components
plt.figure(figsize=(7,4))
plt.plot(t, z, c='C0', label="Total")
plt.plot(t, bp, c='C1', label="Barotropic (bottom pressure)")
plt.plot(t, st, c='C2', label="Baroclinic (steric)"); 
plt.ylim(-.6, .7); plt.axhline(0, c='grey')
plt.ylabel("Low-pass residual sea level (m)"); 
plt.xlabel('Time'); plt.legend(); plt.tight_layout(); plt.xticks(rotation=15)
plt.xlim(datetime.datetime(2022,6,1), datetime.datetime(2024,6,1))
plt.title('Example of DOPPIO time series near %s' % (station_tmp[:-2] + ', ' + station_tmp[-2:]))
#plt.savefig(savepath + 'baroclinic_component_example_timeseries.png', dpi=300, bbox_inches='tight')


# we compute and plot the relative weight of the baroclinic component over the total for each station.
plt.figure(figsize=(2,3))
s = 0
plt.plot(0, RMS_ratios[s] * 100, '*', label=(stations[s][:-2] + ', ' + stations[s][-2:]), markersize=12)
plt.axhline(RMS_ratios[s] * 100, c='grey', lw=1)
print(RMS_ratios[s] * 100)
s = 1
plt.plot(0, RMS_ratios[s] * 100, 'x', label=(stations[s][:-2] + ', ' + stations[s][-2:]), markersize=12)
plt.axhline(RMS_ratios[s] * 100, c='grey', lw=1)
print(RMS_ratios[s] * 100)
s = 2
plt.plot(0, RMS_ratios[s] * 100, 'd', label=(stations[s][:-2] + ', ' + stations[s][-2:]), markersize=12)
plt.axhline(RMS_ratios[s] * 100, c='grey', lw=1)
print(RMS_ratios[s] * 100)
plt.ylabel(r'$\frac{RMS_{bc}}{RMS_{tot}}$ (%)', rotation=0, labelpad=40, fontsize=14)
plt.title('Relative weight of the \n baroclinic component')
plt.ylim(0, 25)
ax = plt.gca()
ax.set_xlabel('')
ax.set_xticks([])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)

ax.legend(loc='upper left', bbox_to_anchor=(0.1, 0.2))
#plt.savefig(savepath + 'baroclinic_component_mean_relative_weight.png', dpi=300, bbox_inches='tight')

