import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import utide
import cmocean 
import matplotlib.dates 
from scipy.stats import pearsonr
from pandas.tseries.offsets import MonthEnd
import datetime
from scipy.signal import butter, filtfilt

class TaylorDiagram(object):
    import numpy as NP
    import matplotlib.pyplot as PLT
    """
    Taylor diagram.
    Plot model standard deviation and correlation to reference (data)
    sample in a single-quadrant polar plot, with r=stddev and
    theta=arccos(correlation).
    #__version__ = "Time-stamp: <2018-12-06 11:43:41 ycopin>"
    #__author__ = "Yannick Copin <yannick.copin@laposte.net>"
    # https://gist.github.com/ycopin/3342888#file-taylordiagram-py
    # DOI: 10.5281/zenodo.5548061
    """

    def __init__(self, refstd,
                 fig=None, rect=111, label='_', srange=(0, 1.5), extend=False, srange_frc=None):
        """
        Set up Taylor diagram axes, i.e. single quadrant polar
        plot, using `mpl_toolkits.axisartist.floating_axes`.
        Parameters:
        * refstd: reference standard deviation to be compared to
        * fig: input Figure or None
        * rect: subplot definition
        * label: reference label
        * srange: stddev axis extension, in units of *refstd*
        * extend: extend diagram to negative correlations
        """

        from matplotlib.projections import PolarAxes
        import mpl_toolkits.axisartist.floating_axes as FA
        import mpl_toolkits.axisartist.grid_finder as GF

        self.refstd = refstd            # Reference standard deviation

        tr = PolarAxes.PolarTransform()

        # Correlation labels
        rlocs = NP.array([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1])
        if extend:
            # Diagram extended to negative correlations
            self.tmax = NP.pi
            rlocs = NP.concatenate((-rlocs[:0:-1], rlocs))
        else:
            # Diagram limited to positive correlations
            self.tmax = NP.pi/2
        tlocs = NP.arccos(rlocs)        # Conversion to polar angles
        gl1 = GF.FixedLocator(tlocs)    # Positions
        tf1 = GF.DictFormatter(dict(zip(tlocs, map(str, rlocs))))

        # Standard deviation axis extent (in units of reference stddev)
        self.smin = srange[0] * self.refstd
        self.smax = srange[1] * self.refstd
        if srange_frc is not None:
            self.smin = srange_frc[0]
            self.smax = srange_frc[1]
    
        ghelper = FA.GridHelperCurveLinear(
            tr,
            extremes=(0, self.tmax, self.smin, self.smax),
            grid_locator1=gl1, tick_formatter1=tf1)

        #if fig is None:
        #    fig = PLT.figure()

        ax = FA.FloatingSubplot(fig, rect, grid_helper=ghelper)
        fig.add_subplot(ax)

        # Adjust axes
        ax.axis["top"].set_axis_direction("bottom")   # "Angle axis"
        ax.axis["top"].toggle(ticklabels=True, label=True)
        ax.axis["top"].major_ticklabels.set_axis_direction("top")
        ax.axis["top"].label.set_axis_direction("top")
        ax.axis["top"].label.set_text("Correlation")

        ax.axis["left"].set_axis_direction("bottom")  # "X axis"
        #ax.axis["left"].label.set_text("Standard deviation")
        #ax.axis["left"].label.set_text("Standard deviation (m)")
        ax.axis["left"].label.set_text("Std (m)")

        ax.axis["right"].set_axis_direction("top")    # "Y-axis"
        ax.axis["right"].toggle(ticklabels=True)
        ax.axis["right"].major_ticklabels.set_axis_direction(
            "bottom" if extend else "left")

        if self.smin:
            ax.axis["bottom"].toggle(ticklabels=False, label=False)
        else:
            ax.axis["bottom"].set_visible(False)          # Unused

        # pchab 2026_01_20
        ax.axis["left"].major_ticklabels.set_rotation(25)
        ax.axis["left"].major_ticklabels.set_fontsize(8)
        ax.axis["left"].major_ticklabels.set_visible(False)
        
        self._ax = ax                   # Graphical axes
        self.ax = ax.get_aux_axes(tr)   # Polar coordinates

        # Add reference point and stddev contour
        l, = self.ax.plot([0], self.refstd, 'k*',
                          ls='', ms=10, label=label)
        t = NP.linspace(0, self.tmax)
        r = NP.zeros_like(t) + self.refstd
        self.ax.plot(t, r, 'k--', label='_')

        # Collect sample points for latter use (e.g. legend)
        self.samplePoints = [l]

    def add_sample(self, stddev, corrcoef, *args, **kwargs):
        """
        Add sample (*stddev*, *corrcoeff*) to the Taylor
        diagram. *args* and *kwargs* are directly propagated to the
        `Figure.plot` command.
        """

        l, = self.ax.plot(NP.arccos(corrcoef), stddev,
                          *args, **kwargs)  # (theta, radius)
        self.samplePoints.append(l)

        return l

    def add_grid(self, *args, **kwargs):
        """Add a grid."""

        self._ax.grid(*args, **kwargs)

    def add_contours(self, levels=5, **kwargs):
        """
        Add constant centered RMS difference contours, defined by *levels*.
        """

        rs, ts = NP.meshgrid(NP.linspace(self.smin, self.smax),
                             NP.linspace(0, self.tmax))
        # Compute centered RMS difference
        rms = NP.sqrt(self.refstd**2 + rs**2 - 2*self.refstd*rs*NP.cos(ts))

        contours = self.ax.contour(ts, rs, rms, levels, **kwargs)

        return contours


def compute_stat_metrics(observed, predicted):
    corr = pearsonr(predicted, observed)[0]
    ME = np.mean(predicted - observed)
    RMSE = np.sqrt(np.mean((predicted - observed)**2))
    return(corr, ME, RMSE)
        
def detide_ts(time, elev, lat0):
    coef_tide = utide.solve(time, elev, lat=lat0) # inputs are: (time array, elevation array, lat)
    elev_tidetmp = utide.reconstruct(time, coef_tide, verbose=False) # reconstructs sea elevation of tide only with inputs(time, coeff)
    elev_tide = elev_tidetmp.h
    elev_res = elev - elev_tide
    return(elev_tide, elev_res)


def butter_lowpass_30h(times, values, cutoff_hours=30, order=4):
    
    #times, values = times0[~np.isnan(values0)], values0[~np.isnan(values0)]
    
    # Infer hourly sampling (in hours)
    dt = (times[1] - times[0]).total_seconds() / 3600.0
    fs = 1.0 / dt  # cycles per hour
    nyq = 0.5 * fs
    normal_cutoff = (1.0 / cutoff_hours) / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, values)

def plot1(time_TG, elev_TG, time_MOD, elev_MOD, stat_metrics, xlims=None, label=None, title=None):

    if xlims!=None:
        xlim1a, xlim2a, xlim1b, xlim2b = xlims
    ## plot
    plt.figure(figsize=(10,4)); plt.suptitle(station_choice)
    plt.subplot(211)
    plt.plot(time_TG, elev_TG, c='k', lw=4, label='TG')
    plt.plot(time_MOD, elev_MOD, c='C0', lw=2, label=label)
    plt.title(title + ' r=%.2f; ME=%.2f; RMSE=%.2f' % stat_metrics)
    plt.legend()
    
    plt.subplot(223)
    plt.plot(time_TG, elev_TG, c='k', lw=4)
    plt.plot(time_MOD, elev_MOD, c='C0', lw=2)
    if xlims!=None:
        plt.xlim(xlim1a, xlim2a)
    
    plt.subplot(224)
    plt.plot(time_TG, elev_TG, c='k', lw=4)
    plt.plot(time_MOD, elev_MOD, c='C0', lw=2)
    if xlims!=None:
        plt.xlim(xlim1b, xlim2b)
    
    return()

def plot2(x1, x2, c='C0', ax=None):
    if ax==None:
        plt.figure(figsize=(6,6))
    plt.plot(x1, x2, '.', c=c)
    plt.grid()
    plt.axline((0,0), slope=1, c='grey')
    return()

def percentiles_diff(o1, m1):

    Nperc = 30
    rel_diff_9ithperc_o1_m1 = np.zeros(Nperc) 
    val_9ithperc = np.zeros(Nperc)
    
    for i in range(Nperc):
        o1_9ithperc = np.nanpercentile(o1, (100-Nperc)+i)
        m1_9ithperc = np.nanpercentile(m1, (100-Nperc)+i)
    
        val_9ithperc[i] = (100-Nperc)+i
        rel_diff_9ithperc_o1_m1[i] = (m1_9ithperc - o1_9ithperc)/o1_9ithperc * 100

    return(val_9ithperc, rel_diff_9ithperc_o1_m1)
    
def plot_percentiles_diff(val_9ithperc, rel_diff_9ithperc_o1_m1, ax, c, label):
    
    plt.axvline(0, linestyle='--', c='grey')
    plt.plot(rel_diff_9ithperc_o1_m1, val_9ithperc, linestyle='-', marker='.', c=c, label=label)
    #plt.xlabel('Relative difference (%)'); plt.ylabel('Percentile')
    #plt.xlim(-50,100)
    return()

### that's where all the time series exported previously are stored:
datapath_allOceanModels = './'
savepath = './'

models = ['STOFS2Da', 'STOFS2Db', 'DOPPIO', 'OSOM', 'Mercator', 'NESCOM']
cols = ['C0', 'C0', 'C1', 'C2', 'C3', 'C4', 'C4']
marks = ['d', '*', '*', '*', '*', '*', 'd']

bias_STOFS2D_MSL_to_NAVD88 = [0.069, 0.093, 0.092, 0.095]

### we loop on each model to load the entire time series for all the years available
# at each station
for i in range(len(models)):
    
    model = models[i]

    year_ofanalysiss = ['2021','2022','2023','2024','2025']
    station_choices = ['Providence_RI', 'Newport_RI', 'Boston_MA', 'Portland_ME']
    lats_station = [41.78, 41.505, 42.35, 43.65]
    suffix = '' 
    bias_to_NAVD88 = 0
    model_sv = model
    
    # this is to update the by default list to match the models respective availabilities (in time and space)
    if model=='DOPPIO':
        year_ofanalysiss = ['2021','2022','2023','2024']
        station_choices = ['Newport_RI', 'Boston_MA', 'Portland_ME']
        lats_station = [41.505, 42.35, 43.65]
          
    if model=='OSOM':
        year_ofanalysiss = ['2021','2022']
        station_choices = ['Providence_RI', 'Newport_RI']
        lats_station = [41.78, 41.505]
        suffix = '_interp1hTGs' 

    if model=='Mercator':
        year_ofanalysiss = ['2022','2023','2024','2025']
        station_choices = ['Newport_RI', 'Boston_MA', 'Portland_ME']
        lats_station = [41.505, 42.35, 43.65]     
        bias_Mercator_NAVD88 = 0.4275 # from our analysis , avg at Newport, RI for ~2.5 years   
        bias_to_NAVD88 = bias_Mercator_NAVD88

    if model=='STOFS2Da':
        year_ofanalysiss = ['2021','2022']
        bias_STOFS2D_NAVD88 = 0
        bias_to_NAVD88 = bias_STOFS2D_NAVD88
        model = 'STOFS2D'
        model_sv = 'STOFS2Da'

    if model=='STOFS2Db':
        year_ofanalysiss = ['2023','2024','2025']
        bias_STOFS2D_NAVD88 = 0
        bias_to_NAVD88 = bias_STOFS2D_NAVD88
        model = 'STOFS2D'
        model_sv = 'STOFS2Db'

    if model=='STOFS2Dt':
        year_ofanalysiss = ['2021','2022','2023','2024','2025']
        #bias_STOFS2D_NAVD88 = -0.06
        bias_STOFS2D_NAVD88 = 0
        bias_to_NAVD88 = bias_STOFS2D_NAVD88
        model = 'STOFS2D'
        model_sv = 'STOFS2D'

    for k in range(len(station_choices)):
        station_choice = station_choices[k]
            
         # we load and stack the time series 
        time_TG, elev_TG = [], []
        time_MOD, elev_MOD = [], []

        print('Model is ', model, model_sv)
        if model_sv=='STOFS2Da' or model_sv=='STOFS2Db' or model_sv=='STOFS2D':
            print('Bias MSL to NAVD88 STOFS2D applied')
            bias_to_NAVD88 = bias_STOFS2D_MSL_to_NAVD88[k]

        for j in range(len(year_ofanalysiss)):
            
            year_ofanalysis = year_ofanalysiss[j]

            time = np.load(datapath_allOceanModels + '%s/time_stacked_%s_%s_%s%s.npy'%(model, model, year_ofanalysis, station_choice, suffix), allow_pickle=True)
            timeTG = np.load(datapath_allOceanModels + '%s/time_stacked_%s_%s_%s.npy'%('TG', 'TG', year_ofanalysis, station_choice), allow_pickle=True)
            elevTG = np.load(datapath_allOceanModels + '%s/array_stacked_%s_twl_%s_%s.npy'%('TG', 'TG', year_ofanalysis, station_choice))
            if model!='Mercator':
                elev = np.load(datapath_allOceanModels + '%s/array_stacked_%s_twl_%s_%s%s.npy'%(model, model, year_ofanalysis, station_choice, suffix))
            if model=='Mercator':
                elev = np.load(datapath_allOceanModels + '%s/array_stacked_%s_%s_%s.npy'%(model, model, year_ofanalysis, station_choice))
            
            print(model, station_choice, year_ofanalysis, time.shape, elev.shape, time[0], time[-1])
            if model=='NESCOM' and year_ofanalysis=='2021':
                time = time[10*24:] # we remove the first 10 days 
                elev = elev[10*24:] # we remove the first 10 days 
            
            time_TG.append(timeTG)
            elev_TG.append(elevTG)
            time_MOD.append(time)
            elev_MOD.append(elev)
        
	# for each model/year/station, we build the corresponding tide gauge signal to match availability.
        time_TG = np.hstack(time_TG)
        elev_TG = np.hstack(elev_TG)
        time_MOD0 = np.hstack(time_MOD)
        elev_MOD0 = np.hstack(elev_MOD)

        elev_MOD0 += bias_to_NAVD88
        
        time_MOD, elev_MOD = time_MOD0[~np.isnan(elev_MOD0)], elev_MOD0[~np.isnan(elev_MOD0)]
    
	# we build suffix for data management later
        suffix_TG = '_%s_%s_%s_%s' % (station_choice, 'TG_for'+model, year_ofanalysiss[0], year_ofanalysiss[-1])
        suffix_TG2 = '_%s_%s' % (station_choice, 'TG_for'+model)
        suffix_TG2_sv = '_%s_%s' % (station_choice, 'TG_for'+model_sv)
        suffix_MOD = '_%s_%s_%s_%s' % (station_choice, model, year_ofanalysiss[0], year_ofanalysiss[-1])
        suffix_MOD2 = '_%s_%s' % (station_choice, model)
        suffix_MOD2_sv = '_%s_%s' % (station_choice, model_sv)
        
        print(time_TG.shape, elev_TG.shape, time_MOD.shape, elev_MOD.shape)
        print(time_TG[0], time_TG[-1])
        print(time_MOD[0], time_MOD[-1])
        
	# we build the non-tidal residual signals
        elev_tide_TG, elev_res_TG = detide_ts(time_TG, elev_TG, lats_station[k])
        if model!='Mercator':
            elev_tide_MOD, elev_res_MOD = detide_ts(time_MOD, elev_MOD, lats_station[k])
        if model=='Mercator':
            elev_res_MOD = elev_MOD
        
        # we build the low-pass (30h) signals
        elev_lowpass_TG = butter_lowpass_30h(time_TG, elev_res_TG)
        elev_lowpass_MOD = butter_lowpass_30h(time_MOD, elev_res_MOD)
        
        series = {'elev_TG_%s' % suffix_TG: pd.Series(elev_TG, index=pd.to_datetime(time_TG))}
        series['elev_MOD_%s' % suffix_MOD] = pd.Series(elev_MOD, index=pd.to_datetime(time_MOD).floor('h'))
        series['elev_res_TG_%s' % suffix_TG] = pd.Series(elev_res_TG, index=pd.to_datetime(time_TG).floor('h'))
        series['elev_res_MOD_%s' % suffix_MOD] = pd.Series(elev_res_MOD, index=pd.to_datetime(time_MOD).floor('h'))
        series['elev_lowpass_TG_%s' % suffix_TG] = pd.Series(elev_lowpass_TG, index=pd.to_datetime(time_TG).floor('h'))
        series['elev_lowpass_MOD_%s' % suffix_MOD] = pd.Series(elev_lowpass_MOD, index=pd.to_datetime(time_MOD).floor('h'))
        series['time_TG_%s' % suffix_TG] = pd.Series(time_TG, index=pd.to_datetime(time_TG).floor('h'))
        series['time_MOD_%s' % suffix_MOD] = pd.Series(time_MOD, index=pd.to_datetime(time_MOD).floor('h'))
        
        # Remove duplicate timestamps
        series['elev_TG_%s' % suffix_TG] = series['elev_TG_%s' % suffix_TG][~series['elev_TG_%s' % suffix_TG].index.duplicated()]
        series['elev_MOD_%s' % suffix_MOD] = series['elev_MOD_%s' % suffix_MOD][~series['elev_MOD_%s' % suffix_MOD].index.duplicated()]
        series['elev_res_TG_%s' % suffix_TG] = series['elev_res_TG_%s' % suffix_TG][~series['elev_res_TG_%s' % suffix_TG].index.duplicated()]
        series['elev_res_MOD_%s' % suffix_MOD] = series['elev_res_MOD_%s' % suffix_MOD][~series['elev_res_MOD_%s' % suffix_MOD].index.duplicated()]
        series['elev_lowpass_TG_%s' % suffix_TG] = series['elev_lowpass_TG_%s' % suffix_TG][~series['elev_lowpass_TG_%s' % suffix_TG].index.duplicated()]
        series['elev_lowpass_MOD_%s' % suffix_MOD] = series['elev_lowpass_MOD_%s' % suffix_MOD][~series['elev_lowpass_MOD_%s' % suffix_MOD].index.duplicated()]
        series['time_TG_%s' % suffix_TG] = series['time_TG_%s' % suffix_TG][~series['time_TG_%s' % suffix_TG].index.duplicated()]
        series['time_MOD_%s' % suffix_MOD] = series['time_MOD_%s' % suffix_MOD][~series['time_MOD_%s' % suffix_MOD].index.duplicated()]
        
        df = pd.concat(series, axis=1) # aligns by timestamp, NaN where missing
        corr = df.corr(method="pearson", min_periods=2)
        #print(corr)
        time_TG20 = df['time_TG_%s' % suffix_TG].values
        time_MOD20 = df['time_MOD_%s' % suffix_MOD].values
        
        elev_TG20 = df['elev_TG_%s' % suffix_TG].values
        elev_MOD20 = df['elev_MOD_%s' % suffix_MOD].values
        elev_TG2 = elev_TG20[~np.isnan(elev_TG20)&~np.isnan(elev_MOD20)]
        elev_MOD2 = elev_MOD20[~np.isnan(elev_TG20)&~np.isnan(elev_MOD20)]
        time_TG2 = time_TG20[~np.isnan(elev_TG20)&~np.isnan(elev_MOD20)]
        time_MOD2 = time_MOD20[~np.isnan(elev_TG20)&~np.isnan(elev_MOD20)]
        
        elev_res_TG20 = df['elev_res_TG_%s' % suffix_TG].values
        elev_res_MOD20 = df['elev_res_MOD_%s' % suffix_MOD].values
        elev_res_TG2 = elev_res_TG20[~np.isnan(elev_res_TG20)&~np.isnan(elev_res_MOD20)]
        elev_res_MOD2 = elev_res_MOD20[~np.isnan(elev_res_TG20)&~np.isnan(elev_res_MOD20)]
        time_res_TG2 = time_TG20[~np.isnan(elev_res_TG20)&~np.isnan(elev_res_MOD20)]
        time_res_MOD2 = time_MOD20[~np.isnan(elev_res_TG20)&~np.isnan(elev_res_MOD20)]
        
        elev_lowpass_TG20 = df['elev_lowpass_TG_%s' % suffix_TG].values
        elev_lowpass_MOD20 = df['elev_lowpass_MOD_%s' % suffix_MOD].values
        elev_lowpass_TG2 = elev_lowpass_TG20[~np.isnan(elev_lowpass_TG20)&~np.isnan(elev_lowpass_MOD20)]
        elev_lowpass_MOD2 = elev_lowpass_MOD20[~np.isnan(elev_lowpass_TG20)&~np.isnan(elev_lowpass_MOD20)]
        time_lowpass_TG2 = time_TG20[~np.isnan(elev_lowpass_TG20)&~np.isnan(elev_lowpass_MOD20)]
        time_lowpass_MOD2 = time_MOD20[~np.isnan(elev_lowpass_TG20)&~np.isnan(elev_lowpass_MOD20)]

        globals()['time_TG%s' % suffix_TG2_sv] = time_TG2
        globals()['time_MOD%s' % suffix_MOD2_sv] = time_MOD2
        
        globals()['elev_TG%s' % suffix_TG2_sv] = elev_TG2
        globals()['elev_MOD%s' % suffix_MOD2_sv] = elev_MOD2

        globals()['elev_res_TG%s' % suffix_TG2_sv] = elev_res_TG2
        globals()['elev_res_MOD%s' % suffix_MOD2_sv] = elev_res_MOD2
        
        globals()['elev_lowpass_TG%s' % suffix_TG2_sv] = elev_lowpass_TG2
        globals()['elev_lowpass_MOD%s' % suffix_MOD2_sv] = elev_lowpass_MOD2
        
        # computes statistical metrics
        observed, predicted = elev_TG2, elev_MOD2
        observed_res, predicted_res = elev_res_TG2, elev_res_MOD2
        observed_lowpass, predicted_lowpass = elev_lowpass_TG2, elev_lowpass_MOD2
    
        stat_metrics = compute_stat_metrics(observed, predicted)
        stat_metrics_res = compute_stat_metrics(observed_res, predicted_res)
        stat_metrics_lowpass = compute_stat_metrics(observed_lowpass, predicted_lowpass)

        globals()['corr_elev_MOD%s' % suffix_MOD2_sv] = stat_metrics[0]
        globals()['ME_elev_MOD%s' % suffix_MOD2_sv] = stat_metrics[1]
        globals()['RMSE_elev_MOD%s' % suffix_MOD2_sv] = stat_metrics[1]
        globals()['std_elev_TG%s' % suffix_MOD2_sv] =  np.nanstd(observed)
        globals()['std_elev_MOD%s' % suffix_MOD2_sv] =  np.nanstd(predicted)

        globals()['corr_elev_res_MOD%s' % suffix_MOD2_sv] = stat_metrics_res[0]
        globals()['ME_elev_res_MOD%s' % suffix_MOD2_sv] = stat_metrics_res[1]
        globals()['RMSE_elev_res_MOD%s' % suffix_MOD2_sv] = stat_metrics_res[1]
        globals()['std_elev_res_TG%s' % suffix_MOD2_sv] =  np.nanstd(observed_res)
        globals()['std_elev_res_MOD%s' % suffix_MOD2_sv] =  np.nanstd(predicted_res)
    
        globals()['corr_elev_lowpass_MOD%s' % suffix_MOD2_sv] = stat_metrics_lowpass[0]
        globals()['ME_elev_lowpass_MOD%s' % suffix_MOD2_sv] = stat_metrics_lowpass[1]
        globals()['RMSE_elev_lowpass_MOD%s' % suffix_MOD2_sv] = stat_metrics_lowpass[1]
        globals()['std_elev_lowpass_TG%s' % suffix_MOD2_sv] =  np.nanstd(observed_lowpass)
        globals()['std_elev_lowpass_MOD%s' % suffix_MOD2_sv] =  np.nanstd(predicted_lowpass)


###  we plot all the statistics on one Figure with Taylor diagrams
# first one row for the total water signals
fig2 = plt.figure(figsize=(12, 4))

dias = {}

station_choices = ['Providence_RI', 'Newport_RI', 'Boston_MA', 'Portland_ME']
            
for k in range(len(station_choices)):
    station_choice = station_choices[k]
    station_choice2 = station_choice[:-3] + ', ' + station_choice[-2:]

    for i in range(len(models)):
        model = models[i]
        colortmp = cols[i]
        models_labelstmp = models[i]
        marktmp = marks[i]

        model_sv = model
        
        if model=='DOPPIO' and k==0:
            continue
        if model=='OSOM' and k==2:
            continue
        if model=='OSOM' and k==3:
            continue
        if model=='Mercator':
            continue
        if model=='STOFS2Da':
            model_sv = 'STOFS2Da'
        if model=='STOFS2Db':
            model_sv = 'STOFS2Db'   
        if model=='NESCOM_forcedbyHYCOM':
            models_labelstmp = 'NESCOM_$_{frcHYCOM}$'
            
        suffix_MOD2_sv = '_%s_%s' % (station_choice, model_sv)
        
        corr_val = globals()['corr_elev_MOD%s' % suffix_MOD2_sv]
        rmse_val = globals()['RMSE_elev_MOD%s' % suffix_MOD2_sv]    # not needed by add_sample directly, but keep if you use it elsewhere
        refstd = globals()['std_elev_TG%s' % suffix_MOD2_sv]      # reference std per station (observed)
        std_val = globals()['std_elev_MOD%s' % suffix_MOD2_sv]      # however your lists are indexed: [model][station] or [station][model]
        print(station_choice2, model, 'r=%.2f, RMSE=%.2f; refst=%.2f, stdmod=%.2f' % (corr_val, rmse_val, refstd, std_val))

        init = (k not in dias)

        if init:
            rect = int('1' + str(len(station_choices)) + str(k + 1))
            dias[k] = TaylorDiagram(refstd, fig=fig2, rect=rect, label='TG')
        dias[k].add_sample(std_val, corr_val, marker=marktmp, ms=10, ls='',
                            mfc=colortmp, mec=colortmp, label=models_labelstmp)

    # after all models added for this station, finish the panel
    dias[k].add_grid()
    contours = dias[k].add_contours(colors='0.5')
    plt.clabel(contours, inline=1, fontsize=10, fmt='%.2f')
    dias[k]._ax.set_title(station_choice2, pad=20)

    ax = plt.gca()
    ax.tick_params(axis='x', rotation=10)
    if k==0:
        ax.text(-0.01, -0.05, 'RMSE (m)', ha="right", va='bottom', c='0.5', rotation=25)

plt.suptitle('Total sea level (m)')

# one shared legend, after everything is plotted
all_points = [p for d in dias.values() for p in d.samplePoints]
unique = {p.get_label(): p for p in all_points}   # later duplicates overwrite, but same label -> same look, so fine either way

fig2.legend(list(unique.values()), list(unique.keys()),
            numpoints=1, prop=dict(size='small'),
            loc='upper right', bbox_to_anchor=(1.04, 0.70))

plt.subplots_adjust(wspace=0.4, hspace=0.4)
#plt.savefig(savepath + 'TaylorDiagram_TG_models.png', dpi=300, bbox_inches='tight')



### same for residual signals
fig2 = plt.figure(figsize=(12, 4))

dias = {}

station_choices = ['Providence_RI', 'Newport_RI', 'Boston_MA', 'Portland_ME']
            
for k in range(len(station_choices)):
    station_choice = station_choices[k]
    station_choice2 = station_choice[:-3] + ', ' + station_choice[-2:]

    for i in range(len(models)):
        model = models[i]
        colortmp = cols[i]
        models_labelstmp = models[i]
        marktmp = marks[i]

        model_sv = model

        if model=='DOPPIO' and k==0:
            continue
        if model=='OSOM' and k==2:
            continue
        if model=='OSOM' and k==3:
            continue
        if model=='Mercator' and k==0:
            continue
        if model=='STOFS2Da':
            model_sv = 'STOFS2Da'
        if model=='STOFS2Db':
            model_sv = 'STOFS2Db'   
        if model=='NESCOM_forcedbyHYCOM':
            models_labelstmp = 'NESCOM_$_{frcHYCOM}$'
            
        suffix_MOD2_sv = '_%s_%s' % (station_choice, model_sv)
        
        corr_val = globals()['corr_elev_res_MOD%s' % suffix_MOD2_sv]
        rmse_val = globals()['RMSE_elev_res_MOD%s' % suffix_MOD2_sv]    # not needed by add_sample directly, but keep if you use it elsewhere
        refstd = globals()['std_elev_res_TG%s' % suffix_MOD2_sv]      # reference std per station (observed)
        std_val = globals()['std_elev_res_MOD%s' % suffix_MOD2_sv]      # however your lists are indexed: [model][station] or [station][model]
        print(station_choice2, model, 'r=%.2f, RMSE=%.2f; refst=%.2f, stdmod=%.2f' % (corr_val, rmse_val, refstd, std_val))

        init = (k not in dias)

        if init:
            rect = int('1' + str(len(station_choices)) + str(k + 1))
            dias[k] = TaylorDiagram(refstd, fig=fig2, rect=rect, label='TG')
        dias[k].add_sample(std_val, corr_val, marker=marktmp, ms=10, ls='',
                            mfc=colortmp, mec=colortmp, label=models_labelstmp)

    # after all models added for this station, finish the panel
    dias[k].add_grid()
    contours = dias[k].add_contours(colors='0.5')
    plt.clabel(contours, inline=1, fontsize=10, fmt='%.2f')
    dias[k]._ax.set_title(station_choice2, pad=20)

    ax = plt.gca()
    ax.tick_params(axis='x', rotation=10)
    if k==0:
        ax.text(-0.01, -0.05, 'RMSE (m)', ha="right", va='bottom', c='0.5', rotation=25)

plt.suptitle('Residual sea level (m)')

# one shared legend, after everything is plotted
all_points = [p for d in dias.values() for p in d.samplePoints]
unique = {p.get_label(): p for p in all_points}   # later duplicates overwrite, but same label -> same look, so fine either way

fig2.legend(list(unique.values()), list(unique.keys()),
            numpoints=1, prop=dict(size='small'),
            loc='upper right', bbox_to_anchor=(1.04, 0.70))

plt.subplots_adjust(wspace=0.4, hspace=0.4)
#plt.savefig(savepath + 'TaylorDiagram_TG_models_res.png', dpi=300, bbox_inches='tight')


### same for low-pass signals
fig2 = plt.figure(figsize=(12, 4))

dias = {}

station_choices = ['Providence_RI', 'Newport_RI', 'Boston_MA', 'Portland_ME']
            
for k in range(len(station_choices)):
    station_choice = station_choices[k]
    station_choice2 = station_choice[:-3] + ', ' + station_choice[-2:]

    for i in range(len(models)):
        model = models[i]
        colortmp = cols[i]
        models_labelstmp = models[i]
        marktmp = marks[i]
        
        model_sv = model
        
        if model=='DOPPIO' and k==0:
            continue
        if model=='OSOM' and k==2:
            continue
        if model=='OSOM' and k==3:
            continue
        if model=='Mercator' and k==0:
            continue
        if model=='STOFS2Da':
            model_sv = 'STOFS2Da'
        if model=='STOFS2Db':
            model_sv = 'STOFS2Db'  
        if model=='NESCOM_forcedbyHYCOM':
            models_labelstmp = 'NESCOM_$_{frcHYCOM}$'
            
        suffix_MOD2_sv = '_%s_%s' % (station_choice, model_sv)
    
        corr_val = globals()['corr_elev_lowpass_MOD%s' % suffix_MOD2_sv]
        rmse_val = globals()['RMSE_elev_lowpass_MOD%s' % suffix_MOD2_sv]    # not needed by add_sample directly, but keep if you use it elsewhere
        refstd = globals()['std_elev_lowpass_TG%s' % suffix_MOD2_sv]      # reference std per station (observed)
        std_val = globals()['std_elev_lowpass_MOD%s' % suffix_MOD2_sv]      # however your lists are indexed: [model][station] or [station][model]
        print(station_choice2, model, 'r=%.2f, RMSE=%.2f; refst=%.2f, stdmod=%.2f' % (corr_val, rmse_val, refstd, std_val))

        init = (k not in dias)

        if init:
            rect = int('1' + str(len(station_choices)) + str(k + 1))
            dias[k] = TaylorDiagram(refstd, fig=fig2, rect=rect, label='TG')
        dias[k].add_sample(std_val, corr_val, marker=marktmp, ms=10, ls='',
                            mfc=colortmp, mec=colortmp, label=models_labelstmp)

    # after all models added for this station, finish the panel
    dias[k].add_grid()
    contours = dias[k].add_contours(colors='0.5')
    plt.clabel(contours, inline=1, fontsize=10, fmt='%.2f')
    dias[k]._ax.set_title(station_choice2, pad=20)

    ax = plt.gca()
    ax.tick_params(axis='x', rotation=10)
    if k==0:
        ax.text(-0.01, -0.05, 'RMSE (m)', ha="right", va='bottom', c='0.5', rotation=25)

plt.suptitle('Low-pass (30h)')

# one shared legend, after everything is plotted
all_points = [p for d in dias.values() for p in d.samplePoints]
unique = {p.get_label(): p for p in all_points}   # later duplicates overwrite, but same label -> same look, so fine either way

fig2.legend(list(unique.values()), list(unique.keys()),
            numpoints=1, prop=dict(size='small'),
            loc='upper right', bbox_to_anchor=(1.04, 0.70))

plt.subplots_adjust(wspace=0.4, hspace=0.4)
#plt.savefig(savepath + 'TaylorDiagram_TG_models_lowpass.png', dpi=300, bbox_inches='tight')



# we plot the Mean Error bias - Figure paper
models = ['STOFS2Da', 'STOFS2Db', 'DOPPIO', 'OSOM', 'Mercator', 'NESCOM']

plt.figure(figsize=(4,4))

plt.axhline(c='grey')

for k in range(len(station_choices)):
    station_choice = station_choices[k]
    station_choice2 = station_choice[:-3] + ', ' + station_choice[-2:]

    for i in range(len(models)):
        model = models[i]
        colortmp = cols[i]
        label = models[i]
        marktmp = marks[i]
        
        model_sv = model
        
        if model=='DOPPIO' and k==0:
            continue
        if model=='OSOM' and k==2:
            continue
        if model=='OSOM' and k==3:
            continue
        if model=='Mercator':
            continue
        if model=='STOFS2Da':
            model_sv = 'STOFS2Da'
        if model=='STOFS2Db':
            model_sv = 'STOFS2Db'   
        if model=='STOFS2D':
            model_sv = 'STOFS2D'   
            
        suffix_MOD2_sv = '_%s_%s' % (station_choice, model_sv)
        
        MEtmp = globals()['ME_elev_MOD%s' % suffix_MOD2_sv]


        plt.plot(k, MEtmp, linestyle='', marker=marktmp, c=colortmp, label=label, markersize=10)
stations_plt_str = ['Providence, RI', 'Newport, RI', 'Boston, MA', 'Portland, ME']
stations_plt_ax = [0, 1, 2, 3]

plt.ylabel('Total Sea Level Mean Error (m)'); plt.grid()
ax = plt.gca()
handles, labels = ax.get_legend_handles_labels()
unique = dict(zip(labels, handles))
plt.legend(unique.values(), unique.keys(), loc=(0.8, 0.01))
ax.set_xticks(stations_plt_ax)
ax.set_xticklabels(stations_plt_str, rotation=15)

#plt.savefig(savepath + 'MeanErros_OceanModels.png', dpi=300, bbox_inches='tight')


### statistics of statistical distribution, extremes
# for residual water level
plt.figure(figsize=(8,8))
plt.suptitle('Residual sea level (m)')

station_choices = ['Providence_RI', 'Newport_RI', 'Boston_MA', 'Portland_ME']
models = ['STOFS2Da', 'STOFS2Db', 'DOPPIO', 'OSOM', 'Mercator', 'NESCOM']
cols = ['C0', 'C0', 'C1', 'C2', 'C3', 'C4']
marks = ['d', '*', '*', '*', '*', '*']

for k in range(len(station_choices)):
    station_choice = station_choices[k]
    station_choice2 = station_choice[:-3] + ', ' + station_choice[-2:]
    
    plt.subplot(2,2,1+k)
    plt.title(station_choice2)
    plt.axvline(0, linestyle='--', c='grey')
    
    for i in range(len(models)):
        model = models[i]
        colortmp = cols[i]
        models_labelstmp = models[i]
        marktmp = marks[i]

        model_sv = model
        
        if model=='DOPPIO' and k==0:
            continue
        if model=='OSOM' and k==2:
            continue
        if model=='OSOM' and k==3:
            continue
        if model=='Mercator' and k==0:
            continue
        if model=='STOFS2Da':
            model_sv = 'STOFS2Da'
        if model=='STOFS2Db':
            model_sv = 'STOFS2Db'   
    
        #suffix_TG2 = '_%s_%s' % (station_choice, 'TG_for'+model)        
        suffix_TG2_sv = '_%s_%s' % (station_choice, 'TG_for'+model_sv)        
        suffix_MOD2_sv = '_%s_%s' % (station_choice, model_sv)
        
        #o1 = globals()['elev_res_TG%s' % suffix_TG2]
        o1 = globals()['elev_res_TG%s' % suffix_TG2_sv]
        m1 = globals()['elev_res_MOD%s' % suffix_MOD2_sv]

        print(station_choice, model, suffix_TG2_sv, suffix_MOD2_sv, np.nanmean(o1), np.nanmean(m1))
        
        val_9ithperc, rel_diff_9ithperc_o1_m1 = percentiles_diff(o1, m1)
        
        plt.xlim(-100,100); plt.xlabel('Relative difference (%)'); plt.ylabel('Percentile')
        plt.axvspan(-10, 10, color='gray', alpha=0.1)   # shaded horizontal band between y_min and y_max
        
        plt.plot(rel_diff_9ithperc_o1_m1, val_9ithperc, linestyle='-', marker=marktmp, c=colortmp, label=model)  
    if k==1:
        plt.legend(loc=(0.95, 0.25))
plt.subplots_adjust(wspace=0.3, hspace=0.3)
#plt.savefig(savepath + 'RelativeDifferences_Distributions_tails_OceanModels_res.png', dpi=300, bbox_inches='tight')


### we plot an example of time series of total water level for all models at one station
datapath_allOceanModels = './'
year_ofanalysiss = ['2022']
station_choices = ['Newport_RI']
models = ['TG', 'STOFS2D', 'DOPPIO', 'OSOM', 'NESCOM']
cols = ['k', 'C0', 'C1', 'C2', 'C4']

bias_Mercator_NAVD88 = 0.4275 # from our analysis , avg at Newport, RI for ~2.5 years

xlim1, xlim2 = datetime.datetime(2022,1,1), datetime.datetime(2022,3,1)

station_choice = station_choices[0]
year_ofanalysis = year_ofanalysiss[0]

fig = plt.figure(figsize=(8,6))
for i in range(len(models)):
    model = models[i]

    suffix = ''
    bias = 0
    
    if model=='OSOM':
        suffix = '_interp1hTGs'
    if model=='Mercator':
        bias = bias_Mercator_NAVD88
    if model=='TG':
        lw = 3

    if model!='Mercator':
        time = np.load(datapath_allOceanModels + '%s/time_stacked_%s_%s_%s%s.npy'%(model, model, year_ofanalysis, station_choice, suffix), allow_pickle=True)
        elev = np.load(datapath_allOceanModels + '%s/array_stacked_%s_twl_%s_%s%s.npy'%(model, model, year_ofanalysis, station_choice, suffix))
        
        globals()['time_' + model + year_ofanalysis + station_choice] = time
        globals()['elev_' + model + year_ofanalysis + station_choice] = elev
    
        if i>0:
        
            plt.subplot(4, 1, i)
            if i==1:
                plt.title(station_choice[:-3] + ', ' + station_choice[-2:])
    
            plt.plot(time_TG2022Newport_RI, elev_TG2022Newport_RI, lw=3, c='k')
            plt.plot(time, elev+bias, lw=2, c=cols[i], label=model)
            plt.grid(); plt.axhline(c='grey'); #plt.legend(loc='upper right')#, bbox_to_anchor=(0.9,2.2));
    
            plt.xlim(datetime.datetime(2022, 12, 15), datetime.datetime(2022, 12, 30)); 
            plt.xticks(rotation=15); plt.ylim(-1.5, 2)
            ax = plt.gca(); 
            if i<4:
                ax.tick_params(axis='x', labelbottom=False)
            if i==3:
                plt.ylabel('Total sea level (m)')
            if i==4:              
                plt.xlabel('Time'); 
    
            print(elev.shape)
            globals()['elev_' + model + year_ofanalysis + station_choice] = elev
    

handles, labels = [], []
for ax in fig.axes:
    h, l = ax.get_legend_handles_labels()
    handles.extend(h)
    labels.extend(l)
unique = dict(zip(labels, handles))
plt.legend(unique.values(), unique.keys(), loc=(1.01, 2.35))
#plt.savefig(savepath + 'time_series_models_total_example_2022.png', dpi=300, bbox_inches='tight')


### we plot an example of time series of non-tidal residual water level for all models at one station
year_ofanalysiss = ['2022']

station_choices = ['Newport_RI']

models = ['TG', 'STOFS2D', 'DOPPIO', 'OSOM', 'Mercator', 'NESCOM']
cols = ['k', 'C0', 'C1', 'C2', 'C3', 'C4']

bias_Mercator_NAVD88 = 0.4275 # from our analysis , avg at Newport, RI for ~2.5 years

xlim1, xlim2 = datetime.datetime(2022,1,1), datetime.datetime(2022,3,1)

station_choice = station_choices[0]
year_ofanalysis = year_ofanalysiss[0]

fig = plt.figure(figsize=(8,8))

for i in range(len(models)):
    model = models[i]

    suffix = ''
    bias = 0
    
    if model=='OSOM':
        suffix = '_interp1hTGs'
    if model=='Mercator':
        bias = bias_Mercator_NAVD88
    if model=='TG':
        lw = 3
    time = np.load(datapath_allOceanModels + '%s/time_stacked_%s_%s_%s%s.npy'%(model, model, year_ofanalysis, station_choice, suffix), allow_pickle=True)
    elev_res = np.load(datapath_allOceanModels + '%s/array_stacked_%s_%s_%s%s.npy'%(model, model, year_ofanalysis, station_choice, suffix))
    
    print(model, time.shape, elev_res.shape, time[0], time[-1])
    globals()['time_' + model + year_ofanalysis + station_choice] = time
    globals()['elev_res_' + model + year_ofanalysis + station_choice] = elev_res

    if i>0:
        plt.subplot(5, 1, i)
        if i==1:
            plt.title(station_choice[:-3] + ', ' + station_choice[-2:])

        plt.plot(time_TG2022Newport_RI, elev_res_TG2022Newport_RI, lw=4, c='k')
        plt.plot(time, elev_res+bias, lw=2, c=cols[i], label=model)
        plt.grid(); plt.axhline(c='grey'); #plt.legend(loc='upper right')#, bbox_to_anchor=(0.9,2.2));

        plt.xlim(datetime.datetime(2022, 11, 1), datetime.datetime(2023, 1, 1)); 
        plt.xticks(rotation=15); plt.ylim(-0.5, 1)
        ax = plt.gca(); 
        if i<5:
            ax.tick_params(axis='x', labelbottom=False)
        if i==3:
            plt.ylabel('Non-tidal residual sea level (m)')
        if i==5:              
            plt.xlabel('Time'); 

        print(elev.shape)
        globals()['elev_' + model + year_ofanalysis + station_choice] = elev

handles, labels = [], []
for ax in fig.axes:
    h, l = ax.get_legend_handles_labels()
    handles.extend(h)
    labels.extend(l)
unique = dict(zip(labels, handles))
plt.legend(unique.values(), unique.keys(), loc=(1.01, 2.35))
#plt.savefig(savepath + 'time_series_models_residual_example_2022.png', dpi=300, bbox_inches='tight')

