pyNESCOM is a repository intended to share all the scripts used in the development of the New England SCHISM Ocean Model (NESCOM), a 2D regional configuration of the unstructured ocean model SCHISM (Zhang et al. 2016, https://schism-dev.github.io/schism/master/index.html). The model covers the Northeastern part of the United States of America with a focus on (hourly) sea level. Simulations were made from September 2021 to December 2025. 

This repository includes scripts used to build the grid, pre-processing functions, post-processing and analysis scripts.

The preprocessing folder includes python scripts used for building the files necessary for NESCOM simulations. It uses other already-existing python libraries such as OCSMesh (https://github.com/noaa-ocs-modeling/OCSMesh), pylibs (https://github.com/wzhengui/pylibs) and pyschism (https://github.com/schism-dev/pyschism). The names should be rather explicit and scripts are annotated. 

The postprocessing folder includes scripts that extracts sea level time series from other ocean models (e.g. DOPPIO, OSOM, Mercator, STOFS2D) and compare them and NESCOM against Tide Gauges observations across New England stations, through several statistical performance metrics. 

The associated dataset is accessible at the following public access link: 10.5281/zenodo.24349610.

If any steps of the processing scripts need clarification, do not hesitate to contact me!

Contact: 
pierre_chabert@brown.edu 

Data available at: 
https://doi.org/10.5281/zenodo.24349610

References:
Zhang, Yinglong J., et al. "Seamless cross-scale modeling with SCHISM." Ocean Modelling 102 (2016): 64-81.

Taylor diagram scripts from: 
https://gist.github.com/ycopin/3342888#file-taylordiagram-py
DOI: 10.5281/zenodo.5548061
