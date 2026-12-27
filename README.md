

\# Accuracy–Computation Trade-offs in Next-Hour Station-Level Bike-Sharing Departure Forecasting: Evidence from Oslo



\## Authors

\- Harindu Dulaj Kariyawasam Hettitantri

\- Sri Sai Charan Reddy Gattupally



Master's Programme in Business Intelligence  

Dalarna University



\## Project Overview



This study examines the trade-offs between forecasting accuracy and computational requirements when predicting next-hour bicycle departures at individual stations in Oslo.



The study compares Poisson Regression (PR), Random Forest (RF) and Histogram-based Gradient Boosting (HGB) against a weekly seasonal naïve benchmark.



The analysis considers different training histories and predictor groups. Forecasting performance is evaluated using MAE, RMSE and MASE, alongside fitting time, prediction time and peak memory usage.



\## Datasets



\- Oslo City Bike historical trip data.

\- Weather observations from the Norwegian Meteorological Institute's Frost API.

\- Study periods: April–October 2024 and April–October 2025.

\- Final test period: September–October 2025.

\- Final station cohort: 251 stations.

\- Final test observations: 366,962 station-hours.



\## Repository Structure



| Folder | Description |

|---|---|

| config | Experiment settings and software requirements |

| database | DuckDB database |

| data\_raw | Raw trip and weather datasets |

| data\_processed | Processed datasets and modelling inputs |

| logs | Experiment execution and validation logs |

| models | Saved fitted models |

| notebooks | Jupyter notebooks for data preparation and modelling |

| notes | Data preparation and aggregation policies |

| outputs | Model results, evaluation tables and figures |

| scripts | Supporting Python scripts |



\## Software Requirements



The study uses Python, Jupyter Notebook, DuckDB, pandas, NumPy and scikit-learn.



The recorded software dependencies are available in:



config/requirements\_20261021T074910Z\_a00ce8.txt



\## Execution Instructions



1\. Clone the repository using Git and Git LFS.

2\. Install the required Python packages.

3\. Review the storage configuration and update local directory paths as required.

4\. Open the notebooks using Jupyter.

5\. Follow the notebook workflow below:

&#x20;  - Setup\_Check.ipynb

&#x20;  - Storage\_Setup.ipynb

&#x20;  - Download\_Trip\_Data.ipynb

&#x20;  - Data\_Preparation.ipynb

&#x20;  - Model\_Development\_and\_Evaluation.ipynb

6\. Review the generated results in the outputs directory.



A valid Frost client ID is required if weather observations are downloaded again.



\## Main Findings



The weekly seasonal naïve benchmark achieved an MAE of 0.6702 departures per station-hour.



Histogram-based Gradient Boosting with six selected training months achieved the lowest test MAE of 0.5519, representing a reduction of approximately 17.7% relative to the weekly benchmark.



The results demonstrate the importance of considering both forecasting accuracy and computational requirements when selecting model configurations.



\## Supervisor



Satheendra Ravihara Liyanagunawardena



