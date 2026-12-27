# Parked car airflow model

Code and data for the paper "How much airflow does a parked car need to stay a given amount cooler in North Indian summer?" by Hemanth Bobbary.

The model estimates how much airflow keeps a parked car a given amount cooler than a closed car. It uses one average cabin temperature and three fitted numbers.

## Files

- `parked_car_model.py`: fits the model, tests it on days it has not seen, and draws the figure
- `arya_2015_tables.csv`: outdoor and cabin temperatures every 10 minutes, 10:00 to 15:00, over six days in May 2015
- `parked_car_model_check.png`: the figure used in the paper

## How to run

You need Python 3 with NumPy, SciPy and Matplotlib.

```
pip install numpy scipy matplotlib
python parked_car_model.py
```

Keep the CSV file in the same folder as the script. The script prints the prediction errors and the airflow estimates, and saves the figure.

## Data source

The temperatures come from Tables 4.1 to 4.3 of Gaurav Arya's dissertation, not from new measurements:

Arya, G. (2015). *Cabin temperature control of a parked car through forced ventilation* (M.E. dissertation). Thapar University, Patiala. https://tudr.thapar.edu/bitstreams/e1c5d57e-d1a0-4d89-bd84-f0adf0342cc8/download

Please cite the dissertation if you use the data.

## Limits

- Airflow was not measured, so results are a percentage of the fans' actual airflow.
- The fans were tested only off and fully on. Values in between are predictions.
- Sunlight is a clear-sky estimate, not a measurement.
- Only 10:00 to 13:00 is used. This cut-off was chosen after looking at the data.

## Use of AI

The code was designed and written by Claude (Anthropic). The goal and needs were laid out by author
