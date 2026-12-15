# Data

The paper uses the public dataset by M. Boonman, *Greenhouse Sensor Data - 10 minute interval* (Kaggle, 2021):
https://www.kaggle.com/datasets/marcelboonman/greenhouse-sensor-data-10-minute-interval

Download the CSV (a free Kaggle account is needed) and put it here, then:

    python -m scripts.train --csv data/<file>.csv
    python -m benchmark.outage --csv data/<file>.csv

The dataset is not redistributed in this repository; check its licence on Kaggle.
