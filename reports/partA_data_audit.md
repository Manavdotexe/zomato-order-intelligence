# Part A - Data Cleaning Audit

Missing-cell counts are calculated across `distance_km`, `prep_time_min`, `rider_load`, and `weather`.

| Cleaning stage            |   Rows remaining |   Missing cells |
|:--------------------------|-----------------:|----------------:|
| Raw data                  |            12400 |            1245 |
| Duplicates removed        |            12000 |            1200 |
| Strings standardised      |            12000 |            1440 |
| Data types corrected      |            12000 |            1440 |
| Impossible values removed |            11960 |            1437 |
