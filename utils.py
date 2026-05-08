# utils.py
"""
Utility helpers.
- time_of_day_feature(timestamp) -> sin/cos encoding or fraction of day
"""

import math
import pandas as pd

def time_of_day_feature(ts):
    """
    ts: pandas.Timestamp or datetime
    returns a float encoding time-of-day in [0,1]
    """
    if not isinstance(ts, pd.Timestamp):
        ts = pd.Timestamp(ts)
    seconds = ts.hour*3600 + ts.minute*60 + ts.second
    # trading day fraction (9:15 to 15:30) if you want trading fraction
    return seconds / (24*3600)

# demo
if __name__ == "__main__":
    import pandas as pd
    print(time_of_day_feature(pd.Timestamp.now()))
