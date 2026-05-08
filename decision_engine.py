# decision_engine.py
def decision_from_prob(prob: float,
                       long_threshold: float = 0.55,
                       short_threshold: float = 0.45) -> int:
    """
    Convert model probability into trading signal.

    Returns:
        1  -> LONG
        -1 -> SHORT
        0  -> NO TRADE
    """

    if prob >= long_threshold:
        return 1      # LONG
    elif prob <= short_threshold:
        return -1     # SHORT
    else:
        return 0      # NO TRADE
