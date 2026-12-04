# Splitting the ratings by time: train, validation and test.
# Train is the oldest part and test is the newest part, so nothing from the future
# is used to predict the past.
TRAIN_FRAC = 0.70
VAL_FRAC = 0.10   # the rest (20%) is the test set


def time_split(ratings, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC):
    """Split by timestamp. The fractions are shares of all ratings.

    Returns train, val, test and the two cutoff timestamps (in seconds).
    A rating goes to train if timestamp <= cut1, to val if cut1 < timestamp <= cut2,
    and to test if timestamp > cut2, so the three parts never overlap.
    """
    cut1 = ratings["timestamp"].quantile(train_frac)
    cut2 = ratings["timestamp"].quantile(train_frac + val_frac)

    train = ratings[ratings["timestamp"] <= cut1]
    val = ratings[(ratings["timestamp"] > cut1) & (ratings["timestamp"] <= cut2)]
    test = ratings[ratings["timestamp"] > cut2]
    return train, val, test, cut1, cut2
