import numpy as np

def dropout(x, p, rng=None):
    """
    Apply dropout during training.

    Args:
        x: Input NumPy array.
        p: Dropout probability (0 <= p < 1).
        rng: Optional NumPy random generator.

    Returns:
        (output, dropout_pattern)
    """
    x = np.asarray(x)

    # Generate random values
    if rng is None:
        rand = np.random.random(x.shape)
    else:
        rand = rng.random(x.shape)

    # Keep mask (1 where kept, 0 where dropped)
    mask = (rand >= p)

    scale = 1.0 / (1.0 - p)

    output = x * mask * scale
    dropout_pattern = mask.astype(x.dtype) * scale

    return output, dropout_pattern