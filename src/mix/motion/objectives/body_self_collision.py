import torch

def scoped_body_self_collision(native):
    """Return penetration for nonadjacent body segments, excluding hands."""
    segments = ((0, 9, .09), (9, 12, .09), (1, 4, .055), (2, 5, .055),
                (16, 18, .04), (17, 19, .04), (18, 20, .03), (19, 21, .03))
    pairs = ((0, 4), (0, 5), (0, 6), (0, 7),
             (1, 2), (1, 3), (1, 6), (1, 7),
             (2, 3), (2, 5), (2, 7), (3, 4), (3, 6),
             (4, 5), (4, 7), (5, 6), (6, 7))
    fractions = torch.linspace(.2, .8, 8, device=native.device, dtype=native.dtype)
    points = [native[:, :, a, None] * (1 - fractions[None, None, :, None])
              + native[:, :, b, None] * fractions[None, None, :, None]
              for a, b, _ in segments]
    return torch.stack([torch.relu(segments[a][2] + segments[b][2] -
                                    torch.cdist(points[a], points[b]).amin((-1, -2)))
                        for a, b in pairs], -1)
