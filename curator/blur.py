"""Stage 2: gradient-based sharpness with OpenCV."""
import cv2
import numpy as np

SIDE = 1024
GRID = 8


def sharpness(img):
    """Higher = sharper. Does not depend on how dark or low-contrast a photo is.

    A plain "how strong are the edges" score calls every dark photo blurry. So
    fine detail (second-order gradient) is divided by edge strength (first-order
    gradient): a crisp edge has a lot of fine detail for its strength, a soft
    edge has little, whatever the lighting.

    - Left-right and up-down are measured separately and the weaker one counts,
      because camera shake wipes out only one direction.
    - Only the 3 tiles with the most detail count, because a portrait with a soft
      background is a good photo.
    """
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    f = SIDE / max(gray.shape)
    if f != 1:
        gray = cv2.resize(gray, None, fx=f, fy=f,
                          interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)

    def tile_variance(dx, dy):
        g = cv2.Sobel(gray, cv2.CV_64F, dx, dy, ksize=3)
        return np.array([t.var() for row in np.array_split(g, GRID, axis=0)
                         for t in np.array_split(row, GRID, axis=1)])

    detail_x, detail_y = tile_variance(2, 0), tile_variance(0, 2)
    edges_x, edges_y = tile_variance(1, 0), tile_variance(0, 1)
    top = np.argsort(np.minimum(detail_x, detail_y))[-3:]
    ratio = np.minimum(detail_x / (edges_x + 50), detail_y / (edges_y + 50))
    return float(ratio[top].mean())     # +50 keeps flat, empty tiles from exploding
