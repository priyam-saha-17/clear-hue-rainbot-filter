"""Step 1: decode all challenge photos once into work/imgs.npy."""
import os
import numpy as np
from PIL import Image
from common import CHALLENGE, WORK, index, photo_limit

photos = index()["photos"][:photo_limit()]
arr = np.stack([np.asarray(Image.open(os.path.join(CHALLENGE, "data", p["file"])).convert("RGB")) for p in photos])
np.save(os.path.join(WORK, "imgs.npy"), arr)
print("cached", arr.shape)
