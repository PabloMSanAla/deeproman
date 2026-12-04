### Objective

Take L2 Roman Space Telescope images, from a given URI files, stream them, and generate a background substracted mosaic. 

Streming images using: 
```python
from astroquery.mast import MastMissions
import os
import roman_datamodels as rdm

os.environ["MAST_API_TOKEN"] = token

missions = MastMissions(mission='roman')
missions.login(token=token)


model = rdm.open(missions.get_product(uri=uri_given))
data = model.data
```
where the uri_given is the URI of the L2 Roman Space Telescope image to be streamed, and will come from a uri-list file containing multiple URIs.

This will work on l2 images, so you will need to use the conversion to transform to megajanskys per steradian.

### Hadware limitations

The idea is to take >1k l2 Roman Space Telescope images and process them despite hardware limitations using all resources efficiently. However, build it using gpu acceleration.

### Strategy

- Given the list of uri images, find the footprint of the entire image on the sky
- Given the footprint, find center coordinates, and extension in pixels to find the mosaic size
- Stream images from the given URIs using `astroquery.mast` and `roman_datamodels`.
- Project images using the `romancal` package without using intermediate storage
- Once all images are projected, create this iterative process. 
    1. Run `noisechisel-torch` on the projected images 
    2. Using the mask of noisechisel make a model of the background
    3. Combine the background-subtracted images using sigma clipped statistics to create the final mosaic
    4. With the final mosaic, create a better masking using `noisechisel-torch` on the mosaic, and repeat 2. to 3. for the background caracterization and combination process.

2. The model of the background can be set for each interation (also set the number of iters), from constant, to tilt plane, or zernike polinomials up to a given order.


if multiples filters are given in the URI list, the process should be repeated for each filter separately, but the final mosaics should be aligned pixel to pixel, so when checking the footprint, you scan all images. 

Ideas to be memory efficient:
- When reprojecting, save only the image reprojected, but store with it the pixels that corresponds to that image to avoid keeping the entire original image in memory. This is useful to then be able to get the better background model for each image using the final mask of the mosaic. 

- If possible, process images in batches that fit into memory, rather than loading all images at once. This will help to manage memory usage efficiently while still allowing for GPU acceleration.

- Use memory-mapped files or similar techniques to handle large datasets without loading everything into RAM at once if not possible. This can be particularly useful for intermediate projected images and background models.


### Intermediate storage

You can save intermidite products, like final mosaics for a given uri_list (match sha256 of the uri_list to identify it) and reuse them later to avoid recomputation.
However, try to be most efficient to not store unnecessary intermediate products and only save what is needed to avoid recomputation when the resulting producst are light and not memory expensive.

Add figures for the intermediate products, such as the projected images, masking process, background models,  and final mosaics to visualize the processing steps and results.

### Harward constrains

Use pytorch, that will be tested in a apple machine with GPU acceleration, but then deploy into a NVIDIA with 96GB of RAM. 