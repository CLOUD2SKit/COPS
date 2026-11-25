import numpy as np
import xarray as xr
from cops.analysis import is_it_hollow

def run_evaluation():
    print("=========================================================================================")
    print("                      SYNTHETIC IMAGE EVALUATION: is_it_hollow                           ")
    print("=========================================================================================")
    print(f"{'Case Name':<25} | {'Method':<16} | {'is_hollow':<9} | {'max_hole_d':<10} | {'max_edge_d':<10}")
    print("-" * 89)

    cases = {}

    # 1. Solid Block (6x6)
    img1 = np.ones((12, 12), dtype=np.uint8)
    img1[3:9, 3:9] = 0
    cases["1. Solid Block (6x6)"] = img1

    # 2. Single Hole (7x7 outer, 3x3 hole)
    img2 = np.ones((14, 14), dtype=np.uint8)
    img2[3:10, 3:10] = 0
    img2[5:8, 5:8] = 1 # 3x3 hole
    cases["2. Regular Hole (3x3)"] = img2

    # 3. Two Holes Asymmetric (12x12 outer, one 2x2 hole, one 4x4 hole)
    img3 = np.ones((16, 16), dtype=np.uint8)
    img3[2:14, 2:14] = 0
    img3[4:6, 4:6] = 1   # 2x2 hole
    img3[8:12, 8:12] = 1 # 4x4 hole
    cases["3. Two Holes (2x2 & 4x4)"] = img3

    # 4. Touching Image Boundary (Hollow ring touching x=0 and y=0)
    img4 = np.ones((12, 12), dtype=np.uint8)
    img4[0:6, 0:6] = 0
    img4[2:4, 2:4] = 1 # 2x2 hole inside
    cases["4. Touching Boundary"] = img4

    # 5. Single Pixel Hole (5x5 outer, 1x1 hole)
    img5 = np.ones((9, 9), dtype=np.uint8)
    img5[2:7, 2:7] = 0
    img5[4, 4] = 1
    cases["5. Single Pixel Hole"] = img5

    # 6. Split Particle (Two disjoint 3x3 blocks, no holes)
    img6 = np.ones((12, 12), dtype=np.uint8)
    img6[2:5, 2:5] = 0
    img6[8:11, 8:11] = 0
    cases["6. Split Particle"] = img6

    # 7. Irregular Hole (T-shaped hole where max height is 5, narrow width is 1)
    img7 = np.ones((14, 14), dtype=np.uint8)
    img7[2:12, 2:12] = 0 # 10x10 outer block
    # Create T-shaped hole
    img7[4:5, 4:9] = 1   # horizontal bar (height 1, width 5)
    img7[5:9, 6:7] = 1   # vertical bar (height 4, width 1, total vertical span 5 at x=6)
    cases["7. Irregular Hole (T)"] = img7

    for name, img in cases.items():
        da = xr.DataArray(img, dims=("slice", "diode"))
        for method in ("bounding_box", "contour_max_dy"):
            is_hollow, max_edge_d, max_hole_d = is_it_hollow(da, particle_mask=0, method=method)
            print(f"{name:<25} | {method:<16} | {is_hollow:<9} | {max_hole_d:<10} | {max_edge_d:<10}")
        print("-" * 89)

if __name__ == "__main__":
    run_evaluation()
