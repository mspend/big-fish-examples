# run this in an environment with cellpose, such as the merfish3d environment

# last time it ran for 3.4 hours

import argparse
from pathlib import Path
import numpy as np
from tifffile import imread, imwrite
from cellpose import models, io
from tifffile import TiffWriter

def parse_args():
    parser = argparse.ArgumentParser(
        description="Segment fiducial channel using Cellpose"
    )
    parser.add_argument(
        "root_path",
        type=Path,
        help="Root experiment folder (example: /data/smFISH/20251028_bartelle_smFISH_mm_microglia_newbuffers)",
    )
    return parser.parse_args()

def main(root_path: Path):

    root_path = Path(root_path).expanduser().resolve()

    # Enable Cellpose progress/logging
    io.logger_setup()

    # -----------------------------------------------------------------------------
    # Input/output
    # -----------------------------------------------------------------------------

    input_path = root_path / "fused" / "fused_fiducial.ome.tiff"
    output_path = root_path / "big_fish" / "segmentation"

    output_path.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------------
    # Load image
    # -----------------------------------------------------------------------------

    img = imread(input_path)

    print(f"Image shape: {img.shape}")

  # Obtain camera metadata
    metadata_path = root_path / "scan_metadata.csv"
    metadata = pd.read_csv(metadata_path, index_col=0)
    yx_voxel_um = metadata['yx_voxel_um'][0] 


    if img.ndim > 2:
        # create max projection
        max_projection = np.max(np.squeeze(img), axis=0)
        print(img.shape)

        filename = "fused_max_projected_fiducial.ome.tiff"

        filename_path = (
            output_path
            / Path(filename)
        )
        with TiffWriter(filename_path, bigtiff=True) as tif:
            metadata = {
                "axes": "YX",
                "SignificantBits": 16,
                "PhysicalSizeX": float(yx_voxel_um),
                "PhysicalSizeXUnit": "µm",
                "PhysicalSizeY": float(yx_voxel_um),
                "PhysicalSizeYUnit": "µm",
            }
            options = {
                "compression": "zlib",
                "compressionargs": {"level": 8},
                "predictor": True,
                "photometric": "minisblack",
                "resolutionunit": "CENTIMETER",
            }
            tif.write(
                max_projection,
                resolution=(
                    1e4 / float(yx_voxel_um),
                    1e4 / float(yx_voxel_um),
                ),
                **options,
                metadata=metadata,
            )    

    # test bright, dim, dense, and sparse regions

    # test = img[10000:12000, 8000:10000]

    # test_image = output_path / "test_image.tif"

    # imwrite(
    #     test_image,
    #     test,
    #     compression="zlib",
    # )

    # -----------------------------------------------------------------------------
    # Load CPSAM model
    # -----------------------------------------------------------------------------

    model = models.CellposeModel(gpu=False)

    # -----------------------------------------------------------------------------
    # Run segmentation
    # -----------------------------------------------------------------------------

    masks, flows, styles = model.eval(
        img,
        diameter= 120, # test if tiled normalization is better than global normalization for images with high variability
        normalize={"tile_norm_blocksize": 512}, # lower cellprob threshold to find more cells. Lowering it allows lower-confidence pixels to participate in mask creation.
        cellprob_threshold=-1.0, # increase flow_threshold to get more cells. Masks whose predicted flows don't agree sufficiently with the flows reconstructed from the proposed ROI are discarded.
        flow_threshold=0.7, 
        )

    print(f"Found {masks.max()} cells")

    del flows
    del styles

    # -----------------------------------------------------------------------------
    # Save masks as TIFF
    # -----------------------------------------------------------------------------

    dtype = np.uint16 if masks.max() < 65535 else np.uint32

    masks_path = output_path / "fiducial_no_downsampling_masks.ome.tiff"

    imwrite(
        masks_path,
        masks.astype(dtype),
        compression="zlib",
    )

    print(f"Saved masks to {output_path}")

if __name__ == "__main__":
    args = parse_args()
    main(args.root_path)