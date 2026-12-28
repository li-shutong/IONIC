"""Check the released IONIC model on synthetic inputs, without data or weights."""
import argparse
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("codes", type=Path, help="Path to LEI-Net.github.io/Codes")
    args = parser.parse_args()
    root = args.codes.resolve()
    if not (root / "adap/tune.py").is_file():
        parser.error(f"Expected {root}/adap/tune.py")
    sys.path.insert(0, str(root / "adap"))
    from tune import SolarTEC2Params, N_SOLAR, SOLAR_RANGE
    from dec import ProfileDecoder
    from grid import N_NODES, N_HEIGHT, HEIGHT_MIN_KM, HEIGHT_MAX_KM

    torch.manual_seed(42)
    torch.set_num_threads(2)
    with torch.inference_mode():
        encoder = SolarTEC2Params().eval()
        decoder = ProfileDecoder(head="column").eval()
        decoder.bind_height(torch.linspace(HEIGHT_MIN_KM, HEIGHT_MAX_KM, N_HEIGHT))
        rays = torch.rand(1, 32, 9)
        rays[:, :, 8] *= 50
        time = torch.tensor([[120., 6.]])
        weather = torch.tensor([[(lo + hi) / 2 for lo, hi in SOLAR_RANGE]])
        mask = torch.ones(1, 32, dtype=torch.bool)
        assert weather.shape == (1, N_SOLAR)
        maps = encoder(rays, time, weather, mask)
        density = decoder.decode_volume(maps, chunk=256)
        for name, value, shape in [
            ("maps", maps, (1, 5, N_NODES, N_NODES)),
            ("density", density, (1, N_NODES, N_NODES, N_HEIGHT)),
        ]:
            if tuple(value.shape) != shape or not torch.isfinite(value).all():
                raise RuntimeError(f"Check failed for {name}: {value.shape}")
            print(f"{name}: {tuple(value.shape)}")
    print("Forward pass OK. Random weights and synthetic inputs only.")


if __name__ == "__main__":
    main()
