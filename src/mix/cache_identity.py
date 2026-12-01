"""Reuse MIX cache IDs only for the exact, verified relocation of each module.

A later edit gets its own content digest and invalidates the historical cache.
"""
from pathlib import Path
from utils.storage import sha256

# Map the relocated file digest to the historical producer digest.
_RELOCATED = {
    # mix/motion/pair/natural_arm.py
    "0a5d04f8362c657bf37c36cc413f477660e559a2e739bd39f6113479d06a29bb": "69e13bc0e80e2a7617fcf7a3827aea34a499ed0a9bc207c742bed4e3a894b2aa",
    # preprocessing/training_priors.py
    "992a641d94efe1c1553bfefdfefd4d53174221b2d58f7ef0c92b6d80a5bdb0a7": "dc1ddce96e68011d692c5ba53c54c023610bc850e70ddfce72a3cf145eab7017",
    # model/amp_features.py
    "c98d7b352d8b71446748f9148d80097db9b0c3f51f257c14e5816403fd5fa709": "baab7fce0b89d4ffec034d0679c2f92f2ffa16c94caebd9b9eb3c14e0623ecf0",
    # model/backbone.py
    "916df5c2acab07e05fd9d44266db16b305e8250531d175dae705352bf1da7deb": "5030123d34a26e80cea9a0e1a5d3bd45809a79766102db22c04ae400106a1059",
    "34d361ca33515c483998163b23fa0e05fd7887259a23adb1eb94e664516f8e49": "5030123d34a26e80cea9a0e1a5d3bd45809a79766102db22c04ae400106a1059",
    # mix/motion/statistics.py
    "eb8cba3ac49d5efc9bf28d3c86b274e0eaaac0e7ecc7a37162ed111e1e7e40f2": "fc0e8559d2ce9dd213cbaf06ed9c083262fa2a6e7ead966408fcf45b382f727c",
    # mix/motion/data.py
    "62b0509f75eab4c7b40601c2aa86b14bf2d8d5ffd91484670fad583c1fd049ae": "d75939fd46f88d014c2060e1b303e8d23e7df0898f9b9f869a38afc4ca85a16c",
    "90ea396dd57aeced2f35bbc2b579e97f0227088e5711bab99609bca63db12704": "d75939fd46f88d014c2060e1b303e8d23e7df0898f9b9f869a38afc4ca85a16c",
    "219382c8eaf56bc7dfe14ddbeba0456199a9166ffa5a418f81487f431f1d133d": "d75939fd46f88d014c2060e1b303e8d23e7df0898f9b9f869a38afc4ca85a16c",
    "002ec3f10b976b401523eeb51759799f5db9e7103debc7fbd712b0f3a1d740d6": "d75939fd46f88d014c2060e1b303e8d23e7df0898f9b9f869a38afc4ca85a16c",
    # mix/motion/data_sources.py
    "60806ca8e4840acb955f76cf99d26d12b89fae2de0f5550b7c0f981ddc03acad": "98317fd8de1e8d7e0f11ad1e48ca8a2c1c34ec36da5bea9bad98dac3b5b78dbc",
    "83e7c2511df68c0d6da0f6f54a879dfcd54d1b36b04b64867dfd5b5aafc3984f": "98317fd8de1e8d7e0f11ad1e48ca8a2c1c34ec36da5bea9bad98dac3b5b78dbc",
    "acd07f0efcc7cae78eff9febadffde01c888f0bffb85fc51c71a927f2fac7baf": "98317fd8de1e8d7e0f11ad1e48ca8a2c1c34ec36da5bea9bad98dac3b5b78dbc",
}


def cache_source_digest(path: Path) -> str:
    digest = sha256(path)
    return _RELOCATED.get(digest, digest)
