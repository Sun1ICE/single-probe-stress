"""Load laws and architecture comparisons for a common mesh representation."""

from functools import partial

from .boge import BOGEGNN
from .contour import ContourGNN
from .controls import (
    Basic,
    GeoScale,
    Late,
    LinearDeep,
    LinearGeo,
    LinearMGN,
    Mask,
    Matrix4,
    OddRadial,
    Paired,
    Radial,
    Reduced,
)
from .graph_unet import GraphUNet
from .graphs import Direct, Matrix, MeshGraphNets
from .operators import DeepONet, GeoOperator

# Stable identifiers for checkpoints. These are signed-stress models.
FACTORIES = {
    "linear_geo": LinearGeo,
    "geo_lno": GeoOperator,
    "matrix": Matrix,
    "direct": Direct,
    "linear_mgn": LinearMGN,
    "mgn": MeshGraphNets,
    "linear_deep": LinearDeep,
    "deeponet": DeepONet,
    "unet": GraphUNet,
    "boge": BOGEGNN,
    "late": Late,
    "radial": Radial,
    "odd_radial": OddRadial,
    "lno_radial": GeoScale,
    "lno_odd": partial(GeoScale, odd=True),
    "odd": partial(Paired, "odd"),
    "basis": partial(Paired, "basis"),
    "projodd": partial(Paired, "projodd"),
    "matrix4": Matrix4,
    "mask": partial(Reduced, "mask"),
    "local": partial(Reduced, "local"),
    "centroid": partial(Reduced, "centroid"),
    "free94": Mask,
}
_BASIC = ("direct", "geo_lno", "linear_geo", "mgn", "linear_mgn", "deeponet", "linear_deep")
FACTORIES.update({f"basic_{name}": partial(Basic, FACTORIES[name]) for name in _BASIC})
LINEAR = frozenset(
    (
        "linear_geo",
        "matrix",
        "linear_mgn",
        "linear_deep",
        "basis",
        "projodd",
        "matrix4",
        "mask",
        "local",
        "centroid",
        "free94",
        "basic_linear_geo",
        "basic_linear_mgn",
        "basic_linear_deep",
    )
)


def make(name):
    """Construct an untrained model with the study widths, depth and load law."""
    if name not in FACTORIES:
        raise ValueError(f"Unknown model {name!r}. Choose from {', '.join(FACTORIES)}")
    return FACTORIES[name]()


__all__ = ["FACTORIES", "LINEAR", "ContourGNN", "LinearGeo", "Matrix4", "make"]
