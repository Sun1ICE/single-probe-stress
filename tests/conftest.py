"""A small conforming plate for tests without a meshing executable."""

import numpy as np
import pytest

from single_probe.mesh import from_mesh


@pytest.fixture
def plate():
    outer = np.array([[-61.0, -70.0], [66.0, -56.0], [71.0, 70.0], [-61.0, 55.0]])
    inner = np.array([[-8.0, -13.0], [14.0, -13.0], [14.0, 9.0], [-8.0, 9.0]])
    tri = []
    for i in range(4):
        j = (i + 1) % 4
        tri.extend([[i, j, i + 4], [j, j + 4, i + 4]])
    return from_mesh(np.vstack((outer, inner)), np.array(tri), outer, [1234.0, 1500.0])
