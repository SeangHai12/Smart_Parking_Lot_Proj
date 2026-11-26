import unittest

import numpy as np

from app.parking_detection import _fit_parking_grid


class FitParkingGridTests(unittest.TestCase):
    def test_prefers_full_bay_spacing_over_half_spacing(self) -> None:
        line_clusters = [
            {"rho": float(position), "intervals": [(30.0, 330.0)], "support": 100.0}
            for position in range(50, 451, 50)
        ]

        result = _fit_parking_grid(
            line_clusters,
            direction=np.array([1.0, 0.0]),
            normal=np.array([0.0, 1.0]),
            frame_shape=(500, 500, 3),
            min_dimension=500,
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(len(result[1]), 4)

    def test_rejects_too_few_repeated_boundaries(self) -> None:
        line_clusters = [
            {"rho": float(position), "intervals": [(20.0, 220.0)], "support": 80.0}
            for position in (40, 140)
        ]

        result = _fit_parking_grid(
            line_clusters,
            direction=np.array([1.0, 0.0]),
            normal=np.array([0.0, 1.0]),
            frame_shape=(300, 300, 3),
            min_dimension=300,
        )

        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
