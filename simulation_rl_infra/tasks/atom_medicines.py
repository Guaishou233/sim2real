"""Select textured rigid medicine packages in the ATOM tabletop USD."""
from __future__ import annotations

import csv
from dataclasses import dataclass

from simulation_rl_infra.paths import assets_dir


@dataclass(frozen=True)
class Medicine:
    product_id: str
    name: str
    size_m: tuple[float, float, float]

    @property
    def suffix(self) -> str:
        return f"/MedicinePool/{self.product_id}"


def medicine_catalog() -> tuple[Medicine, ...]:
    index = assets_dir() / "objects/medicines/index.csv"
    with index.open(encoding="utf-8-sig", newline="") as stream:
        return tuple(
            Medicine(
                product_id=row["product_id"],
                name=row["drug_name"],
                size_m=(float(row["size_x_m"]), float(row["size_y_m"]), float(row["size_z_m"])),
            )
            for row in csv.DictReader(stream)
        )


class MedicinePool:
    """After runtime.reset(), reveal three packages; the rest stay on the storage shelf."""

    def __init__(self, runtime, catalog=None):
        from pxr import UsdGeom

        self.catalog = medicine_catalog() if catalog is None else catalog
        expected = {m.suffix for m in self.catalog}
        available = {p for p in runtime.bodies.assets if p.startswith("/MedicinePool/")}
        if expected != available or len(expected) != len(self.catalog):
            raise ValueError("药品索引与 ATOM 场景中的刚体不匹配")
        self._objects = {
            m.suffix: UsdGeom.Imageable(runtime.sim.stage.GetPrimAtPath(runtime.scene_root + m.suffix))
            for m in self.catalog
        }
        self._previous = ()

    def select(self, rng) -> tuple[Medicine, ...]:
        selected = tuple(self.catalog[i] for i in rng.choice(len(self.catalog), size=3, replace=False))
        for medicine in self._previous:
            self._objects[medicine.suffix].MakeInvisible()
        for medicine in selected:
            self._objects[medicine.suffix].MakeVisible()
        self._previous = selected
        return selected
