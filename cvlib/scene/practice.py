"""A small made-up scene with exact cameras, to try things out."""

from __future__ import annotations

import shutil

from cvlib.scene.scene import Scene


def practice(name: str = "practice", views: int = 24) -> Scene:
    """Render the practice scene and keep it, with its real surface as ``mesh.ply``."""
    from cvlib.scene import SceneError
    from cvlib.scene import scene as S
    from cvlib.scene.shapes import write_ply
    from cvlib.scene.synthetic import make, mesh

    if not 3 <= views <= 500:
        raise SceneError("views must be between 3 and 500")
    folder = S.new_folder(name)
    try:
        scene = make(folder, views)
        scene.name = name
        S.set_split(scene, S.EVERY)
        write_ply(folder / "mesh.ply", mesh())
        scene.save(folder)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return scene
