"""Target-only silhouettes from the visible USD meshes and calibrated camera rays."""
import cv2
import numpy as np
import warp as wp
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation


def render_mesh(root):
    """Triangulate the rigid carton's rendered prims in its body-local frame."""
    transforms = UsdGeom.XformCache()
    vertices, faces = [], []
    offset = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() not in ("render", "default"):
            continue
        if not prim.IsA(UsdGeom.Mesh):
            raise ValueError(f"Expected visible medicine meshes at {prim.GetPath()}")
        mesh = UsdGeom.Mesh(prim)
        if mesh.GetSubdivisionSchemeAttr().Get() != "none":
            raise ValueError(f"Expected an authored polygonal medicine mesh at {prim.GetPath()}")
        points = np.asarray(mesh.GetPointsAttr().Get())
        matrix = np.asarray(transforms.ComputeRelativeTransform(prim, root)[0])
        vertices.append(points @ matrix[:3, :3] + matrix[3, :3])
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32) + offset
        holes = set(mesh.GetHoleIndicesAttr().Get() or ())
        start = 0
        for index, count in enumerate(mesh.GetFaceVertexCountsAttr().Get()):
            face = indices[start:start + count]
            start += count
            if index not in holes:
                faces.extend((face[0], face[j - 1], face[j]) for j in range(2, count))
        offset += len(points)
    if not faces:
        raise ValueError(f"No visible carton surface at {root.GetPath()}")
    return np.concatenate(vertices).astype(np.float32), np.asarray(faces, dtype=np.int32)


def camera_rays(prim, width, height):
    """Produce one optical-frame (+Z forward, +Y down) ray per sensor pixel."""
    camera = UsdGeom.Camera(prim)
    if (camera.GetProjectionAttr().Get() != "perspective" or camera.GetClippingPlanesAttr().Get()
            or camera.GetShutterOpenAttr().Get() != 0. or camera.GetShutterCloseAttr().Get() != 0.
            or camera.GetFStopAttr().Get() != 0.):
        raise ValueError(f"Expected an instantaneous perspective camera without custom clipping at {prim.GetPath()}")
    near, far = map(float, camera.GetClippingRangeAttr().Get())
    y, x = np.indices((height, width), dtype=np.float64) + .5
    model = prim.GetAttribute("omni:lensdistortion:model").Get()
    native_distortion = model in ("opencvPinhole", "opencvFisheye")
    valid = np.ones((height, width), dtype=bool)
    if native_distortion:
        prefix = f"omni:lensdistortion:{model}:"
        def param(name):
            return prim.GetAttribute(prefix + name).Get()
        source_width, source_height = param("imageSize")
        # Lens coefficients and principal point are expressed in calibration-image units.
        pixels = np.stack((x * source_width / width, y * source_height / height), axis=-1).reshape(-1, 1, 2)
        intrinsic = np.array([[param("fx"), 0., param("cx")], [0., param("fy"), param("cy")], [0., 0., 1.]])
        if model == "opencvPinhole":
            coefficients = [param(k) or 0. for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6",
                                                       "s1", "s2", "s3", "s4")]
            xy = cv2.undistortPointsIter(pixels, intrinsic, np.asarray(coefficients), None, None,
                                         (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, 1.e-12))
        else:
            coefficients = [param(k) or 0. for k in ("k1", "k2", "k3", "k4")]
            xy = cv2.fisheye.undistortPoints(pixels, intrinsic, np.asarray(coefficients))
        # Check inversion in the native image domain. Out-of-domain fisheye
        # points can be returned as large finite sentinel values by OpenCV.
        for start in range(0, len(xy), 8192):
            block = slice(start, start + 8192)
            if model == "opencvFisheye":
                observed = cv2.fisheye.distortPoints(xy[block], intrinsic, np.asarray(coefficients))
            else:
                points = np.column_stack((xy[block, 0], np.ones(len(xy[block]))))
                observed, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), intrinsic, np.asarray(coefficients))
            errors = np.linalg.norm((observed - pixels[block])[:, 0], axis=-1)
            valid.flat[block] = errors < .001
        x, y = xy.reshape(height, width, 2).transpose(2, 0, 1)
    elif model in (None, "", "pinhole"):
        focal = camera.GetFocalLengthAttr().Get()
        x = ((x / width - .5) * camera.GetHorizontalApertureAttr().Get() + camera.GetHorizontalApertureOffsetAttr().Get()) / focal
        y = ((y / height - .5) * camera.GetVerticalApertureAttr().Get() - camera.GetVerticalApertureOffsetAttr().Get()) / focal
    else:
        raise ValueError(f"Unsupported ATOM lens model {model} at {prim.GetPath()}")
    rays = np.stack((x, y, np.ones_like(x)), axis=-1).astype(np.float32)
    rays[~valid] = 0.
    return rays, (near, far, native_distortion)


@wp.kernel(enable_backward=False)
def _intersect(mesh: wp.uint64, rays: wp.array2d(dtype=wp.vec3), camera_to_carton: wp.transform,
               near: float, far: float, radial_clip: bool, output: wp.array2d(dtype=wp.uint8)):
    row, col = wp.tid()
    optical_ray = rays[row, col]
    output[row, col] = wp.uint8(0)
    if optical_ray[2] > 0.:
        # RTX's native OpenCV lenses clip along each ray. The USD perspective
        # frustum has axial near/far planes and the stored ray has optical Z=1.
        ray = wp.transform_vector(camera_to_carton, optical_ray)
        if radial_clip:
            ray = wp.normalize(ray)
        start = wp.transform_get_translation(camera_to_carton) + near * ray
        hit = wp.mesh_query_ray(mesh, start, wp.normalize(ray), (far - near) * wp.length(ray))
        output[row, col] = wp.uint8(hit.result)


class CartonSilhouettes:
    """Keep a rigid target mesh and the three immutable ray tables on the capture device."""

    def __init__(self, target, cameras, width, height, device):
        self.device = str(device)
        self.target_path = str(target.GetPath())
        points, triangles = render_mesh(target)
        self.mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=self.device),
                            indices=wp.array(triangles.ravel(), dtype=wp.int32, device=self.device))
        self.optics = {}
        for view, prim in cameras.items():
            rays, clipping = camera_rays(prim, width, height)
            self.optics[view] = (wp.array(rays, dtype=wp.vec3, device=self.device), clipping)
        self.output = wp.empty((height, width), dtype=wp.uint8, device=self.device)

    def mask(self, view, target_pose, camera_position, camera_quaternion):
        target_inverse = Rotation.from_quat(target_pose[3:]).inv()
        origin = target_inverse.apply(camera_position - target_pose[:3])
        rotation = target_inverse * Rotation.from_quat(camera_quaternion)
        pose = wp.transform(wp.vec3(*origin), wp.quat(*rotation.as_quat()))
        rays, clipping = self.optics[view]
        wp.launch(_intersect, dim=self.output.shape, inputs=[self.mesh.id, rays, pose, *clipping],
                  outputs=[self.output], device=self.device)
        return self.output.numpy().astype(bool)
