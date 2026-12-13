#!/usr/bin/env python3
r"""Mask known particles on CryoSPARC micrographs for a subsequent picking pass.

Use Python 3.10+ on a host with project storage access and CryoSPARC 5.1 or later.
Install NumPy, SciPy, mrcfile, and cryosparc-tools that matches the server.
Use `python -m cryosparc.tools login` or supply an instance-info JSON file.

Example
    python mask_picked_particles_on_micrographs.py P123 W1 J42 \
        --micrographs 10 --max-exposures 3 --dry-run

Connect the External job's micrographs output to Template Picker and enable
Use junk mask to exclude candidate centers inside the combined hard mask.
The output references the original micrographs and contains new label files
for the footprints and any inherited junk. Each newly written label file uses
one byte per micrograph pixel plus a small NumPy header.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import import_module
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import sys
import time


__version__ = "0.1.0"

MASK_SLOTS = ("annotation_blob", "junk_mask_params")
PICKER_SLOTS = ("micrograph_blob", "ctf", "mscope_params")
MASK_PATH_FIELDS = ("mask_fsc/path", "fsc_mask_auto/path", "mask_fsc_auto/path", "mask_refine/path", "mask/path")
MASK_OUTPUT_NAMES = ("mask", "mask_fsc", "mask_fsc_auto", "fsc_mask_auto", "mask_refine")
DEFAULT_PROJECTION_PIXEL_SIZE = 3.0
STDOUT_AVAILABLE = True


def uid(value, prefix):
    match = re.fullmatch(rf"{prefix}?([0-9]+)", value.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(f"Use a {prefix} UID such as {prefix}42.")
    return f"{prefix}{int(match[1])}"


def endpoint(value):
    job, separator, output = value.partition(":")
    output = output.strip()
    if separator and not output:
        raise argparse.ArgumentTypeError("Specify JOB or JOB:OUTPUT.")
    return uid(job, "J"), output or None


def endpoint_text(source):
    return ":".join(source)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("project", type=lambda value: uid(value, "P"))
    parser.add_argument("workspace", type=lambda value: uid(value, "W"))
    parser.add_argument("refinement", type=endpoint, metavar="REFINEMENT[:PARTICLES]",
                        help="Job with 3D-aligned particles and a matched volume by default")
    parser.add_argument("--volume", type=endpoint, metavar="JOB[:OUTPUT]",
                        help="Matched volume if it is on another job or has a nonstandard output name")
    parser.add_argument("--mask", type=endpoint, metavar="JOB[:OUTPUT]",
                        help="Use this volume mask. Defaults to the refinement's FSC or refinement mask.")
    parser.add_argument("--mask-field", metavar="FIELD", help="Override the selected mask path field")
    parser.add_argument("--micrographs", type=endpoint, metavar="JOB",
                        help="Exposure job number (e.g. 10 or J10). Choose an output if several match, or pass "
                             "JOB:OUTPUT for unattended runs. Defaults to the nearest compatible result in particle ancestry.")
    parser.add_argument("--junk-masks", type=endpoint, metavar="JOB[:OUTPUT]",
                        help="Take prior masks from this matching exposure result instead of the micrograph source")
    parser.add_argument("--mask-threshold", type=float, default=0.5, metavar="FRACTION",
                        help="3D mask isovalue (default 0.5)")
    parser.add_argument("--projection-threshold", type=float, default=0.1, metavar="FRACTION",
                        help="Minimum interpolated mask value in a projected footprint (default 0.1)")
    parser.add_argument("--projection-pixel-size-A", type=float, default=DEFAULT_PROJECTION_PIXEL_SIZE, metavar="Å",
                        help="Minimum projection sampling in Å/pixel (default 3, 0 uses mask sampling)")
    parser.add_argument("--pad-A", type=float, default=0.0, metavar="Å",
                        help="Expand the new footprints by this hard margin (default 0)")
    parser.add_argument("--junk-soft-edge-A", type=float, default=50.0, metavar="Å",
                        help="Taper for later junk-aware jobs, such as extraction (default 50)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                        help="Parallel CPU micrographs (default up to 4)")
    parser.add_argument("--max-exposures", type=int, metavar="N",
                        help="Pilot on the first N exposures with aligned particles, in input order")
    parser.add_argument("--allow-unmatched-particles", action="store_true",
                        help="Ignore particles missing from an explicitly selected exposure subset")
    parser.add_argument("--project-dir", type=Path, help="Local mount of the project directory")
    parser.add_argument("--instance-info", type=Path, help="Connection JSON, defaults to ~/instance_info.json if present")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check paths and geometry and estimate label storage without creating a job")
    args = parser.parse_args(argv)
    if not 0 < args.mask_threshold <= 1:
        parser.error("--mask-threshold must be in (0, 1].")
    if not 0 < args.projection_threshold <= 1:
        parser.error("--projection-threshold must be in (0, 1].")
    for flag in ("projection_pixel_size_A", "pad_A", "junk_soft_edge_A"):
        if not 0 <= getattr(args, flag) <= 3.4028234663852886e38:
            parser.error(f"--{flag.replace('_', '-')} must be finite and nonnegative.")
    if args.workers < 1 or (args.max_exposures is not None and args.max_exposures < 1):
        parser.error("--workers and --max-exposures must be positive.")
    if args.allow_unmatched_particles and not args.micrographs:
        parser.error("--allow-unmatched-particles requires --micrographs.")
    return args


def status(message):
    global STDOUT_AVAILABLE
    if STDOUT_AVAILABLE:
        try:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
        except OSError:
            STDOUT_AVAILABLE = False


def connect(instance_info):
    from cryosparc.tools import CryoSPARC

    path = (instance_info or Path.home() / "instance_info.json").expanduser()
    info = {}
    if instance_info or path.is_file():
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise RuntimeError(f"Could not read CryoSPARC connection JSON from {path}.") from None
        if not isinstance(info, dict):
            raise ValueError(f"Expected a JSON object in {path}.")
    try:
        cs = CryoSPARC(**info)
        connected = cs.test_connection()
    except Exception:
        connected = False
    if not connected:
        raise RuntimeError("Could not connect to CryoSPARC. Check --instance-info or run "
                           "`python -m cryosparc.tools login`.")
    version = cs.api.config.get_version()
    match = re.match(r"v?(\d+)\.(\d+)", version)
    if not match or tuple(map(int, match.groups())) < (5, 1):
        raise RuntimeError(f"CryoSPARC 5.1 or later is required for junk-aware picking. Server reports {version}.")
    return cs


def spec_slots(spec):
    return {slot.name: slot.dtype for slot in (*spec.slots, *spec.results)}


def choose_micrograph_output(job_uid, matches):
    if not sys.stdin.isatty():
        choices = ", ".join(f"{job_uid}:{name}" for name in matches)
        raise ValueError(f"{job_uid} has several compatible exposure outputs. "
                         f"Pass --micrographs JOB:OUTPUT. Choices are {choices}.")

    choices = {}
    print(f"Choose a micrograph output from {job_uid}.")
    for number, (name, spec) in enumerate(matches.items(), start=1):
        count = ""
        if spec.num_items is not None:
            unit = "exposure" if spec.num_items == 1 else "exposures"
            count = f" ({spec.num_items:,} {unit})"
        print(f"  {number}. {name}{count}")
        choices[str(number)] = name
    while True:
        try:
            response = input("Output number (Enter to cancel): ").strip()
        except (EOFError, KeyboardInterrupt):
            response = ""
        if not response:
            raise ValueError(f"Micrograph output selection cancelled for {job_uid}.")
        if response in choices:
            return choices[response]
        print(f"Enter a number from 1 to {len(choices)}.")


def select_output(job, name, types, required=(), preferred=None, *, prompt=None):
    matches = {
        key: spec for key, spec in job.outputs.items()
        if spec.type in types and spec.num_items != 0 and set(required) <= spec_slots(spec).keys()
    }
    if name is None:
        if preferred in matches:
            name = preferred
        elif len(matches) == 1:
            name = next(iter(matches))
        elif matches and prompt is not None:
            name = prompt(job.uid, matches)
    if name not in matches:
        choices = ", ".join(f"{job.uid}:{key}" for key in matches) or "none"
        raise ValueError(f"Specify a populated {' or '.join(types)} output from {job.uid}. Choices are {choices}.")
    return (job.uid, name), matches[name]


def connect_input(job, name, source, spec, required=(), exclude=()):
    job.add_input(type=spec.type, name=name, min=1, max=1, slots=[
        {"name": key, "dtype": dtype, "required": key in required}
        for key, dtype in spec_slots(spec).items() if key not in exclude
    ])
    if job.connect(target_input=name, source_job_uid=source[0], source_output=source[1]) is False:
        raise RuntimeError(f"Could not connect {endpoint_text(source)} to {name}.")


def read_columns(dataset, names):
    import numpy as np

    missing = set(names) - set(dataset.fields())
    if missing:
        raise ValueError(f"Missing required fields {', '.join(sorted(missing))}.")
    return [np.asarray(dataset[name]) for name in names]


def stored_path_text(value):
    return os.fsdecode(value) if isinstance(value, (str, bytes, os.PathLike)) else ""


def resolve_project_path(project_dir, value):
    return project_dir / Path(stored_path_text(value).removeprefix(">")).expanduser()


def find_mask(project, volume_job, volume_source, volume, mask, mask_field):
    def usable_fields(dataset, candidates):
        return [field for field in candidates if field in dataset.fields()
                and len(dataset) and stored_path_text(dataset[field][0])]

    if mask is None:
        fields = usable_fields(volume, (mask_field,) if mask_field else MASK_PATH_FIELDS)
        if fields:
            return volume_source, None, volume, fields[0]
        choices = [name for name, spec in volume_job.outputs.items()
                   if spec.num_items != 0 and (spec.type == "mask" or name == "mask")]
        name = next((candidate for candidate in MASK_OUTPUT_NAMES if candidate in choices), None)
        if name is None and len(choices) == 1:
            name = choices[0]
        if name is None:
            raise ValueError(f"{endpoint_text(volume_source)} has no unambiguous matched mask. Pass --mask JOB:OUTPUT.")
        mask = (volume_job.uid, name)
    job = project.find_job(mask[0])
    source, spec = select_output(job, mask[1], ("mask", "volume"), preferred="mask")
    dataset = volume if source == volume_source else job.load_output(source[1])
    candidates = (mask_field,) if mask_field else MASK_PATH_FIELDS + ("map/path",)
    fields = usable_fields(dataset, candidates)
    if len(dataset) != 1 or not fields:
        raise ValueError(f"{endpoint_text(source)} must contain one mask with a usable path. Check --mask-field.")
    return source, spec if source != volume_source else None, dataset, fields[0]


def check_mask_grid(project_dir, volume, dataset, field):
    import mrcfile
    import numpy as np

    def geometry(header, path):
        shape = (int(header.header.nz), int(header.header.ny), int(header.header.nx))
        voxel_sizes = np.array([header.voxel_size.x, header.voxel_size.y, header.voxel_size.z])
        axes = tuple(int(header.header[name]) for name in ("mapc", "mapr", "maps"))
        if axes != (1, 2, 3):
            raise ValueError(f"Expected MRC columns, rows and sections to be X, Y and Z in {path}. Got {axes}.")
        if min(shape) < 2 or not np.isfinite(voxel_sizes).all() or not (voxel_sizes > 0).all():
            raise ValueError(f"Expected a 3D map with valid voxel size in {path}.")
        if not np.allclose(voxel_sizes, voxel_sizes[0], rtol=1e-5, atol=0):
            raise ValueError(f"Expected isotropic voxel sizes in {path}.")
        return shape, float(voxel_sizes[0])

    mask_path = resolve_project_path(project_dir, dataset[field][0])
    with mrcfile.open(mask_path, header_only=True) as mrc:
        shape, pixel_size = geometry(mrc, mask_path)
    for slot in ("map", "map_half_A", "map_half_B", "map_sharp"):
        path_field = f"{slot}/path"
        if path_field in volume.fields() and stored_path_text(volume[path_field][0]):
            map_path = resolve_project_path(project_dir, volume[path_field][0])
            with mrcfile.open(map_path, header_only=True) as mrc:
                map_shape, map_psize = geometry(mrc, map_path)
            if map_shape != shape or not math.isclose(map_psize, pixel_size, rel_tol=1e-5):
                raise ValueError(f"Mask {mask_path} grid {shape} at {pixel_size:g} Å differs from "
                                 f"volume {map_path} grid {map_shape} at {map_psize:g} Å.")
            return mask_path, shape, pixel_size
    raise ValueError("The selected volume has no usable map or half-map path for verifying the mask grid.")


def particle_columns(particles):
    import numpy as np

    uids, mic_uids, x, y, poses, shifts = read_columns(particles, (
        "uid", "location/micrograph_uid", "location/center_x_frac", "location/center_y_frac",
        "alignments3D/pose", "alignments3D/shift",
    ))
    n = len(particles)
    centers = np.column_stack((x, y)).astype(np.float64)
    if not n or np.unique(uids).size != n:
        raise ValueError("Aligned particles must be nonempty with unique UIDs.")
    if poses.shape != (n, 3) or shifts.shape != (n, 2) or centers.shape != (n, 2):
        raise ValueError("Expected 3D rotation vectors, X/Y shifts and X/Y location fractions.")
    if not all(np.isfinite(array).all() for array in (poses, shifts, centers)):
        raise ValueError("Particle alignments and locations must be finite.")
    fields = particles.fields()
    pixel_size = (np.asarray(particles["alignments3D/psize_A"], dtype=np.float64).copy()
                  if "alignments3D/psize_A" in fields else np.zeros(n))
    invalid = ~np.isfinite(pixel_size) | (pixel_size <= 0)
    if invalid.any() and "blob/psize_A" in fields:
        pixel_size[invalid] = particles["blob/psize_A"][invalid]
    if not np.isfinite(pixel_size).all() or (pixel_size <= 0).any():
        raise ValueError("Particles require valid alignment or particle blob pixel sizes to convert the shifts.")
    mic_shapes = (np.asarray(particles["location/micrograph_shape"])
                  if "location/micrograph_shape" in fields else None)
    return mic_uids, mic_shapes, centers, poses, shifts * pixel_size[:, None]


def match_particles(exposures, mic_uids, mic_shapes):
    import numpy as np

    exposure_uids, shapes = read_columns(exposures, ("uid", "micrograph_blob/shape"))
    if not len(exposure_uids):
        raise ValueError("The exposure result is empty.")
    order = np.argsort(exposure_uids)
    sorted_uids = exposure_uids[order]
    if np.any(sorted_uids[1:] == sorted_uids[:-1]):
        raise ValueError("The exposure result has duplicate micrograph UIDs.")
    positions = np.searchsorted(sorted_uids, mic_uids).clip(max=len(order) - 1)
    rows = order[positions]
    matched = exposure_uids[rows] == mic_uids
    if mic_shapes is not None:
        known_shape = np.all(mic_shapes > 0, axis=1)
        if np.any(matched & known_shape & np.any(shapes[rows] != mic_shapes, axis=1)):
            raise ValueError("Particle location shapes and matched micrograph shapes disagree.")
    rows[~matched] = -1
    return rows


def exposure_source(project, refinement, explicit, mic_uids, mic_shapes):
    if explicit is not None:
        job = project.find_job(explicit[0])
        source, spec = select_output(job, explicit[1], ("exposure",), PICKER_SLOTS, prompt=choose_micrograph_output)
        return job, source, spec

    # Walk connected particle inputs back to their exposure inputs. An exposure
    # group of the same job can also accompany an External particle subset.
    visited = set()
    tested = set()
    pending = {refinement.uid: refinement}
    while pending:
        next_jobs = {}
        candidates = {}
        for job in pending.values():
            visited.add(job.uid)
            for name, spec in job.outputs.items():
                if spec.type == "exposure" and spec.num_items != 0 and set(PICKER_SLOTS) <= spec_slots(spec).keys():
                    candidates[(job.uid, name)] = (job, spec)
            for group in job.inputs.values():
                if group.type not in ("exposure", "particle"):
                    continue
                for connection in group.connections:
                    if connection.job_uid in pending:
                        parent = pending[connection.job_uid]
                    elif connection.job_uid in next_jobs:
                        parent = next_jobs[connection.job_uid]
                    else:
                        parent = project.find_job(connection.job_uid)
                    if group.type == "particle":
                        if parent.uid not in visited:
                            next_jobs[parent.uid] = parent
                        continue
                    spec = parent.outputs.get(connection.output)
                    if spec and spec.num_items != 0 and set(PICKER_SLOTS) <= spec_slots(spec).keys():
                        if all(wire.version == "F" for wire in connection.results):
                            candidates[(parent.uid, connection.output)] = (parent, spec)

        matches = []
        for key, (job, spec) in candidates.items():
            if key in tested:
                continue
            tested.add(key)
            exposures = job.load_output(key[1], slots=["micrograph_blob"])
            try:
                rows = match_particles(exposures, mic_uids, mic_shapes)
            except ValueError:
                continue
            if (rows >= 0).all():
                matches.append((job, key, spec))
        if len(matches) == 1:
            return matches[0]
        if matches:
            choices = ", ".join(endpoint_text(item[1]) for item in matches)
            raise ValueError(f"Several upstream exposure outputs match. Pass --micrographs. Choices are {choices}.")
        pending = {key: value for key, value in next_jobs.items() if key not in visited}
    raise ValueError("No upstream exposure result with CTF and microscope metadata covers all aligned "
                     "particles on the same grid. Pass --micrographs.")


@dataclass(frozen=True)
class PreparedProjection:
    mask: object
    center_zyx: object
    support_corners_zyx: object
    pixel_size: float


def prepare_projection(mask, voxel_size, threshold, projection_pixel_size):
    """Threshold a 3D mask and retain its original center while cropping and pooling."""
    from itertools import product
    import numpy as np

    mask = np.asarray(mask)
    if mask.ndim != 3 or not mask.size:
        raise ValueError("Projection requires a nonempty 3D mask")
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("Mask voxel size must be positive and finite")
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Mask threshold must be positive and finite")
    if not math.isfinite(projection_pixel_size) or projection_pixel_size < 0:
        raise ValueError("Minimum projection sampling must be finite and nonnegative")
    scale = projection_pixel_size / voxel_size
    if not math.isfinite(scale) or scale >= np.iinfo(np.intp).max:
        raise ValueError("Requested projection sampling is too coarse for this mask grid.")
    factor = max(1, math.ceil(scale - 1e-6))
    # Read mmap-backed masks in slabs. Native maps can have billions of voxels.
    occupied = np.empty(mask.shape, dtype=bool)
    slab_depth = max(1, (2**22) // (mask.shape[1] * mask.shape[2]))
    for start in range(0, len(mask), slab_depth):
        slab = mask[start:start + slab_depth]
        if not np.isfinite(slab).all():
            raise ValueError("The 3D mask contains non-finite voxels.")
        np.greater_equal(slab, threshold, out=occupied[start:start + slab_depth])
    if not occupied.any():
        raise ValueError(f"No 3D mask voxels reach the contour level {threshold:g}")

    bounds = [
        np.flatnonzero(occupied.any(axis=tuple(other for other in range(3) if other != axis)))
        for axis in range(3)
    ]
    lower = np.array([indices[0] for indices in bounds])
    upper = np.array([indices[-1] + 1 for indices in bounds])
    support = occupied[tuple(slice(start, stop) for start, stop in zip(lower, upper))]
    center = (np.asarray(mask.shape) - 1) / 2 - lower
    if factor > 1:
        # Max-pool on the original map lattice. Partial edge blocks would
        # contain only zeros beyond the crop, so they need no actual padding.
        before = lower % factor
        for axis, offset in enumerate(before):
            edges = np.arange(factor - int(offset), support.shape[axis], factor, dtype=np.intp)
            support = np.logical_or.reduceat(support, np.r_[0, edges], axis=axis)
        center = (center + before - (factor - 1) / 2) / factor

    # A zero layer retains the complete trilinear interpolation halo.
    corners = np.array(list(product(*zip(-1 - center, np.asarray(support.shape) - center))))
    return PreparedProjection(
        np.pad(support, 1).astype(np.float32), center + 1, corners, voxel_size * factor,
    )


def project_mask(prepared, pullback_zyx):
    """Return the silhouette and its top-left Z-projected Y/X offsets in mask voxels."""
    import numpy as np
    from scipy.ndimage import affine_transform

    # Row vectors transform from source to output via the transpose of the
    # inverse. With an orthogonal matrix that equals the pullback itself.
    corners = prepared.support_corners_zyx @ pullback_zyx
    phase = -np.mod(prepared.center_zyx, 1.0)
    lower = np.floor(corners.min(axis=0) - phase)
    upper = np.ceil(corners.max(axis=0) - phase)
    origin = lower + phase
    depth, height, width = (upper - lower + 1).astype(int)
    projection = np.zeros((height, width), dtype=np.float32)
    chunk_depth = max(1, 2**21 // (height * width))
    offset = prepared.center_zyx + pullback_zyx @ origin
    for start in range(0, depth, chunk_depth):
        count = min(chunk_depth, depth - start)
        slab = affine_transform(
            prepared.mask, pullback_zyx, offset=offset + start * pullback_zyx[:, 0],
            output_shape=(count, height, width), order=1, prefilter=False,
        )
        np.maximum(projection, slab.max(axis=0), out=projection)
    return projection, origin[1:]


def add_particle_footprints(
    labels, prepared, poses, centers_xy, pixel_size, padding_A,
    *, pose_convention="rotvec_fwd", projection_threshold=0.1,
):
    """Mark particle footprints as label 1 in a Y/X image and count in-frame silhouettes."""
    import numpy as np
    from scipy.ndimage import affine_transform, distance_transform_edt
    from scipy.spatial.transform import Rotation

    if pose_convention not in ("rotvec_fwd", "rotvec_inv", "negrotvec_fwd", "negrotvec_inv"):
        raise ValueError(f"Unknown pose convention {pose_convention!r}")
    if not math.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("Label pixel size must be positive and finite")
    if not math.isfinite(padding_A) or padding_A < 0:
        raise ValueError("Footprint padding must be finite and nonnegative")
    if padding_A / pixel_size > math.hypot(*labels.shape):
        raise ValueError("Footprint padding exceeds the micrograph diagonal.")
    if not 0 < projection_threshold <= 1:
        raise ValueError("Projection threshold must be in (0, 1]")
    poses = np.asarray(poses)
    centers_xy = np.asarray(centers_xy)
    if poses.shape != (len(poses), 3) or centers_xy.shape != (len(poses), 2):
        raise ValueError("Each particle needs one rotation vector and one X/Y center")
    if not np.isfinite(poses).all() or not np.isfinite(centers_xy).all():
        raise ValueError("Particle poses and centers must be finite")
    if not len(poses):
        return 0

    angles = -poses if pose_convention.startswith("neg") else poses
    pullbacks = Rotation.from_rotvec(angles).as_matrix()[:, ::-1, ::-1]
    if pose_convention.endswith("_inv"):
        pullbacks = pullbacks.transpose(0, 2, 1)

    label_shape = np.asarray(labels.shape, dtype=int)
    scale = prepared.pixel_size / pixel_size
    sampling = np.eye(2) / scale
    radius = padding_A / pixel_size
    pad_px = math.ceil(radius)
    count = 0
    for pullback, center_yx in zip(pullbacks, centers_xy[:, ::-1]):
        projected, projected_origin = project_mask(prepared, pullback)
        origin = center_yx + projected_origin * scale
        end = origin + (np.asarray(projected.shape) - 1) * scale
        start = np.maximum(np.floor(origin) - pad_px, -pad_px)
        stop = np.minimum(np.ceil(end) + pad_px + 1, label_shape + pad_px)
        if np.any(start >= stop):
            continue
        start = start.astype(np.intp)
        stop = stop.astype(np.intp)

        footprint = affine_transform(
            projected, sampling, offset=(start - origin) / scale, output_shape=tuple(stop - start),
            order=1, prefilter=False,
        ) >= projection_threshold
        if not footprint.any():
            continue
        if radius >= 1:
            footprint = distance_transform_edt(~footprint) <= radius

        clipped_start = np.maximum(start, 0)
        clipped_stop = np.minimum(stop, label_shape)
        if np.any(clipped_start >= clipped_stop):
            continue
        label_slice = tuple(slice(lo, hi) for lo, hi in zip(clipped_start, clipped_stop))
        mask_slice = tuple(slice(lo, hi) for lo, hi in zip(clipped_start - start, clipped_stop - start))
        in_frame = footprint[mask_slice]
        if in_frame.any():
            labels[label_slice][in_frame] = 1
            count += 1
    return count

MASK_FIELDS = [
    ("annotation_blob/is_annotated", "u4"),
    ("annotation_blob/path", "O"),
    ("annotation_blob/path_small", "O"),
    ("annotation_blob/idx", "u4"),
    ("annotation_blob/shape", "2u4"),
    ("annotation_blob/shape_small", "2u4"),
    ("annotation_blob/psize_A", "f4"),
    ("annotation_blob/psize_A_small", "f4"),
    ("annotation_blob/num_labels", "u4"),
    ("annotation_blob/label_names", "O"),
    ("junk_mask_params/num_labels", "u4"),
    ("junk_mask_params/label_is_junk", "4u1"),
    ("junk_mask_params/dilation_radius_A", "f4"),
    ("junk_mask_params/soft_pad_width_A", "f4"),
]
PARTICLE_JUNK_LABEL_NAMES = "no_label,known_particles,existing_junk,unused"


@dataclass(frozen=True)
class ExistingJunk:
    path: str
    index: int
    shape: tuple
    pixel_size: float
    active_labels: object
    dilation_A: float
    label_count: int
    rewrite_required: bool


def match_junk_exposures(exposures, exposure_rows, junk_exposures):
    """Match a separate junk result by uint64 exposure UID and geometry."""
    import numpy as np

    rows = np.asarray(exposure_rows, dtype=np.intp)
    if junk_exposures is None:
        return exposures, rows

    target_uids = np.asarray(exposures["uid"], dtype=np.uint64)[rows]
    source_uids = np.asarray(junk_exposures["uid"], dtype=np.uint64)
    if not len(source_uids) or np.unique(source_uids).size != len(source_uids):
        raise ValueError("The junk-mask result needs nonempty, unique exposure UIDs.")
    order = np.argsort(source_uids)
    positions = np.searchsorted(source_uids[order], target_uids)
    junk_rows = order[np.minimum(positions, len(order) - 1)]
    matched = source_uids[junk_rows] == target_uids
    if not matched.all():
        raise ValueError(f"The junk-mask result lacks {np.count_nonzero(~matched):,} selected exposure UIDs.")
    fields = set(junk_exposures.fields())
    shape = "micrograph_blob/shape"
    sampling = "micrograph_blob/psize_A"
    if shape in fields and not np.array_equal(exposures[shape][rows], junk_exposures[shape][junk_rows]):
        raise ValueError(f"Junk masks and source micrographs disagree on {shape}.")
    if sampling in fields and not np.allclose(
        exposures[sampling][rows], junk_exposures[sampling][junk_rows], rtol=1e-5, atol=0,
    ):
        raise ValueError(f"Junk masks and source micrographs disagree on {sampling}.")
    return junk_exposures, junk_rows


def existing_junk_records(exposures, rows):
    """Read previous active classes, dilation, and full or preview label paths."""
    import numpy as np

    fields = set(exposures.fields())
    columns = {field: np.asarray(exposures[field]) for field, _ in MASK_FIELDS if field in fields}

    def value(field, row, default):
        return columns[field][row] if field in columns else default

    records = []
    for row in rows:
        if not value("annotation_blob/is_annotated", row, True):
            records.append(None)
            continue
        path = stored_path_text(value("annotation_blob/path", row, ""))
        suffix = "" if path else "_small"
        if not path:
            path = stored_path_text(value("annotation_blob/path_small", row, ""))
        if not path:
            if "annotation_blob/is_annotated" in columns:
                raise ValueError(f"Exposure {int(exposures['uid'][row])} is annotated but has no junk label path.")
            records.append(None)
            continue

        labels = value("junk_mask_params/label_is_junk", row, None)
        configured = labels is not None and value("junk_mask_params/num_labels", row, 1) > 0
        shape = tuple(value(f"annotation_blob/shape{suffix}", row, (0, 0)))
        pixel_size = float(value(f"annotation_blob/psize_A{suffix}", row, 0))
        label_count = int(value("annotation_blob/num_labels", row, 0))
        records.append(ExistingJunk(
            path=path,
            index=int(value("annotation_blob/idx", row, 0)),
            shape=shape,
            pixel_size=pixel_size,
            active_labels=labels if configured else None,
            dilation_A=float(value("junk_mask_params/dilation_radius_A", row, 0)) if configured else 0.0,
            label_count=label_count,
            rewrite_required=bool(
                suffix or "annotation_blob/is_annotated" not in columns
                or not all(shape) or not np.isfinite(pixel_size) or pixel_size <= 0
                or not 1 <= label_count <= 4
                or (configured and (value("junk_mask_params/num_labels", row, 0) != 4 or np.shape(labels) != (4,)))
                or not stored_path_text(value("annotation_blob/label_names", row, "")),
            ),
        ))
    return records


def allocate_junk_output(exposures, mask_source, mask_rows):
    """Allocate annotation slots while preserving input UIDs and prior row metadata."""
    import numpy as np
    from cryosparc.dataset import Dataset

    # Building an explicit schema preserves the label vector on CryoSPARC 5.1,
    # where the generic External job allocator may omit its item shape.
    output = Dataset({"uid": np.asarray(exposures["uid"], dtype=np.uint64)}).add_fields(MASK_FIELDS)
    mask_rows = np.asarray(mask_rows, dtype=np.intp)
    fields = set(mask_source.fields())
    for field, _ in MASK_FIELDS:
        if field in fields:
            values = np.asarray(mask_source[field])[mask_rows]
            if values.shape == output[field].shape:
                output[field][:] = values
    return output


def load_combined_junk_labels(project_dir, record, image_shape, image_psize_A):
    """Bake prior junk selection and dilation into label ID 2 on the micrograph grid."""
    import numpy as np

    path = resolve_project_path(project_dir, record.path)
    labels = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(labels, np.ndarray):
        labels.close()
        raise ValueError(f"Expected a single NumPy label array at {path}.")
    if labels.ndim == 3 and 0 <= record.index < len(labels):
        labels = labels[record.index]
    elif labels.ndim != 2 or record.index != 0:
        raise ValueError(f"Invalid annotation index {record.index} for {path} with shape {labels.shape}.")
    if all(record.shape) and labels.shape != record.shape:
        raise ValueError(f"Annotation {path} shape {labels.shape} disagrees with its metadata {record.shape}.")
    if not labels.size or labels.dtype.kind not in "bui" or labels.min() < 0:
        raise ValueError(f"Expected nonnegative integer junk labels in {path}.")
    if not np.isfinite(record.dilation_A):
        raise ValueError(f"Invalid junk dilation in {path}.")

    if record.active_labels is None:
        junk = labels != 0
    else:
        active = np.asarray(record.active_labels, dtype=bool)
        if active.ndim != 1 or labels.max() >= len(active):
            raise ValueError(f"Junk label IDs exceed the source label selection in {path}.")
        junk = active[labels.astype(np.uint8) if labels.dtype.kind == "b" else labels]

    if record.dilation_A and junk.any() and not junk.all():
        from scipy.ndimage import distance_transform_edt

        pixel_size = record.pixel_size
        if not np.isfinite(pixel_size) or pixel_size <= 0:
            pixel_size = image_psize_A * max(np.asarray(image_shape) / labels.shape)
        radius = abs(record.dilation_A) / pixel_size
        if record.dilation_A > 0:
            junk = distance_transform_edt(~junk) - 0.5 < radius
        else:
            junk = distance_transform_edt(junk) - 0.5 > radius

    if junk.shape != tuple(image_shape):
        # Match the nearest label center in the same field of view.
        rows, cols = (
            np.floor((np.arange(target) + 0.5) * original / target).astype(np.intp)
            for original, target in zip(junk.shape, image_shape)
        )
        junk = junk[np.ix_(rows, cols)]
    if not junk.any():
        return None
    return junk.astype(np.uint8) * 2


def merge_prior_junk(project_dir, record, rendered, image_psize_A):
    """Give previous active junk priority where it overlaps projected labels."""
    import numpy as np

    labels = np.asarray(rendered, dtype=np.uint8)
    if record is not None:
        prior = load_combined_junk_labels(project_dir, record, labels.shape, image_psize_A)
        if prior is not None:
            np.maximum(labels, prior, out=labels)
    return labels


def record_junk_annotation(dataset, row, relative_path, labels_shape, psize_A, soft_edge_A=0.0):
    """Replace one row with the new label image and fully specified junk parameters."""
    for field, value in {
        "annotation_blob/is_annotated": 1,
        "annotation_blob/path": str(relative_path),
        "annotation_blob/path_small": "",
        "annotation_blob/idx": 0,
        "annotation_blob/shape": labels_shape,
        "annotation_blob/shape_small": (0, 0),
        "annotation_blob/psize_A": psize_A,
        "annotation_blob/psize_A_small": 0,
        "annotation_blob/num_labels": 4,
        "annotation_blob/label_names": PARTICLE_JUNK_LABEL_NAMES,
        "junk_mask_params/num_labels": 4,
        "junk_mask_params/label_is_junk": (0, 1, 1, 0),
        "junk_mask_params/dilation_radius_A": 0,
        "junk_mask_params/soft_pad_width_A": soft_edge_A,
    }.items():
        dataset[field][row] = value


def verify_output(project, job_uid, exposures, labels):
    import numpy as np

    actual = project.find_job(job_uid).load_output("micrographs")
    if not np.array_equal(exposures["uid"], actual["uid"]):
        raise RuntimeError("Published exposure UIDs or order differ from the selected source rows.")
    passthrough_excludes = {*MASK_SLOTS, "junk_stats"}
    fields = set(actual.fields())
    for dataset in (exposures, labels):
        for field in dataset.fields():
            if dataset is exposures and field.partition("/")[0] in passthrough_excludes:
                continue
            expected = np.asarray(dataset[field])
            if field not in fields or not np.array_equal(
                expected, np.asarray(actual[field]), equal_nan=expected.dtype.kind in "fc",
            ):
                raise RuntimeError(f"Published exposure field {field} differs from the expected values.")


def write_masks(job, project_dir, exposures, selected_rows, mask_source, mask_rows, grouped,
                particles, prepared, args, *, prior):
    import numpy as np

    uids, all_shapes, all_sampling = read_columns(
        exposures, ("uid", "micrograph_blob/shape", "micrograph_blob/psize_A"),
    )
    centers, poses, shifts_A = particles
    output = allocate_junk_output(exposures.take(selected_rows), mask_source, mask_rows)
    output_dir = project_dir / job.uid / "particle_junk"
    output_dir.mkdir(parents=True, exist_ok=True)

    def write_one(i, row):
        particle_rows = grouped.get(row)
        record = prior[i]
        if particle_rows is None and (record is None or not record.rewrite_required):
            return None, 0
        shape = tuple(int(n) for n in all_shapes[row])
        pixel_size = float(all_sampling[row])
        labels = np.zeros(shape, dtype=np.uint8)
        count = 0
        if particle_rows is not None:
            # Match signal subtraction: center fractions times X/Y image size,
            # minus alignment shifts converted through Å to exposure pixels.
            xy = centers[particle_rows] * shape[::-1] - shifts_A[particle_rows] / pixel_size
            count = add_particle_footprints(
                labels, prepared, poses[particle_rows], xy, pixel_size, args.pad_A,
                projection_threshold=args.projection_threshold,
            )
        if not count and (record is None or not record.rewrite_required):
            return None, 0
        merge_prior_junk(project_dir, record, labels, pixel_size)
        path = output_dir / f"{int(uids[row])}_junk_labels.npy"
        np.save(path, labels, allow_pickle=False)
        return path.relative_to(project_dir).as_posix(), count

    total = len(selected_rows)
    started = updated = time.monotonic()
    event = job.log(f"Preparing junk masks for {total:,} micrographs", name="script_progress")
    total_written = total_masked = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = iter(enumerate(selected_rows))
        pending = deque(pool.submit(write_one, i, row) for i, row in islice(rows, args.workers))
        for i, row in enumerate(selected_rows):
            path, count = pending.popleft().result()
            next_row = next(rows, None)
            if next_row is not None:
                pending.append(pool.submit(write_one, *next_row))
            total_masked += count
            if path:
                record_junk_annotation(output, i, path, tuple(all_shapes[row]), all_sampling[row], args.junk_soft_edge_A)
                total_written += 1
            elif prior[i] is not None and prior[i].active_labels is None:
                # A legacy detector output already has the label image. Attach
                # the same all-nonzero policy without rewriting its pixels.
                output["junk_mask_params/num_labels"][i] = 4
                output["junk_mask_params/label_is_junk"][i] = tuple(0 < k < prior[i].label_count for k in range(4))
                output["junk_mask_params/dilation_radius_A"][i] = 0
                output["junk_mask_params/soft_pad_width_A"][i] = args.junk_soft_edge_A
            now = time.monotonic()
            done = i + 1
            if now - updated >= 10 or done == total:
                elapsed = max(now - started, 1e-6)
                eta = elapsed * (total - done) / done
                line = (f"Processed {done:,}/{total:,} micrographs in {elapsed:.1f} s "
                        f"({done / elapsed:.1f}/s, ETA {eta / 60:.1f} min).")
                if event is None:
                    job.log(line)
                else:
                    job.log(line, id=event)
                status(line)
                updated = now
    if not total_masked:
        raise ValueError("No particle footprints fell on the selected micrographs. Check the mask and particle locations.")
    job.log(f"Placed {total_masked:,} particle footprints and wrote {total_written:,} label files.")
    job.save_output("micrographs", output)
    return output


def run(args):
    import mrcfile
    import numpy as np

    status(f"Connecting to CryoSPARC and finding {args.project}/{args.workspace}.")
    cs = connect(args.instance_info)
    project = cs.find_project(args.project)
    project.find_workspace(args.workspace)
    project_dir = Path(args.project_dir or project.dir).expanduser().resolve()
    if not project_dir.is_dir():
        raise ValueError(f"Project directory {project_dir} is unavailable. Use --project-dir or run on the project host.")

    ref_job = project.find_job(args.refinement[0])
    particle_slots = ("location", "alignments3D")
    particles_source, particles_spec = select_output(
        ref_job, args.refinement[1], ("particle",), particle_slots, "particles",
    )
    volume_job = project.find_job(args.volume[0]) if args.volume else ref_job
    volume_source, volume_spec = select_output(
        volume_job, args.volume[1] if args.volume else None, ("volume",), preferred="volume",
    )
    volume = volume_job.load_output(volume_source[1])
    if len(volume) != 1:
        raise ValueError(f"{endpoint_text(volume_source)} must contain one matched 3D volume.")
    mask_source, mask_spec, mask_dataset, mask_field = find_mask(
        project, volume_job, volume_source, volume, args.mask, args.mask_field,
    )
    status(f"Loading particle locations and 3D alignments from {endpoint_text(particles_source)}.")
    particles = ref_job.load_output(particles_source[1], slots=[
        slot for slot in (*particle_slots, "blob") if slot in spec_slots(particles_spec)
    ])
    mic_uids, mic_shapes, centers, poses, shifts_A = particle_columns(particles)
    exp_job, exp_source, exp_spec = exposure_source(project, ref_job, args.micrographs, mic_uids, mic_shapes)
    status(f"Loading exposure metadata from {endpoint_text(exp_source)}.")
    exposures = exp_job.load_output(exp_source[1])
    particle_rows = match_particles(exposures, mic_uids, mic_shapes)
    unmatched = np.count_nonzero(particle_rows < 0)
    if unmatched and not args.allow_unmatched_particles:
        raise ValueError(f"{unmatched:,} particles have no matching exposure UID. Select another exposure result "
                         "or use --allow-unmatched-particles for an intentional subset.")
    group_lists = defaultdict(list)
    for i, row in enumerate(particle_rows):
        if row >= 0:
            group_lists[int(row)].append(i)
    if not group_lists:
        raise ValueError("No aligned particles match the selected micrographs.")
    selected_rows = (np.array(sorted(group_lists)[:args.max_exposures], dtype=np.intp)
                     if args.max_exposures is not None else np.arange(len(exposures)))
    grouped = {row: np.asarray(group_lists[row], dtype=np.intp) for row in selected_rows if row in group_lists}
    paths, shapes, sampling = read_columns(exposures, (
        "micrograph_blob/path", "micrograph_blob/shape", "micrograph_blob/psize_A",
    ))
    if shapes.shape != (len(exposures), 2) or sampling.shape != (len(exposures),):
        raise ValueError("Expected one Y/X shape and one pixel size per exposure.")
    if not np.isfinite(sampling[selected_rows]).all() or np.any(sampling[selected_rows] <= 0):
        raise ValueError("Selected micrographs have invalid pixel sizes.")
    if np.any(shapes[selected_rows] <= 0) or not all(stored_path_text(paths[row]) for row in selected_rows):
        raise ValueError("Selected micrographs have invalid shapes or empty image paths.")
    if args.pad_A:
        diagonals_A = np.linalg.norm(shapes[selected_rows], axis=1) * sampling[selected_rows]
        if args.pad_A > diagonals_A.min():
            raise ValueError("--pad-A must be no larger than the smallest selected micrograph diagonal.")

    junk_spec = None
    junk_exposures = None
    junk_source = exp_source
    if args.junk_masks:
        junk_job = project.find_job(args.junk_masks[0])
        junk_source, junk_spec = select_output(junk_job, args.junk_masks[1], ("exposure",), ("annotation_blob",))
        junk_exposures = junk_job.load_output(junk_source[1])
    prior_source, prior_rows = match_junk_exposures(exposures, selected_rows, junk_exposures)
    prior = existing_junk_records(prior_source, prior_rows)
    for stored_path in dict.fromkeys(record.path for record in prior if record is not None):
        path = resolve_project_path(project_dir, stored_path)
        if not path.is_file():
            raise FileNotFoundError(f"Prior junk label file is unavailable: {path}. Check --project-dir.")

    path, mask_shape, mask_pixel_size = check_mask_grid(project_dir, volume, mask_dataset, mask_field)
    summary = (f"Projecting {sum(len(rows) for rows in grouped.values()):,} aligned particles from "
               f"{endpoint_text(particles_source)} onto {len(grouped):,} micrographs. Publishing "
               f"{len(selected_rows):,} exposures from {endpoint_text(exp_source)}. "
               f"Skipped {unmatched:,} unmatched particles.")
    settings = (f"Volume {endpoint_text(volume_source)}. Mask {endpoint_text(mask_source)} [{mask_field}]. "
                f"Prior annotations from {endpoint_text(junk_source)}. Mask isovalue {args.mask_threshold:g}, "
                f"projection threshold {args.projection_threshold:g}, hard padding {args.pad_A:g} Å, "
                f"soft edge for rewritten masks {args.junk_soft_edge_A:g} Å.")
    status(summary)
    status(settings)
    written_rows = [row for row, record in zip(selected_rows, prior)
                    if row in grouped or (record is not None and record.rewrite_required)]
    bytes_max = int(np.prod(shapes[written_rows].astype(np.int64), axis=1).sum())
    storage = (f"Matched mask grid {mask_shape} at {mask_pixel_size:g} Å/voxel. Estimated label storage "
               f"up to {bytes_max / 2**30:.2f} GiB plus NumPy headers.")
    status(storage)
    if args.dry_run:
        status("Dry run complete.")
        return

    job = project.create_external_job(args.workspace, title="Mask known particles for second-round picking")
    status(f"Created External job {project.uid}/{job.uid}.")
    connect_input(job, "particles", particles_source, particles_spec, particle_slots)
    connect_input(job, "volume", volume_source, volume_spec)
    connect_input(job, "input_micrographs", exp_source, exp_spec, PICKER_SLOTS, exclude=("junk_stats",))
    if mask_spec is not None:
        connect_input(job, "mask", mask_source, mask_spec)
    if junk_spec is not None and junk_source != exp_source:
        connect_input(job, "prior_junk", junk_source, junk_spec, ("annotation_blob",))
    job.add_output(type="exposure", name="micrographs", slots=list(MASK_SLOTS), passthrough="input_micrographs")
    with job.run():
        job.log(summary)
        job.log(settings)
        job.log(storage)
        with mrcfile.mmap(path, mode="r") as mask:
            prepared = prepare_projection(mask.data, mask_pixel_size, args.mask_threshold, args.projection_pixel_size_A)
        job.log(f"Prepared mask {mask_shape} at {mask_pixel_size:g} Å/voxel. Projection sampling "
                f"{prepared.pixel_size:g} Å/voxel on {args.workers} CPU workers.")
        output = write_masks(job, project_dir, exposures, selected_rows, prior_source, prior_rows, grouped,
                             (centers, poses, shifts_A), prepared, args, prior=prior)

    verify_output(project, job.uid, exposures.take(selected_rows), output)
    status(f"Verified {project.uid}/{job.uid}:micrographs. Connect it to Template Picker and enable Use junk mask.")


def main():
    args = parse_args()
    try:
        for module in ("numpy", "scipy", "mrcfile", "cryosparc.tools"):
            try:
                import_module(module)
            except ImportError:
                raise RuntimeError(f"Could not import {module}. Install NumPy, SciPy, mrcfile, and the "
                                   "cryosparc-tools version matching the server.") from None
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
