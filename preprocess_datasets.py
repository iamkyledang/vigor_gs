"""
VIGOR-GS: add scenes to vigor_gs_data in the same layout as the scenes already there.

vigor_gs_data holds one scene per dataset (3D-FRONT-T/scene_1, VSGD/0758, WayveScene101/scene_001). This script
brings in two more per dataset from Lighting_GS/datasets:

    3D-FRONT-T     scene_2, scene_3
    VSGD           0763, 0806
    WayveScene101  scene_005, scene_025

What the existing scenes are, checked file by file against datasets/ and datasets/initial/:

  * Copies of the raw scene (colmap/images, colmap/sparse/0, colmap/frames.json, split.json, train/, test/, ...)
    with the ORIGINAL glass masks (datasets/initial). The LGNet masks that replaced them in datasets/<ds>/scene_1 and
    scene_001 on 2026-11-17 (lgnet_masks.json) are not used.
  * colmap/masks/<stem>.png: masks aligned with colmap/images, which readVigorSceneInfo requires for every frame.
      - 3D-FRONT-T: synthetic PINHOLE images, colmap/images == the source images, so colmap/masks are the source
        masks unchanged (already in the raw scene; checked here byte for byte).
      - VSGD and WayveScene101: colmap/images were undistorted by COLMAP (VSGD 1920x1080 -> ~1925x1080, Wayve
        1920x1080 fisheye -> ~3270x1225) but the masks were left on the distorted source images. undistort_sources.py
        fits the lost distortion model from SIFT matches and warps the masks (nearest neighbour), writing
        colmap/masks and colmap/source_warp.json (the reader also uses it to mark the black border pixels invalid).
        The existing colmap/masks of VSGD/0758 and scene_001 match this warp of the original masks exactly.
  * colmap/sparse/0/points3D.ply: points3D.bin in the 3DGS format (float32 xyz, zero normals, uint8 rgb).

Left out on purpose: glint/ (GLINT priors) and clean_image/ (reflection-removed images; Revision 2 and the v2
residual design never read them), and leftovers (.colmap-work-*, masks.zip, lgnet_masks.json, reflection_inputs.json,
_reflection_removal/, source_metadata/).

Every scene is assembled in <out_root>/<dataset>/.<scene>.partial and renamed into place only after all checks pass,
so a failed or interrupted run never leaves a half-made scene; an existing scene is never replaced without
--overwrite. Run from any folder with an environment that has numpy, opencv, scipy, Pillow and torch (the one used to
train VIGOR-GS, e.g. Gaussians4D):

    python preprocess_datasets.py --dry_run                       # checks only, nothing written
    python preprocess_datasets.py                                 # all six scenes
    python preprocess_datasets.py --scenes VSGD/0806 3D-FRONT-T/scene_2
    python preprocess_datasets.py --out_root /tmp/vigor_test      # write somewhere else first to inspect

Mask overlays of the fitted warp (red: plain resize, green: warp) go to --preview_root, outside vigor_gs_data.
"""

import filecmp
import json
import os
import shutil
import subprocess
import sys
import time
from argparse import ArgumentParser

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
LIGHTING_GS = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary  # noqa: E402

DEFAULT_SCENES = (
    '3D-FRONT-T/scene_2',
    '3D-FRONT-T/scene_3',
    'VSGD/0763',
    'VSGD/0806',
    'WayveScene101/scene_005',
    'WayveScene101/scene_025',
)
# Datasets whose colmap/images are the source images (no undistortion) vs. undistorted by COLMAP.
PINHOLE_SOURCE = {'3D-FRONT-T'}
UNDISTORTED = {'VSGD', 'WayveScene101'}

# Never copied: priors and reflection-removed images (not used), leftovers of earlier tools, and outputs this script
# regenerates. Names starting with '.' (e.g. .colmap-work-*) are skipped as well.
EXCLUDE_TOP = {'glint', 'clean_image', 'masks.zip', 'lgnet_masks.json', 'reflection_inputs.json', '_reflection_removal',
               'source_metadata', 'source_warp_preview'}
EXCLUDE_COLMAP = {'clean_image', 'source_warp.json'}
SPARSE_FILES = ('cameras.bin', 'images.bin', 'points3D.bin', 'frames.bin', 'rigs.bin')


class SceneError(Exception):
    pass


def log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------------------------------------------- #
# Checks on the source scene (nothing is written before they pass)
# ----------------------------------------------------------------------------------------------------------------- #

def load_scene_meta(scene):
    colmap = os.path.join(scene, 'colmap')
    sparse = os.path.join(colmap, 'sparse', '0')
    for rel in ('colmap/images', 'colmap/frames.json', 'colmap/split.json', 'colmap/sparse/0/cameras.bin',
                'colmap/sparse/0/images.bin', 'colmap/sparse/0/points3D.bin', 'train/images', 'train/masks',
                'test/images', 'test/masks'):
        if not os.path.exists(os.path.join(scene, rel)):
            raise SceneError(f'missing {rel}')
    with open(os.path.join(colmap, 'frames.json')) as f:
        frames = {fr['name']: fr for fr in json.load(f)['frames']}
    with open(os.path.join(colmap, 'split.json')) as f:
        split = json.load(f)
    intrinsics = read_intrinsics_binary(os.path.join(sparse, 'cameras.bin'))
    extrinsics = read_extrinsics_binary(os.path.join(sparse, 'images.bin'))
    return frames, split, intrinsics, extrinsics


def check_source(dataset, scene, initial_scene, allow_regenerated_masks):
    """Consistency of the raw scene; returns {name: (split, camera)} of the frames to keep."""
    if os.path.exists(os.path.join(scene, 'lgnet_masks.json')) and not allow_regenerated_masks:
        raise SceneError('lgnet_masks.json found: the masks were regenerated by LGNet, while vigor_gs_data uses the original '
                         'masks. Point --source_root at datasets/initial, or pass --allow_regenerated_masks.')
    frames, split, intrinsics, extrinsics = load_scene_meta(scene)

    for cam in intrinsics.values():
        if cam.model not in ('PINHOLE', 'SIMPLE_PINHOLE'):
            raise SceneError(f'COLMAP camera {cam.id} is {cam.model}; VIGOR-GS needs undistorted PINHOLE cameras')

    camera_of = {os.path.basename(e.name): e.camera_id for e in extrinsics.values()}
    keep = {}
    for s in ('train', 'test'):
        for name in split.get(s, []):
            if name in keep:
                raise SceneError(f'{name} is in both splits of split.json')
            if name not in camera_of:
                raise SceneError(f'{name} ({s}) is not registered in colmap/sparse/0')
            fr = frames.get(name)
            if fr is None:
                raise SceneError(f'{name} ({s}) is not in colmap/frames.json')
            if fr.get('split') and fr['split'] != s:
                raise SceneError(f'{name}: frames.json says {fr["split"]}, split.json says {s}')
            for key in ('source_image', 'source_mask'):
                if not fr.get(key) or not os.path.exists(os.path.join(scene, fr[key])):
                    raise SceneError(f'{name}: {key} {fr.get(key)!r} does not exist')
            if not os.path.exists(os.path.join(scene, 'colmap', 'images', name)):
                raise SceneError(f'{name}: colmap/images/{name} does not exist')
            keep[name] = (s, camera_of[name])
    if not any(v[0] == 'train' for v in keep.values()):
        raise SceneError('no training frames in split.json')

    # Sizes: source image == source mask for every frame; COLMAP image == its camera.
    for name, (s, cam_id) in keep.items():
        fr, cam = frames[name], intrinsics[cam_id]
        src = Image.open(os.path.join(scene, fr['source_image'])).size
        msk = Image.open(os.path.join(scene, fr['source_mask'])).size
        col = Image.open(os.path.join(scene, 'colmap', 'images', name)).size
        if src != msk:
            raise SceneError(f'{name}: source image {src} and mask {msk} differ in size')
        if col != (cam.width, cam.height):
            raise SceneError(f'{name}: colmap image {col}, camera {cam.id} is {(cam.width, cam.height)}')
        if dataset in PINHOLE_SOURCE and col != src:
            raise SceneError(f'{name}: {dataset} colmap image {col} should equal the source image {src}')

    # Masks must be the original ones: byte-identical to datasets/initial when that copy exists.
    if initial_scene and os.path.isdir(initial_scene) and os.path.realpath(initial_scene) != os.path.realpath(scene):
        differ = [frames[n]['source_mask'] for n in keep
                  if not filecmp.cmp(os.path.join(scene, frames[n]['source_mask']),
                                     os.path.join(initial_scene, frames[n]['source_mask']), shallow=False)]
        for rel in ('colmap/frames.json', 'colmap/split.json', 'colmap/sparse/0/images.bin', 'colmap/sparse/0/cameras.bin'):
            if not filecmp.cmp(os.path.join(scene, rel), os.path.join(initial_scene, rel), shallow=False):
                differ.append(rel)
        if differ:
            raise SceneError(f'{len(differ)} files differ from {initial_scene}, e.g. {differ[0]}; vigor_gs_data uses the original data')
        log(f'    masks and COLMAP metadata identical to {initial_scene}')

    # 3D-FRONT-T: the raw colmap/masks must be the source masks themselves.
    if dataset in PINHOLE_SOURCE and os.path.isdir(os.path.join(scene, 'colmap', 'masks')):
        bad = [n for n in keep if not os.path.exists(os.path.join(scene, 'colmap', 'masks', os.path.splitext(n)[0] + '.png'))
               or not filecmp.cmp(os.path.join(scene, 'colmap', 'masks', os.path.splitext(n)[0] + '.png'),
                                  os.path.join(scene, frames[n]['source_mask']), shallow=False)]
        if bad:
            raise SceneError(f'{len(bad)} colmap/masks differ from the source masks, e.g. {bad[0]}')

    n_train = sum(v[0] == 'train' for v in keep.values())
    cams = {c: (intrinsics[c].width, intrinsics[c].height) for c in sorted({v[1] for v in keep.values()})}
    log(f'    {n_train} train / {len(keep) - n_train} test frames, cameras {cams}, source {src}')
    return keep


# ----------------------------------------------------------------------------------------------------------------- #
# Building the scene
# ----------------------------------------------------------------------------------------------------------------- #

def copy_tree(src, dst, exclude=()):
    os.makedirs(dst, exist_ok=True)
    count = 0
    for entry in sorted(os.listdir(src)):
        if entry.startswith('.') or entry in exclude:
            continue
        s, d = os.path.join(src, entry), os.path.join(dst, entry)
        if os.path.isdir(s):
            count += copy_tree(s, d)
        else:
            shutil.copy2(s, d)
            count += 1
    return count


def copy_scene(dataset, scene, tmp):
    """The raw scene minus EXCLUDE_*; colmap/masks only for 3D-FRONT-T (regenerated for the undistorted datasets)."""
    copied = []
    for entry in sorted(os.listdir(scene)):
        if entry.startswith('.') or entry in EXCLUDE_TOP:
            continue
        s, d = os.path.join(scene, entry), os.path.join(tmp, entry)
        if entry == 'colmap':
            os.makedirs(d, exist_ok=True)
            for sub in sorted(os.listdir(s)):
                if sub.startswith('.') or sub in EXCLUDE_COLMAP or (sub == 'masks' and dataset not in PINHOLE_SOURCE):
                    continue
                if sub == 'sparse':
                    os.makedirs(os.path.join(d, 'sparse', '0'), exist_ok=True)
                    for f in SPARSE_FILES:
                        if os.path.exists(os.path.join(s, 'sparse', '0', f)):
                            shutil.copy2(os.path.join(s, 'sparse', '0', f), os.path.join(d, 'sparse', '0', f))
                elif os.path.isdir(os.path.join(s, sub)):
                    copy_tree(os.path.join(s, sub), os.path.join(d, sub))
                else:
                    shutil.copy2(os.path.join(s, sub), os.path.join(d, sub))
            copied.append('colmap/')
        elif os.path.isdir(s):
            copy_tree(s, d)
            copied.append(entry + '/')
        else:
            shutil.copy2(s, d)
            copied.append(entry)
    log(f'    copied {" ".join(copied)}')


def masks_3dfront(tmp, frames, keep):
    """colmap/masks == source masks (PINHOLE, no undistortion). Fills in any that the raw scene lacks."""
    out = os.path.join(tmp, 'colmap', 'masks')
    os.makedirs(out, exist_ok=True)
    added = 0
    for name in keep:
        target = os.path.join(out, os.path.splitext(name)[0] + '.png')
        if not os.path.exists(target):
            shutil.copy2(os.path.join(tmp, frames[name]['source_mask']), target)
            added += 1
    log(f'    colmap/masks: source masks as is ({added} added, {len(keep) - added} from the raw scene)')


def masks_undistort(tmp, final, args, preview_dir):
    """undistort_sources.py on the assembled scene, then the alignment record is checked."""
    cmd = [sys.executable, os.path.join(HERE, 'undistort_sources.py'), '-s', tmp, '--model', args.model,
           '--max_residual', str(args.max_residual), '--fit_frames', str(args.fit_frames),
           '--check_frames', str(args.check_frames), '--preview', str(args.preview)]
    # clean_image/ is not copied, so undistort_sources.py finds no clean images and warps the masks only.
    log('    ' + ' '.join(cmd[1:]))
    result = subprocess.run(cmd, cwd=HERE)
    if result.returncode != 0:
        raise SceneError(f'undistort_sources.py failed (exit {result.returncode})')

    record_path = os.path.join(tmp, 'colmap', 'source_warp.json')
    with open(record_path) as f:
        record = json.load(f)
    record['scene'] = final  # it recorded the temporary folder
    with open(record_path, 'w') as f:
        json.dump(record, f, indent=2)
    for cam_id, cam in record['cameras'].items():
        for c in cam['checks']:
            if c['max_shift_warp_px'] > args.max_shift or c['psnr_warp'] < c['psnr_resize']:
                raise SceneError(f'camera {cam_id}, {c["name"]}: warped source is off the COLMAP image (max shift '
                                 f'{c["max_shift_warp_px"]:.2f} px > {args.max_shift}, or PSNR warp {c["psnr_warp"]:.2f} '
                                 f'< resize {c["psnr_resize"]:.2f} dB); see {preview_dir}')
        log(f'    camera {cam_id}: {cam["model"]}, residual median {cam["residual_median_px"]:.3f} px, '
            f'max check shift {max(c["max_shift_warp_px"] for c in cam["checks"]):.2f} px, '
            f'{100 * cam["outside_source_fraction"]:.2f}% COLMAP pixels outside the source')

    previews = os.path.join(tmp, 'source_warp_preview')
    if os.path.isdir(previews):
        if os.path.isdir(preview_dir):
            shutil.rmtree(preview_dir)
        os.makedirs(os.path.dirname(preview_dir), exist_ok=True)
        shutil.move(previews, preview_dir)
        log(f'    mask overlays: {preview_dir}')


def write_points_ply(sparse_dir):
    """points3D.bin -> points3D.ply in the 3DGS storePly format (as in the existing scenes)."""
    xyz, rgb, _ = read_points3D_binary(os.path.join(sparse_dir, 'points3D.bin'))
    dtype = [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'),
             ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    data = np.zeros(len(xyz), dtype=dtype)
    data['x'], data['y'], data['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data['red'], data['green'], data['blue'] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {len(xyz)}']
    header += [f'property {"float" if t == "<f4" else "uchar"} {n}' for n, t in dtype] + ['end_header']
    with open(os.path.join(sparse_dir, 'points3D.ply'), 'wb') as f:
        f.write(('\n'.join(header) + '\n').encode('ascii'))
        f.write(data.tobytes())
    log(f'    points3D.ply: {len(xyz)} points')


def verify(tmp, keep):
    """Every kept frame has an aligned mask with some glass; the VIGOR-GS reader loads the scene."""
    frames, _, intrinsics, _ = load_scene_meta(tmp)
    fractions = {'train': [], 'test': []}
    for name, (s, cam_id) in keep.items():
        path = os.path.join(tmp, 'colmap', 'masks', os.path.splitext(name)[0] + '.png')
        if not os.path.exists(path):
            raise SceneError(f'no colmap/masks for {name}')
        mask = np.array(Image.open(path))
        cam = intrinsics[cam_id]
        if mask.shape[:2] != (cam.height, cam.width):
            raise SceneError(f'colmap/masks/{os.path.basename(path)} is {mask.shape[1]}x{mask.shape[0]}, camera is {cam.width}x{cam.height}')
        glass = mask.reshape(mask.shape[0], mask.shape[1], -1).max(axis=2) >= 128  # white = glass
        fractions[s].append(float(glass.mean()))
    for s, fr in fractions.items():
        if fr:
            empty = sum(f == 0 for f in fr)
            log(f'    {s} masks: glass fraction mean {np.mean(fr):.3f}, min {min(fr):.3f}, max {max(fr):.3f}, {empty} without glass')
    if all(f == 0 for f in fractions['train']):
        raise SceneError('every training mask is empty')

    from scene.dataset_readers import readVigorSceneInfo
    info = readVigorSceneInfo(tmp, ignore_clean_images=True)
    if len(info.train_cameras) != len(fractions['train']) or len(info.test_cameras) != len(fractions['test']):
        raise SceneError(f'reader loaded {len(info.train_cameras)}/{len(info.test_cameras)} train/test cameras, '
                         f'expected {len(fractions["train"])}/{len(fractions["test"])}')
    invalid = [float((~c.valid).mean()) for c in info.train_cameras if c.valid is not None]
    if invalid:
        log(f'    reader: invalid (black border) pixels {100 * np.mean(invalid):.2f}% of each COLMAP image')


def process(dataset, scene_name, args):
    src = os.path.join(args.source_root, dataset, scene_name)
    initial = os.path.join(args.initial_root, dataset, scene_name) if args.initial_root else None
    final = os.path.join(args.out_root, dataset, scene_name)
    tmp = os.path.join(args.out_root, dataset, f'.{scene_name}.partial')
    preview_dir = os.path.join(args.preview_root, dataset, scene_name)
    log(f'\n=== {dataset}/{scene_name}  ({src} -> {final})')
    if dataset not in PINHOLE_SOURCE | UNDISTORTED:
        raise SceneError(f'unknown dataset {dataset}; expected one of {sorted(PINHOLE_SOURCE | UNDISTORTED)}')
    if not os.path.isdir(src):
        raise SceneError(f'{src} does not exist')
    if os.path.exists(final) and not args.overwrite:
        raise SceneError(f'{final} already exists; pass --overwrite to rebuild it')

    keep = check_source(dataset, src, initial, args.allow_regenerated_masks)
    if args.dry_run:
        log('    dry run: checks passed, nothing written')
        return

    start = time.time()
    if os.path.exists(tmp):
        shutil.rmtree(tmp)  # a previous interrupted run
    os.makedirs(tmp)
    try:
        copy_scene(dataset, src, tmp)
        frames = load_scene_meta(tmp)[0]
        if dataset in PINHOLE_SOURCE:
            masks_3dfront(tmp, frames, keep)
        else:
            masks_undistort(tmp, final, args, preview_dir)
        write_points_ply(os.path.join(tmp, 'colmap', 'sparse', '0'))
        verify(tmp, keep)
    except BaseException:
        log(f'    failed; the partial scene is left in {tmp} for inspection (removed by the next run)')
        raise
    if os.path.exists(final):  # --overwrite: swap only once the new scene is complete
        old = os.path.join(args.out_root, dataset, f'.{scene_name}.old')
        if os.path.exists(old):
            shutil.rmtree(old)
        os.rename(final, old)
        os.rename(tmp, final)
        shutil.rmtree(old)
    else:
        os.rename(tmp, final)
    log(f'    done in {time.time() - start:.0f} s -> {final}')


def main():
    parser = ArgumentParser(description='Add scenes to vigor_gs_data in the layout of the existing ones')
    parser.add_argument('--scenes', nargs='+', default=list(DEFAULT_SCENES), help='<dataset>/<scene>, default the six new scenes')
    parser.add_argument('--source_root', default=os.path.join(LIGHTING_GS, 'datasets'))
    parser.add_argument('--initial_root', default=os.path.join(LIGHTING_GS, 'datasets', 'initial'),
                        help='pristine copies; masks and COLMAP metadata must match them byte for byte ("" to skip)')
    parser.add_argument('--out_root', default=os.path.join(LIGHTING_GS, 'vigor_gs_data'))
    parser.add_argument('--preview_root', default=os.path.join(LIGHTING_GS, '_diag', 'source_warp_preview'),
                        help='mask overlays of the fitted warp (kept out of vigor_gs_data)')
    parser.add_argument('--model', default='auto', help='distortion model for undistort_sources.py (auto, radial, fisheye)')
    parser.add_argument('--max_residual', type=float, default=1.0, help='median SIFT residual (px) above which a fit is refused')
    parser.add_argument('--max_shift', type=float, default=2.0, help='largest local shift (px) between warped source and COLMAP image')
    parser.add_argument('--fit_frames', type=int, default=10)
    parser.add_argument('--check_frames', type=int, default=6)
    parser.add_argument('--preview', type=int, default=3, help='mask overlays per camera (0 for none)')
    parser.add_argument('--allow_regenerated_masks', action='store_true', help='accept a scene whose masks were replaced (lgnet_masks.json)')
    parser.add_argument('--overwrite', action='store_true', help='rebuild scenes that already exist in --out_root')
    parser.add_argument('--dry_run', action='store_true', help='run the source checks only')
    args = parser.parse_args()
    for key in ('source_root', 'out_root', 'preview_root'):
        setattr(args, key, os.path.abspath(getattr(args, key)))
    args.initial_root = os.path.abspath(args.initial_root) if args.initial_root else None

    failed = []
    for item in args.scenes:
        dataset, _, scene_name = item.strip('/').partition('/')
        try:
            process(dataset, scene_name, args)
        except SceneError as e:
            log(f'    ERROR: {e}')
            failed.append(item)
    log(f'\n{len(args.scenes) - len(failed)}/{len(args.scenes)} scenes ' + ('checked' if args.dry_run else 'ready')
        + (f'; failed: {" ".join(failed)}' if failed else ''))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
