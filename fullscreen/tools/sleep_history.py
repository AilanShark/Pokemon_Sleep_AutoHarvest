"""Reusable historical observations. Only checksummed numeric masks and JSON cross processes."""
import dataclasses
import hashlib
import json
import os
import re
import struct
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np

import patrol_guard as guard
from sleep_vision import Target, View, WORK, as_canvas

MAX_ENTRY_BYTES = 2 * 1024 * 1024
_MAGIC = b'PMSH01'
_MASKS = ('ground_mask', 'motion_mask', 'visible_floor', 'sweep_block')
_TARGETS = ('targets', 'observed_drops', 'offscreen_drops')
_VALUES = ('home', 'helpers', 'unresolved_bubbles', 'feet_checks', 'reframe_bubbles',
           'feet_regions', 'scene_status', 'hud_verified', 'scene_key', 'top_overlay',
           'home_snorlax', 'island_match', 'unresolved_bubble_points')
_ASSETS = ('anchors', 'anchor_ids', 'lower_anchors', 'templates', 'bubbles', 'dark_goal',
           'icon_help_refs', 'island_db', 'island_facilities', 'home_templates', 'scene_references',
           'heracross_mask', 'shuckle_shell', 'cactus', 'heracross_lapis', 'drop_templates', 'shade_lut')


def _digest_value(h, value):
    if isinstance(value, np.ndarray):
        h.update(b'a' + value.dtype.str.encode() + str(value.shape).encode() + b'\0')
        h.update(memoryview(np.ascontiguousarray(value)))
    elif isinstance(value, View):
        _digest_value(h, (value.scene_key, value.image, value.motion_mask))
    elif isinstance(value, dict):
        h.update(b'd')
        for key in sorted(value):
            _digest_value(h, (key, value[key]))
        h.update(b';')
    elif isinstance(value, (list, tuple)):
        h.update(b'l')
        for item in value:
            _digest_value(h, item)
        h.update(b';')
    else:
        if isinstance(value, np.generic):
            value = value.item()
        h.update(json.dumps(value, sort_keys=True, ensure_ascii=True).encode() + b'\0')


def _environment(vision):
    env = getattr(vision, '_scene_env', None)
    if not env or env.get('scene') != 'taupe_hollow':
        return None
    cached = getattr(vision, '_history_environment', None)
    if cached is not None:
        return cached
    from sleep_camera import TARGET_BOUNDS_SHA256, TARGET_FOLDER
    camera_sha = None
    bounds = TARGET_FOLDER / 'bounds.json'
    if bounds.is_file():
        raw = bounds.read_bytes()
        if hashlib.sha256(raw).hexdigest() != TARGET_BOUNDS_SHA256:
            return None
        calibration = json.loads(raw)
        if calibration.get('environment') == env:
            center = calibration['center']
            camera_sha = hashlib.sha256((TARGET_FOLDER / center['file']).read_bytes()).hexdigest()
            if camera_sha != center['sha256']:
                return None
    camera = getattr(vision, '_scene_camera', None)
    if camera is not None and camera.data.get('sha256') != camera_sha:
        return None
    h = hashlib.sha256()
    for path in guard.code_files(Path(__file__).resolve().parent):
        _digest_value(h, (path.name, hashlib.sha256(path.read_bytes()).hexdigest()))
    _digest_value(h, (env, camera_sha, cv2.getBuildInformation(), np.__version__, WORK))
    for field in _ASSETS:
        _digest_value(h, (field, getattr(vision, field)))
    vision._history_environment = h.hexdigest()
    return vision._history_environment


def entry_path(vision, source, cache_dir):
    source = Path(source)
    if source.suffix.lower() != '.png' or not re.fullmatch(r'[0-9a-f]{64}', source.stem):
        raise ValueError('歷史圖未以 SHA-256 命名')
    environment = _environment(vision)
    if environment is None:
        raise ValueError('未綁定歷史觀測環境')
    path = Path(cache_dir).resolve() / environment / (source.stem + '.hist')
    native = str(path)
    if os.name == 'nt' and len(native) >= 240 and not native.startswith('\\\\?\\'):
        native = 'UNC\\' + native[2:] if native.startswith('\\\\') else native
        return Path('\\\\?\\' + native)
    return path


def _tuple(value):
    return tuple(_tuple(item) for item in value) if isinstance(value, list) else value


def _green_history_ready(view):
    # Only a full, clean, bound frame may be stored. Exact source, recognizer,
    # illumination, device profile, build and mask checks are still mandatory.
    m = getattr(view,'island_match',None)
    return (view.scene_key == 'greengrass_isle' and view.scene_status=='CAMP_READY'
            and isinstance(m,(tuple,list)) and len(m)==4 and m[0]==view.scene_key
            and not view.top_overlay and not (view.stage_timing or {}).get('fast_preflight')
            and not getattr(view,'_stationary_ref_id',None))

def _precomputed_features(view, prepare_vision):
    """Only the separate offline builder may request this optional numeric block."""
    feature = getattr(prepare_vision, "_background_features", None)
    if (feature is None or view.image.flags.writeable or view.motion_mask.flags.writeable
            or view.image.dtype != np.uint8 or view.image.shape != (*WORK[::-1],3)):
        return None
    try:
        # Never set a history flag on a live frame. No pair, transform, click
        # coordinate or mutable memory is transferred to the new process.
        proxy = dataclasses.replace(view)
        proxy._historical_view = True
        feature(proxy)
        return _keep_terrain(proxy, 512*1024)
    except (AttributeError, TypeError, ValueError, cv2.error):
        return None


def _write(path, view, *, historical=False, prepare_vision=None):
    green = historical and _green_history_ready(view)
    if (not view.camp or (view.scene_key != 'taupe_hollow' and not green) or not view.hud_verified
            or view.illumination or view.image is None or getattr(view, '_stationary_ref_id', None) is not None):
        return False
    packed = []
    for field in _MASKS:
        mask = getattr(view, field)
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.shape != WORK[::-1]
                or np.any((mask != 0) & (mask != 255))):
            return False
        packed.append(np.packbits(mask).tobytes())
    meta = {field: getattr(view, field) for field in _VALUES}
    for field in _TARGETS:
        meta[field] = [dataclasses.astuple(target) for target in getattr(view, field)]
    meta.update(source=path.stem, environment=path.parent.name,
                rgb=hashlib.sha256(memoryview(np.ascontiguousarray(view.image))).hexdigest())
    terrain = b""
    if green:
        meta['green_history_schema']=1
        if prepare_vision is not None:
            terrain = _precomputed_features(view,prepare_vision) or b""
            if terrain:
                meta["terrain_bytes"]=len(terrain)
    info = json.dumps(meta, separators=(',', ':'), default=lambda n: n.item()).encode()
    body = zlib.compress(struct.pack('<I', len(info)) + info + b''.join(packed) + terrain, 1)
    data = _MAGIC + hashlib.sha256(body).digest() + body
    if len(data) > MAX_ENTRY_BYTES:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as output:
            temp = Path(output.name)
            output.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return True


def _load(path, work):
    try:
        with path.open('rb') as stream:
            data = stream.read(MAX_ENTRY_BYTES + 1)
        if (len(data) > MAX_ENTRY_BYTES or not data.startswith(_MAGIC)
                or hashlib.sha256(data[38:]).digest() != data[6:38]):
            return None
        z = zlib.decompressobj()
        plain = z.decompress(data[38:], MAX_ENTRY_BYTES + 1)
        if not z.eof or z.unused_data or len(plain) > MAX_ENTRY_BYTES:
            return None
        size, = struct.unpack_from('<I', plain)
        pixels = WORK[0] * WORK[1]
        stride = (pixels + 7) // 8
        masks_end = 4 + size + len(_MASKS)*stride
        if size > 256*1024 or len(plain)<masks_end:
            return None
        meta = json.loads(plain[4:4 + size])
        if not isinstance(meta,dict):
            return None
        extra = meta.get("terrain_bytes",0)
        if (type(extra) is not int or not 0 <= extra <= 512*1024 or masks_end+extra != len(plain)
                or extra and meta.get("scene_key")!="greengrass_isle"):
            return None
        if (meta['environment'] != path.parent.name or meta['source'] != path.stem
                or meta['scene_key'] not in ('taupe_hollow','greengrass_isle') or not meta['hud_verified']
                or meta['rgb'] != hashlib.sha256(memoryview(np.ascontiguousarray(work))).hexdigest()):
            return None
        view = View(True, image=work)
        for field in _VALUES:
            setattr(view, field, _tuple(meta[field]))
        if view.scene_key == 'greengrass_isle':
            if meta.get('green_history_schema')!=1 or not _green_history_ready(view):
                return None
        for field in _TARGETS:
            setattr(view, field, tuple(Target(*_tuple(row)) for row in meta[field]))
        bits = np.frombuffer(plain, dtype=np.uint8, offset=4 + size)
        for i, field in enumerate(_MASKS):
            mask = np.unpackbits(bits[i*stride:(i+1)*stride], count=pixels).reshape(WORK[::-1]) * 255
            mask.setflags(write=False)
            setattr(view, field, mask)
        work.setflags(write=False)
        if extra:
            # Original PNG, work bytes, mask and environment were independently
            # checked. A mismatched signature must take the full path.
            _restore_terrain(view,plain[masks_end:])
            if "features" not in view.background_cache:
                return None
        return view
    except (OSError, TypeError, ValueError, OverflowError, IndexError, KeyError, struct.error, zlib.error):
        return None


def _image(source):
    raw = Path(source).read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('歷史圖無法解碼')
    return as_canvas(image), hashlib.sha256(raw).hexdigest()


def verify_entry(vision, source, cache_dir):
    try:
        path = entry_path(vision, source, cache_dir)
        frame, actual = _image(source)
        return actual == path.stem and _load(path, cv2.resize(frame, WORK, interpolation=cv2.INTER_AREA)) is not None
    except (OSError, ValueError, cv2.error):
        return False


def _lighting_copy(cached):
    """Only the numeric terrain of a verified, immutable PNG may follow the clone."""
    clone = dataclasses.replace(cached)
    src = cached.background_cache
    if (cached.scene_key == "greengrass_isle" and cached.image is not None
            and cached.motion_mask is not None and clone.image is cached.image
            and clone.motion_mask is cached.motion_mask
            and not clone.image.flags.writeable and not clone.motion_mask.flags.writeable
            and src.get("ids") == (id(clone.image), id(clone.motion_mask))
            and "features" in src and "signature" in src
            and not src["features"][1].flags.writeable):
        clone.background_cache.update({k:src[k] for k in ("ids","signature","features")})
    return clone


def _observe(vision, source, cache_dir, *, offline=False):
    try:
        frame, actual = _image(source)
    except (OSError, ValueError, cv2.error):
        return None, False
    if re.fullmatch(r'[0-9a-f]{64}', Path(source).stem) and actual != Path(source).stem:
        return None, False
    path = None
    if (actual == Path(source).stem and getattr(vision, '_scene_env', None)
            and getattr(vision, '_scene_reference', None) is None):
        try:
            path = entry_path(vision, source, cache_dir)
        except (ValueError, OSError):
            path = None
    if path is None:
        return vision.inspect(frame), False
    if path.is_file():
        work = cv2.resize(frame, WORK, interpolation=cv2.INTER_AREA)
        prepared, exposure = vision._normalise_illumination(frame, work)
        if prepared is frame and not exposure:
            cached = _load(path, work)
            if cached is not None:
                if cached.scene_key=='greengrass_isle':
                    vision._last_island=cached.island_match
                    vision._last_top_overlay=False
                    vision._night_cave_unresolved=False
                # A historical record can supply geometry and identity to the ledger.
                # It cannot supply a live inspection, body preflight or a click coordinate.
                vision._lighting_reference = _lighting_copy(cached)
                vision._inspection_key, vision._inspection_view = None, None
                cached._verified_png = actual
                return cached, True
    view = vision.inspect(frame)
    if (path is not None and isinstance(view,View) and _green_history_ready(view) and view.camp and view.hud_verified
            and not view.illumination and view.image is not None and not view.image.flags.writeable
            and np.array_equal(view.image,cv2.resize(frame,WORK,interpolation=cv2.INTER_AREA))):
        view._verified_png = actual
    try:
        return view, _write(path, view, historical=True, prepare_vision=vision if offline else None)
    except OSError:
        return view, False


def observe(vision, source, cache_dir):
    return _observe(vision, source, cache_dir)[0]


def prepare(vision, source, cache_dir):
    return _observe(vision, source, cache_dir, offline=True)[1]


def remember(vision, source, view, cache_dir):
    inspected = getattr(vision, '_inspection_view', None)
    if (inspected is None or inspected.image is not view.image or inspected.motion_mask is not view.motion_mask
            or inspected._preflight_static is None or view._preflight_static is not inspected._preflight_static
            or getattr(vision, '_scene_reference', None) is not None):
        return
    try:
        path = entry_path(vision, source, cache_dir)
        if not path.exists():
            frame, actual = _image(source)
            key = hashlib.blake2b(memoryview(np.ascontiguousarray(frame)), digest_size=16).digest()
            if actual == path.stem and key == vision._inspection_key:
                _write(path, inspected)
    except (ValueError, OSError, cv2.error):
        pass

# In-memory only. Keypoints carry subpixel coordinates, scale, orientation,
# response, octave and class ID. Pack the numeric fields, never a View, an
# input location, a registration result, an ndarray alias or a Python object.
_TERRAIN_POINT = struct.Struct("<5f2i")
_TERRAIN_DESC = 128 * 4


def _terrain_signature(view):
    # Exactly the key in Vision._background_features, including the mask.
    return tuple(hashlib.blake2b(memoryview(np.ascontiguousarray(a)), digest_size=12).digest()
                 for a in (view.image, view.motion_mask))


def _keep_terrain(view, budget):
    """Within the existing mask entry's byte limit; ordinary fallback on a miss."""
    cache = view.background_cache
    if (not isinstance(cache, dict) or not getattr(view, "_historical_view", False)
            or view.motion_mask.flags.writeable or view.image.flags.writeable
            or cache.get("ids") != (id(view.image), id(view.motion_mask))):
        return None
    try:
        points, desc = cache["features"]
        n = len(points)
        if (not 1 <= n <= 650 or not isinstance(desc, np.ndarray)
                or desc.dtype != np.float32 or desc.shape != (n, 128)
                or 56 + n*(_TERRAIN_POINT.size + _TERRAIN_DESC) > budget
                or not np.isfinite(desc).all()):
            return None
        signature = _terrain_signature(view)
        if cache.get("signature") != signature:
            return None
        payload = b"".join(signature) + b"".join(
            _TERRAIN_POINT.pack(*p.pt, p.size, p.angle, p.response, p.octave, p.class_id)
            for p in points) + desc.astype("<f4", copy=False).tobytes()
        return hashlib.sha256(payload).digest() + payload
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError, struct.error, cv2.error):
        return None


def _restore_terrain(view, packed):
    """Rebuild independent, immutable descriptor storage for this exact history image."""
    if not isinstance(packed, bytes) or len(packed) < 56:
        return
    n, extra = divmod(len(packed)-56, _TERRAIN_POINT.size + _TERRAIN_DESC)
    if (extra or not 1 <= n <= 650 or view.image.flags.writeable or view.motion_mask.flags.writeable
            or hashlib.sha256(packed[32:]).digest() != packed[:32]):
        return
    signature = _terrain_signature(view)
    if b"".join(signature) != packed[32:56]:
        return
    try:
        end = 56 + n*_TERRAIN_POINT.size
        points = tuple(cv2.KeyPoint(*args) for args in _TERRAIN_POINT.iter_unpack(packed[56:end]))
        desc = np.frombuffer(packed[end:], dtype="<f4").reshape(n, 128)
        if desc.dtype != np.float32 or not np.isfinite(desc).all():
            return
        view.background_cache.update(ids=(id(view.image), id(view.motion_mask)),
                                     signature=signature, features=(points, desc))
    except (AttributeError, TypeError, ValueError, OverflowError, struct.error, cv2.error):
        return


def protect_ground_scan(cache, limit, candidates):
    """Protect confirmed history hits within one ordinary ground lookup.

    Each unlocated drop in _track is visited in ledger order. Even if the
    registration has already exhausted its misses, that exact source must
    still be read for same_drop_site. Make those guaranteed hits recent
    before the first miss. The normal iteration still touches every member
    in the original order, leaving the same 24 keys in the same order.
    No scene data, projection or match is transferred to another view.
    """
    if type(cache) is not dict or len(cache) != limit:
        return
    wanted = {}
    for item in candidates:
        if not item.get("unlocated"):
            continue
        path = guard.run_image(item.get("source") or item.get("before"))
        if (not isinstance(path, Path) or not re.fullmatch(r"[0-9a-f]{64}\.png", path.name)):
            return
        wanted[path] = None
        if len(wanted) > 2 * limit:
            return
    # A 25th distinct source used to disable protection of the other 24.
    # Protect only hits in the first cacheful of distinct accesses. At the
    # end of that prefix the original lookup has visited every protected
    # key and both orders have the same LRU. The suffix proceeds as usual.
    # Check the entire bounded group, including any unprotected suffix.
    prefix = set(list(wanted)[:limit])
    if len(prefix) < 2 or all(key in cache for key in prefix):
        return
    hits = [key for key in cache if key in prefix]
    if not hits:
        return
    # Only move verified, immutable historical sources. An ordinary live
    # cache entry, a missing PNG or any doubt leaves eviction unchanged.
    for key in cache.keys() & wanted.keys():
        ref = cache[key]
        if (not isinstance(ref, View) or not getattr(ref, "_historical_view", False)
                or not getattr(ref, "_from_history_png", False)
                or not ref.camp or not ref.hud_verified or ref.top_overlay or ref.illumination
                or ref.scene_key != "greengrass_isle" or ref.scene_status != "CAMP_READY"
                or (ref.stage_timing or {}).get("fast_preflight")
                or not isinstance(ref.image, np.ndarray) or ref.image.flags.writeable
                or not isinstance(ref.motion_mask, np.ndarray) or ref.motion_mask.flags.writeable):
            return
    try:
        for key in wanted:
            with key.open('rb') as src:
                if hashlib.sha256(src.read()).hexdigest() != key.stem:
                    return
    except (OSError, ValueError):
        return
    for key in hits:
        cache[key] = cache.pop(key)


class GreenHistory:
    """Small in-process mask reserve for full inspections evicted from the 24-view LRU.

    No screenshots, live click positions, pair registrations, state or disk writes.
    The view is reconstructed only for a normal non-preflight history lookup.
    """
    limit = 16
    max_mask_bytes = 512 * 1024

    def __init__(self):
        self.entries = {}
        self.hits = 0

    def retain(self, path, view):
        self.entries.pop(path, None)
        if (not isinstance(view,View) or not getattr(view,"_from_history_png",False)
                or not isinstance(path,Path) or not re.fullmatch(r"[0-9a-f]{64}\.png",path.name)
                or not view.camp or not view.hud_verified or view.top_overlay or view.illumination
                or view.scene_key != "greengrass_isle" or view.scene_status != "CAMP_READY"
                or (view.stage_timing or {}).get("fast_preflight")
                or not isinstance(view.image,np.ndarray) or view.image.shape!=(*WORK[::-1],3)
                or view.image.dtype!=np.uint8 or view.image.flags.writeable):
            return
        # Store no BGR or grayscale buffer. Unsupported masks take the original cold path.
        masks = []
        for attr in _MASKS:
            mask = getattr(view,attr)
            if not isinstance(mask,np.ndarray) or mask.shape!=WORK[::-1] or mask.dtype!=np.uint8:
                return
            masks.append(zlib.compress(memoryview(np.ascontiguousarray(mask)),1))
        if sum(map(len,masks)) > self.max_mask_bytes:
            return
        rgb = hashlib.sha256(memoryview(np.ascontiguousarray(view.image))).digest()
        metadata = dataclasses.replace(view,image=None,**dict.fromkeys(_MASKS))
        # dataclasses.replace resets background_cache. Retain only numeric
        # terrain descriptors that fit alongside these masks. No pair state.
        metadata._terrain = _keep_terrain(view, self.max_mask_bytes-sum(map(len,masks)))
        if len(self.entries)>=self.limit:
            self.entries.pop(next(iter(self.entries)))
        self.entries[path] = (metadata, rgb, masks)

    def restore(self,path):
        row = self.entries.pop(path,None)
        if not row:
            return None
        try:
            metadata, rgb, masks = row
            canvas, digest = _image(path)
            if digest!=path.stem:
                return None
            work = cv2.resize(canvas,WORK,interpolation=cv2.INTER_AREA)
            if hashlib.sha256(memoryview(work)).digest()!=rgb:
                return None
            work.setflags(write=False)
            planes = {name:np.frombuffer(zlib.decompress(packed),dtype=np.uint8).reshape(WORK[::-1])
                      for name,packed in zip(_MASKS,masks,strict=True)}
            result=dataclasses.replace(metadata,image=work,**planes)
            _restore_terrain(result, getattr(metadata, "_terrain", None))
            result._verified_png=path.stem
            self.hits += 1
            return result
        except (ValueError, OSError, TypeError, cv2.error, zlib.error):
            return None


class ScanBands:
    """Scratch space for one unlocated-ground planning pass. Never a touch proof."""
    # A strip varies with y and orientation. Cache only exact negative
    # template results. Keep no transforms, coordinates or accepted matches.
    def __init__(self):
        self.bands = {}

    def for_axis(self, vertical, gray):
        # Guard even accidental reuse with a different plane in the same pass.
        if (not isinstance(gray, np.ndarray) or gray.dtype != np.uint8
                or gray.shape != WORK[::-1]):
            return None
        fingerprint = hashlib.blake2b(memoryview(np.ascontiguousarray(gray)), digest_size=32).digest()
        old = self.bands.get(vertical)
        if old and old[0] == fingerprint and old[1] is gray:
            return old[2]
        table = {}
        self.bands[vertical] = fingerprint, gray, table
        return table


def ground_scan(view, count):
    if (count < 3 or not isinstance(view,View) or not _green_history_ready(view)
            or getattr(view, "_historical_view", False)
            or getattr(view, "_drop_scan", None) is not None):
        return None
    return ScanBands()


def blocked_translation(vision, before, after):
    """An independently verified scaling cannot be used as a simple translation.

    Limited to historical drop hints on a new true camp frame. Never project
    using the fit. Weak or conflicting evidence requires the old full search.
    """
    if (not isinstance(getattr(after,"_drop_scan",None), ScanBands)
            or not getattr(before, "_historical_view", False)
            or not getattr(before, "_from_history_png", False)
            or not _green_history_ready(before) or not _green_history_ready(after)
            or getattr(after, "_historical_view", False)):
        return False
    for v in (before, after):
        if (not v.camp or not v.hud_verified or v.illumination
                or v.image is None or v.image.flags.writeable or v.motion_mask is None
                or v.motion_mask.flags.writeable or v.image.shape!=(*WORK[::-1],3)
                or v.motion_mask.shape!=WORK[::-1]):
            return False
    model = vision._sift_model(before, after)
    if model is None:
        return False
    mat,src,dst = model
    ratio = float(np.hypot(*mat[0,:2]))
    if (not .70 < ratio < 1.42 or abs(ratio-1.) < .045 or abs(mat[0,1]) > .01
            or abs(mat[0,0]-1.) <= .04 or len(src) < 12 or len(dst)!=len(src)
            or not np.isfinite(mat).all()):
        return False
    for marks in (src,dst):
        if (not np.isfinite(marks).all() or np.min(np.ptp(marks,axis=0)) < 150
                or len(np.unique(marks//55,axis=0)) < 5):
            return False
    change = vision.background_change(before,after)
    return (change.get("kind")=="SCALE_CHANGED" and change.get("inliers",0) >= 12
            and change.get("patches",0) >= 20 and abs(change["scale"]-ratio) < 1.e-5)


class WorkReserve:
    """Bounded, lossless spill for evicted, verified numerical history.

    The normal 24 View LRU and 16 mask-only entries keep their own limits.
    A hit still reads the source bytes and verifies both the PNG and work
    digests. No result, live View, pair transform, frame age or input is kept.
    """
    max_bytes = 96 * 1024 * 1024
    max_count = 96

    def __init__(self):
        self.rows = {}
        self.bytes = self.hits = 0

    def discard(self, path):
        entry = self.rows.pop(path,None)
        if entry is not None:
            self.bytes -= entry[-1]

    def remember(self, path, view, frozen):
        if (not frozen or not getattr(view,"_historical_view",False)
                or not getattr(view,"_from_history_png",False)
                or not _green_history_ready(view) or view.illumination
                or getattr(view,"_verified_png",None) != path.stem
                or not view.camp or not view.hud_verified or view.image.flags.writeable):
            self.discard(path)
            return
        meta, rgb, masks = frozen
        if (meta.image is not None or meta.background_cache or meta._preflight_static is not None
                or any(getattr(meta,key) is not None for key in _MASKS)):
            self.discard(path)
            return
        # A prior entry can keep only its compressed pixels. Always keep
        # the just-verified metadata, masks and numeric descriptors.
        old=self.rows.get(path)
        packed=(old[1] if old and old[0][1]==rgb else
                zlib.compress(memoryview(np.ascontiguousarray(view.image)),1))
        self.discard(path)
        masks = tuple(masks)
        n = len(packed)+sum(map(len,masks))+len(getattr(meta,"_terrain",None) or b"")+4096
        if n > min(self.max_bytes, 4*1024*1024):
            return
        while self.rows and (self.bytes+n>self.max_bytes or len(self.rows)>=self.max_count):
            self.discard(next(iter(self.rows)))
        self.rows[path] = ((meta,rgb,masks),packed,hashlib.sha256(b"".join(masks)).digest(),n)
        self.bytes += n

    def mirrors(self,path,frozen):
        entry=self.rows.get(path)
        if not entry or not frozen:
            return False
        meta,rgb,masks=entry[0]
        return (frozen[0] is meta and frozen[1]==rgb and tuple(frozen[2])==masks)

    def restore(self,path):
        entry=self.rows.get(path)
        if not entry:
            return None
        try:
            (meta,rgb,masks),packed,plane_digest,n=entry
            if (hashlib.sha256(path.read_bytes()).hexdigest()!=path.stem
                    or hashlib.sha256(b"".join(masks)).digest()!=plane_digest):
                self.discard(path)
                return None
            raw=zlib.decompress(packed)
            if hashlib.sha256(raw).digest()!=rgb:
                self.discard(path)
                return None
            work=np.frombuffer(raw,np.uint8).reshape(*WORK[::-1],3)
            planes={name:np.frombuffer(zlib.decompress(blob),np.uint8).reshape(WORK[::-1])
                    for name,blob in zip(_MASKS,masks,strict=True)}
            restored=dataclasses.replace(meta,image=work,**planes)
            _restore_terrain(restored, getattr(meta,"_terrain",None))
            restored._verified_png=path.stem
            self.rows[path]=self.rows.pop(path)
            self.hits+=1
            return restored
        except (OSError,ValueError,TypeError,zlib.error):
            self.discard(path)
            return None
