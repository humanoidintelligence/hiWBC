"""Anchor 1 controller: sparse324 layout, history, actions, references. Stub models.

Layouts pinned to ArchonRobotics/anchor ``deploy/src/g1/g1_deploy_onnx_ref``:
sparse324 term-major over 4 frames (``sparse_observation.cpp``), rot6d = first two
rotation-matrix rows, decoder input token 64 + sparse 324 + history 930 + source bit,
history term-major oldest first with missing entries repeating the oldest
(``state_logger.cpp``), the clipped action in the history.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from hiwbc import ControllerState, Reference, ReferenceKind
from hiwbc.controllers.anchor import (
    ANCHOR_POINT_NAMES,
    AnchorController,
    AnchorMotion,
    assemble_sparse324,
    history_term,
    load_hprime,
    neutral_sparse324,
)
from hiwbc.controllers.anchor.controller_anchor import rot6d_rows, window_targets

N = 29
IDENT = np.array([0.0, 0.0, 0.0, 1.0])


def _yaw(a):
    return np.array([0.0, 0.0, np.sin(a / 2), np.cos(a / 2)])


class _Poses:
    def __init__(self, pos, quat):
        self.names, self.pos, self.quat = ANCHOR_POINT_NAMES, pos, quat

    def index(self, name):
        return self.names.index(name)


class _Kin:
    """FK stub: point k sits at base_pos + R_base (k, q0, 0); orientation = the base's."""

    def forward(self, q, *, base_pos, base_quat, joint_names):
        from hiwbc.references.clip import _qrotate

        q = np.asarray(q, float)
        lead = q.shape[:-1]
        local = np.zeros(lead + (5, 3))
        local[..., :, 0] = np.arange(5)
        local[..., :, 1] = q[..., :1]
        bq = np.broadcast_to(np.asarray(base_quat, float), lead + (4,))
        pos = _qrotate(np.broadcast_to(bq[..., None, :], lead + (5, 4)), local)
        pos = pos + np.asarray(base_pos, float)[..., None, :]
        return _Poses(pos, np.broadcast_to(bq[..., None, :], lead + (5, 4)).copy())


def _ctrl(error_source="reference", encoder=None, decoder=None, **kw):
    calls = {"enc": [], "dec": []}

    def enc(x):
        calls["enc"].append(np.array(x))
        return np.arange(64, dtype=np.float32) if encoder is None else encoder(x)

    def dec(x):
        calls["dec"].append(np.array(x))
        return np.zeros(N, np.float32) if decoder is None else decoder(x)

    c = AnchorController(encoder_fn=enc, decoder_fn=dec, kinematics=_Kin(),
                         joint_names=[f"j{i}" for i in range(N)],
                         default_pos=np.linspace(-0.1, 0.1, N), action_scale=np.full(N, 0.5),
                         kp=np.ones(N), kd=np.ones(N), error_source=error_source, **kw)
    return c, calls


def _state(tick=0, quat=IDENT):
    return ControllerState(dof_pos=np.full(N, 0.01 * tick, np.float32),
                           dof_vel=np.full(N, 100.0 + tick, np.float32),
                           base_quat=np.asarray(quat, np.float32),
                           base_ang_vel=np.full(3, 200.0 + tick, np.float32))


def _frames(F=5, shift=0.0):
    pos = np.zeros((F, 5, 3))
    pos[:, :, 0] = np.arange(5) + shift
    pos[:, :, 2] = np.arange(F)[:, None] * 0.1
    return Reference(ReferenceKind.MOTION_FRAMES, frames={
        "sparse_pos": pos, "sparse_quat": np.broadcast_to(IDENT, (F, 5, 4)).copy()})


# ----- sparse324 ------------------------------------------------------------------------
def test_rot6d_is_the_first_two_matrix_rows():
    q = _yaw(np.pi / 2)  # x -> y: R = [[0,-1,0],[1,0,0],[0,0,1]]
    np.testing.assert_allclose(rot6d_rows(q), [0, -1, 0, 1, 0, 0], atol=1e-12)


def test_neutral_block_is_zeros_with_identity_rot6d():
    n = neutral_sparse324()
    assert n.shape == (324,) and n[:108].sum() == 0
    np.testing.assert_array_equal(n[108:].reshape(-1, 6), np.tile([1, 0, 0, 0, 1, 0], (36, 1)))


def test_sparse324_term_major_order_and_frames():
    tp = np.zeros((4, 5, 3))
    tp[..., 0] = np.arange(4)[:, None] * 10 + np.arange(5)    # frame f, point k: x = 10 f + k
    tq = np.broadcast_to(IDENT, (4, 5, 4)).copy()
    tq[:, 0] = _yaw(np.pi / 2)                                 # pelvis turned
    lp = np.zeros((5, 3))
    lp[:, 1] = 1.0
    lq = np.broadcast_to(_yaw(-np.pi / 2), (5, 4))
    s = assemble_sparse324(tp, tq, IDENT, lp, lq)
    assert s.shape == (324,)
    np.testing.assert_allclose(s[:60].reshape(4, 5, 3), tp)                          # 1 positions
    np.testing.assert_allclose(s[60:108].reshape(4, 4, 3), tp[:, 1:] - lp[1:])       # 2 pos errors
    np.testing.assert_allclose(s[108:132].reshape(4, 6), np.tile(rot6d_rows(_yaw(np.pi / 2)), (4, 1)),
                               atol=1e-12)                                           # 3 pelvis rot6d
    np.testing.assert_allclose(s[132:228].reshape(-1, 6), np.tile([1, 0, 0, 0, 1, 0], (16, 1)),
                               atol=1e-12)                                           # 4 end rot6d
    # 5: R_fk^-1 R_target with R_fk = yaw(-90): yaw(+90)
    np.testing.assert_allclose(s[228:].reshape(-1, 6), np.tile(rot6d_rows(_yaw(np.pi / 2)), (16, 1)),
                               atol=1e-6)


def test_sparse324_is_in_the_full_pelvis_frame():
    tp = np.zeros((4, 5, 3))
    tp[:, 1] = [1.0, 0.0, 0.0]
    root = _yaw(np.pi / 2)
    s = assemble_sparse324(tp, np.broadcast_to(IDENT, (4, 5, 4)), root,
                           np.zeros((5, 3)), np.broadcast_to(IDENT, (5, 4)))
    # world +x seen from a base turned to +y is body -y
    np.testing.assert_allclose(s[:60].reshape(4, 5, 3)[:, 1], np.tile([0, -1, 0], (4, 1)), atol=1e-12)


def test_window_keeps_the_newest_four_anchored_on_the_frame_before():
    ref = _frames(F=6, shift=3.0)
    pos, _ = window_targets(ref.frames["sparse_pos"], ref.frames["sparse_quat"])
    # frames 2..5, minus frame 1's pelvis (x = 3, z = 0.1)
    np.testing.assert_allclose(pos[:, 0], [[0, 0, 0.1], [0, 0, 0.2], [0, 0, 0.3], [0, 0, 0.4]])
    pos4, _ = window_targets(ref.frames["sparse_pos"][:4], ref.frames["sparse_quat"][:4])
    np.testing.assert_allclose(pos4[0, 0], [0, 0, 0])                 # only 4: the first anchors
    with pytest.raises(ValueError, match="F >= 4"):
        window_targets(np.zeros((3, 5, 3)), np.zeros((3, 5, 4)))


# ----- decoder input, encoder, actions ----------------------------------------------------
def test_decoder_input_layout_and_encoder_input():
    c, calls = _ctrl()
    c.step(_state(), _frames())
    enc, dec = calls["enc"][0], calls["dec"][0]
    assert enc.shape == (327,) and dec.shape == (1319,)
    np.testing.assert_array_equal(enc[:3], 0.0)                       # mode 0, 0, 0
    np.testing.assert_array_equal(dec[:64], np.arange(64))            # token
    np.testing.assert_array_equal(dec[64:388], enc[3:])               # the same sparse324
    assert dec[1318] == 1.0                                           # reference source bit


def test_reconstructed_source_bit_and_token_skips_the_encoder():
    c, calls = _ctrl("reconstructed")
    tok = np.full(64, 7.0, np.float32)
    t = c.step(_state(), Reference(ReferenceKind.LATENT, value=tok))
    dec = calls["dec"][0]
    assert not calls["enc"]
    np.testing.assert_array_equal(dec[:64], tok)
    np.testing.assert_array_equal(dec[64:388], neutral_sparse324())
    assert dec[1318] == 0.0
    np.testing.assert_array_equal(t.extra["motion_token"], tok)


def test_reference_source_refuses_a_bare_token():
    c, _ = _ctrl("reference")
    with pytest.raises(ValueError, match="accepts"):
        c.step(_state(), Reference(ReferenceKind.LATENT, value=np.zeros(64)))
    with pytest.raises(ValueError, match="five-point"):
        c.step(_state(), Reference(ReferenceKind.MOTION_FRAMES, frames={}))


def test_action_clipped_scaled_no_ema():
    raw = np.linspace(-40, 40, N).astype(np.float32)
    c, _ = _ctrl(decoder=lambda x: raw)
    t = c.step(_state(), _frames())
    np.testing.assert_allclose(t.position, c.default_pos + 0.5 * np.clip(raw, -20, 20), rtol=1e-6)
    t2 = c.step(_state(), _frames())                                  # no smoothing across ticks
    np.testing.assert_allclose(t2.position, t.position)


# ----- history -------------------------------------------------------------------------------
def test_history_term_major_oldest_first_padded_with_the_oldest():
    raw = np.linspace(-40, 40, N).astype(np.float32)
    c, calls = _ctrl(decoder=lambda x: raw)
    for tick in range(3):
        c.step(_state(tick), _frames())
    h = calls["dec"][-1][388:1318]
    ang = h[:30].reshape(10, 3)[:, 0]
    np.testing.assert_array_equal(ang, [200] * 8 + [201, 202])        # oldest repeated, newest last
    qpos = h[30:320].reshape(10, N)
    np.testing.assert_allclose(qpos[-1], 0.02 - c.default_pos, rtol=1e-5)   # q - q0
    np.testing.assert_array_equal(h[320:610].reshape(10, N)[-1, 0], 102.0)  # dq
    last = h[610:900].reshape(10, N)
    np.testing.assert_array_equal(last[:8], 0.0)                     # tick 0 logged a zero action
    np.testing.assert_allclose(last[-1], np.clip(raw, -20, 20))      # previous tick's, clipped
    np.testing.assert_allclose(h[900:].reshape(10, 3)[-1], [0, 0, -1], atol=1e-6)  # gravity
    assert history_term([{"a": np.array([1.0])}], "a", 3).tolist() == [1.0, 1.0, 1.0]


def test_reset_clears_the_history():
    c, calls = _ctrl()
    c.step(_state(5), _frames())
    c.reset()
    c.step(_state(0), _frames())
    np.testing.assert_array_equal(calls["dec"][-1][388:418].reshape(10, 3)[:, 0], 200.0)


# ----- Anchor's own golden values --------------------------------------------------------------
GOLDEN = Path(__file__).parent / "fixtures" / "anchor_sparse_v6_golden.json"


def _quat_from_rot6d(r6):
    """xyzw quaternions from rot6d rows (Gram-Schmidt, then the matrix -> quaternion)."""
    r6 = np.asarray(r6, float).reshape(-1, 6)
    r0 = r6[:, :3] / np.linalg.norm(r6[:, :3], axis=-1, keepdims=True)
    r1 = r6[:, 3:] - (r0 * r6[:, 3:]).sum(-1, keepdims=True) * r0
    r1 /= np.linalg.norm(r1, axis=-1, keepdims=True)
    out = []
    for R in np.stack([r0, r1, np.cross(r0, r1)], -2):
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2], np.trace(R)]))
        if i == 3:
            s = 2 * np.sqrt(1 + np.trace(R))
            q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4]
        else:
            j, k = (i + 1) % 3, (i + 2) % 3
            s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
            q = [0.0] * 4
            q[i], q[j], q[k] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
            q[3] = (R[k, j] - R[j, k]) / s
        out.append(q)
    return np.array(out)


@pytest.mark.parametrize("i", range(3))
def test_sparse324_matches_anchor_golden(i):
    """Anchor's Tier-1 golden (sparse_v6_golden.json, 3 of its 16 recorded ticks), to 1e-7.

    v6 targets and FK are already in the pelvis frame, so the root is the identity.
    Quaternions are rebuilt from the golden rot6d; that round trip costs ~1e-8.
    """
    g = json.loads(GOLDEN.read_text())
    assert g["point_order"] == ["Hips", "LeftHand", "RightHand", "LeftFoot", "RightFoot"]
    assert [(t["offset"], t["width"]) for t in g["term_layout"].values()] == [
        (0, 60), (60, 48), (108, 24), (132, 96), (228, 96)]
    s = g["samples"][i]
    p = s["predicted"]
    tp = np.array(p["target_pos_b"]).reshape(4, 5, 3)
    tq = np.concatenate([_quat_from_rot6d(p["pelvis_ori_b"]).reshape(4, 1, 4),
                         _quat_from_rot6d(p["target_ori_b"]).reshape(4, 4, 4)], 1)
    lp = np.concatenate([np.zeros((1, 3)), np.array(s["robot_pos_b"]).reshape(4, 3)])
    lq = np.concatenate([[IDENT], np.array(s["robot_ori_b_quat_wxyz"]).reshape(4, 4)[:, [1, 2, 3, 0]]])
    got = assemble_sparse324(tp, tq, IDENT, lp, lq)
    np.testing.assert_allclose(got, s["expected_observation"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(rot6d_rows(lq[1:]).reshape(-1), s["robot_ori_b_rot6d"], atol=1e-9)


# ----- frames and quaternion conventions, with a tilted base -----------------------------------
# Expected values below use rotation matrices built here, not the controller's helpers.
def _qx(a):
    return np.array([np.sin(a / 2), 0.0, 0.0, np.cos(a / 2)])


def _qy(a):
    return np.array([0.0, np.sin(a / 2), 0.0, np.cos(a / 2)])


def _qprod(*qs):
    out = IDENT
    for q in qs:
        x1, y1, z1, w1 = out
        x2, y2, z2, w2 = q
        out = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
    return out


def _R(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _Rz(a):
    return _R(_yaw(a))


def _yaw_of(q):
    """Where ``q`` points its x axis (Anchor's ``calc_heading_d``)."""
    m = _R(q)
    return np.arctan2(m[1, 0], m[0, 0])


def _rows6(m):
    return m[..., :2, :].reshape(*m.shape[:-2], 6)


#: yaw 0.7 after pitch 0.4 after roll 0.5: zeroing x, y of this quaternion is not its heading.
TILTED = _qprod(_yaw(0.7), _qy(0.4), _qx(0.5))


def test_tilted_base_is_a_case_where_the_two_heading_definitions_differ():
    zeroed = np.array([0.0, 0.0, TILTED[2], TILTED[3]])
    assert abs(_yaw_of(zeroed) - _yaw_of(TILTED)) > 0.05


def test_heading_uses_the_x_axis_atan2_not_zeroed_xy():
    from hiwbc.controllers.anchor.controller_anchor import heading_quat
    np.testing.assert_allclose(_R(heading_quat(TILTED)), _Rz(_yaw_of(TILTED)), atol=1e-12)


def test_sparse324_with_a_tilted_base_uses_the_full_base_frame():
    """Full base rotation for the root; errors in the pelvis frame; FK under the full base."""
    rng = np.random.default_rng(3)
    c, calls = _ctrl()
    pos = rng.normal(size=(5, 5, 3))
    quat = rng.normal(size=(5, 5, 4))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    st = _state(tick=5, quat=TILTED)                                  # q0 = 0.05
    c.step(st, Reference(ReferenceKind.MOTION_FRAMES, frames={"sparse_pos": pos, "sparse_quat": quat}))
    s = calls["dec"][-1][64:388].astype(np.float64)
    Rb = _R(TILTED)
    tp = pos[1:] - pos[0, 0]                                          # newest 4, frame 0's pelvis anchors
    Rt = np.stack([[_R(q) for q in f] for f in quat[1:]])             # (4, 5, 3, 3)
    lp = np.array([Rb @ [k, 0.05, 0.0] for k in range(5)])            # FK stub under the full base
    np.testing.assert_allclose(s[:60].reshape(4, 5, 3), tp @ Rb, atol=1e-5)          # R_b^T tp
    np.testing.assert_allclose(s[60:108].reshape(4, 4, 3), (tp[:, 1:] - lp[1:]) @ Rb, atol=1e-5)
    local = Rb.T @ Rt                                                  # R_b^T R_target
    np.testing.assert_allclose(s[108:132].reshape(4, 6), _rows6(local[:, 0]), atol=1e-5)
    np.testing.assert_allclose(s[132:228].reshape(4, 4, 6), _rows6(local[:, 1:]), atol=1e-5)
    np.testing.assert_allclose(s[228:].reshape(4, 4, 6), _rows6(local[:, 1:]), atol=1e-5)  # R_fk = R_b


def test_stand_with_a_tilted_base_starts_measured_and_ends_upright_at_its_heading():
    c, calls = _ctrl()
    st = _state(tick=5, quat=TILTED)                                  # q0 = 0.05
    ref = c.stand_reference(st)
    Rb, Rh = _R(TILTED), _Rz(_yaw_of(TILTED))
    blocks = []
    for _ in range(11):
        c.step(st, ref)
        blocks.append(calls["dec"][-1][64:388].astype(np.float64))
    # tick 0 (alpha 0): FK of the measured pose under the full base, seen from that base
    np.testing.assert_allclose(blocks[0][:15].reshape(5, 3), [[k, 0.05, 0.0] for k in range(5)], atol=1e-5)
    # after 10 ticks: default pose upright at the heading (q0 = default_pos[0] = -0.1)
    goal = np.array([Rh @ [k, c.default_pos[0], 0.0] for k in range(5)])
    np.testing.assert_allclose(blocks[10][:15].reshape(5, 3), goal @ Rb, atol=1e-5)
    np.testing.assert_allclose(blocks[10][108:114], _rows6(Rb.T @ Rh), atol=1e-5)


def test_load_hprime_converts_wxyz_to_xyzw(tmp_path):
    q_wxyz = np.array([0.9, 0.1, 0.2, 0.3]) / np.linalg.norm([0.9, 0.1, 0.2, 0.3])
    f = tmp_path / "hprime.npz"
    np.savez(f, position=np.zeros((2, 5, 3)), quaternion=np.broadcast_to(q_wxyz, (2, 5, 4)), fps=50.0)
    pos, quat, fps = load_hprime(f)
    np.testing.assert_allclose(quat[1, 3], q_wxyz[[1, 2, 3, 0]])
    assert pos.shape == (2, 5, 3) and fps == 50.0


def test_motion_alignment_turns_the_recording_by_the_heading_difference():
    """R = Rz(yaw_robot - yaw_first) R_recorded, with a tilted, turned first frame."""
    first = _qprod(_yaw(0.3), _qy(0.6))
    pos = np.zeros((3, 5, 3))
    pos[:, 1] = [1.0, 0.0, 0.2]
    m = AnchorMotion(pos, np.broadcast_to(first, (3, 5, 4)))
    r = m.next(_state(quat=_yaw(1.2)))
    turn = _Rz(1.2 - 0.3)
    np.testing.assert_allclose(r.frames["sparse_pos"][0, 1], turn @ [1.0, 0.0, 0.2], atol=1e-12)
    np.testing.assert_allclose(_R(r.frames["sparse_quat"][0, 1]), turn @ _R(first), atol=1e-12)


class _ClipStub:  # the fields of hirobot.MotionClip that ClipPlayer reads
    space, joint_vel, smpl_joints, extra = "joint", None, None, {}

    def __init__(self, joint_names, joint_pos, root_pos, root_quat, fps=50.0):
        self.fps, self.joint_names, self.joint_pos = fps, joint_names, joint_pos
        self.root_pos, self.root_quat = root_pos, root_quat


def _clip_ctrl(names, joint_pos, T=6):
    from hiwbc.references import ClipPlayer

    root = np.zeros((T, 3))
    root[:, 0] = np.arange(T) * 0.1                                   # walks along x
    clip = _ClipStub(names, joint_pos, root, np.broadcast_to(IDENT, (T, 4)).copy())
    c, _ = _ctrl()
    player = ClipPlayer(clip, c.control_dt, **c.clip_player_options)
    c.check_clip(player)
    return c, player


def test_clip_window_is_anchored_on_the_previous_ticks_frame():
    c, player = _clip_ctrl(["j0"], np.zeros((6, 1)))
    xs = []
    for _ in range(3):
        xs.append(c.clip_reference(player, _state()).frames["sparse_pos"][:, 0, 0])
        player.advance()
    np.testing.assert_allclose(xs[0], [0.0, 0.0, 0.1, 0.2, 0.3])     # tick 0: frame 0 anchors itself
    np.testing.assert_allclose(xs[2], [0.1, 0.2, 0.3, 0.4, 0.5])     # tick 2: frame 1, not the clip's first


def test_clip_joints_the_clip_lacks_are_the_default_pose():
    c, player = _clip_ctrl(["j5"], np.full((6, 1), 0.3))             # no j0 in the clip
    pos = c.clip_reference(player, _state()).frames["sparse_pos"]
    np.testing.assert_allclose(pos[:, 1, 1], c.default_pos[0])        # stub: y = q[j0]
    assert c.default_pos[0] != 0.0


# ----- input checks ---------------------------------------------------------------------------
@pytest.mark.parametrize("field,index,value,match", [
    ("sparse_pos", (4, 1, 0), np.nan, "NaN or inf"),
    ("sparse_pos", (2, 0, 2), np.inf, "NaN or inf"),
    ("sparse_quat", (4, 3, 1), np.nan, "NaN or inf"),
    ("sparse_quat", (3, 2), 0.0, "unit quaternions"),                 # a whole quaternion zeroed
    ("sparse_quat", (4, 0), 0.1, "unit quaternions"),                 # norm 0.2
])
def test_bad_five_point_frames_are_refused(field, index, value, match):
    c, calls = _ctrl()
    ref = _frames()
    ref.frames[field][index] = value
    with pytest.raises(ValueError, match=match):
        c.step(_state(), ref)
    assert not calls["enc"] and not calls["dec"]


# ----- standing and motions -------------------------------------------------------------------
def test_stand_reference_eases_from_the_measured_pose_to_standing():
    c, calls = _ctrl()
    s = _state(tick=50)                                               # q = 0.5: points at y = 0.5
    ref = c.stand_reference(s)
    ys = []
    for _ in range(12):
        c.step(s, ref)
        ys.append(calls["dec"][-1][64 + 3 * 1 + 1])                  # frame 0, wrist, y
    goal = c.default_pos[0]
    assert ys[0] == pytest.approx(0.5, abs=1e-6)                       # alpha 0: measured
    assert ys[5] == pytest.approx(0.5 + 0.5 * (goal - 0.5), abs=1e-6)
    assert ys[10] == ys[11] == pytest.approx(goal, abs=1e-6)          # 10 ticks, then held


def test_motion_window_is_heading_aligned_and_ends():
    T = 3
    pos = np.zeros((T, 5, 3))
    pos[:, 1] = [1.0, 0.0, 0.0]
    pos[:, :, 2] = np.arange(T)[:, None]
    m = AnchorMotion(pos, np.broadcast_to(IDENT, (T, 5, 4)))
    r = m.next(_state(quat=_yaw(np.pi / 2)))
    # frames playhead - 1 .. + 3 clamped: 0, 0, 1, 2, 2; turned to the robot's heading
    np.testing.assert_allclose(r.frames["sparse_pos"][:, 0, 2], [0, 0, 1, 2, 2])
    np.testing.assert_allclose(r.frames["sparse_pos"][0, 1], [0, 1, 0], atol=1e-12)
    m.next(_state())
    m.next(_state())
    assert m.done


def test_behaviors_list_the_motions():
    pos = np.zeros((100, 5, 3))
    c, _ = _ctrl(motions={"squat": ("Squat", pos, np.broadcast_to(IDENT, (100, 5, 4)))})
    assert [b.name for b in c.behaviors] == ["squat"]
    assert "2.0 s" in c.behaviors[0].description
    assert isinstance(c.start_behavior("squat"), AnchorMotion)
    with pytest.raises(KeyError):
        c.start_behavior("dance")
