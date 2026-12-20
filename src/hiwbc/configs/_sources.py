"""Where each profile's checkpoint files come from, for ``python -m hiwbc.setup``.

hiWBC re-hosts nothing: every URL is the upstream's own, pinned to a commit or a Hugging
Face revision, with the file's sha256 and size. Paths are relative to the profile's
``checkpoint_dir`` option. ``auto=False`` marks a file setup does not download (e.g. no
stable direct link); it prints how to get it instead. A file with no
entry here (or no ``url``) is placed by hand: ``MANUAL`` says how.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    url: str | None
    sha256: str | None
    size: int | None
    license: str
    #: Where the weights were trained / published, if not the URL's repository.
    origin: str = ""
    #: Shown next to the file: a use restriction or a missing license.
    note: str = ""
    #: False: print the download command, do not run it.
    auto: bool = True


_NC = "non-commercial use only"
_NO_LICENSE = "the upstream repository has no license file"

# ----- RoboJuDo (HansZ8/RoboJuDo, CC BY 4.0), assets/models/g1/ ------------------------------
_ROBOJUDO = ("https://raw.githubusercontent.com/HansZ8/RoboJuDo/"
             "d58f9e1f0c587af4f6388861b2567b50274fe211/assets/models/g1/")


def _rj(rel: str, sha256: str, size: int, license: str, origin: str, note: str = "") -> tuple:
    return rel, Source(_ROBOJUDO + rel, sha256, size, license, origin, note)


ROBOJUDO = dict([
    _rj("unitree/policy_lstm_1.pt",
        "41371d20bf63862725f3ede219c7572ab427e58c58c88e811cb98e2b3243aced", 145745,
        "CC BY 4.0 (RoboJuDo); BSD-3-Clause (unitree_rl_gym)", "unitreerobotics/unitree_rl_gym"),
    _rj("unitree/policy_wo_gait.pt",
        "b5861e91bba86cdb35dc10de9764e26336042c817e179ddcebc3427828677414", 1669152,
        "CC BY 4.0 (RoboJuDo); Apache-2.0 (unitree_rl_lab)", "unitreerobotics/unitree_rl_lab"),
    _rj("smooth/for_test-2000-jit.pt",
        "1ba9887cacbb35f3986fb4e76a34a439dc8b3f405e9512fa4f02d095a0897d64", 957164,
        "CC BY-NC 4.0", "zixuan417/smooth-humanoid-locomotion", _NC),
    _rj("amo/amo_jit.pt",
        "6d867ed2dd2261d0f02a5e81d2b7f92802be30f3d36570fb7c4b18707649ef3f", 17819339,
        "Apache-2.0", "OpenTeleVision/AMO"),
    _rj("amo/adapter_jit.pt",
        "159c5f691e55f68c68e2d98e287f4f87baa54e79759c04e06af3bdbc8f8edc98", 1661974,
        "Apache-2.0", "OpenTeleVision/AMO"),
    _rj("amo/adapter_norm_stats.pt",
        "5adc634a7c5928b7d0a4ede15dbed4371b665b6972d706f32416350028e1956a", 1996,
        "Apache-2.0", "OpenTeleVision/AMO"),
    _rj("asap/mimic/CR7_level1/model_191500.onnx",
        "100b853d5f66a0bf53c03d2bea1064430b52723d2a1bdd5ba19748c60497a67e", 1477413,
        "MIT", "LeCAR-Lab/ASAP"),
    _rj("asap/mimic/kongfu/horse_squat.onnx",
        "09a68a247fc9fc59bb78e542c5d66e0b72f56fb277f919d3945a6fb5b8565e9b", 1476617,
        "none", "TeleHuman/PBHC", _NO_LICENSE),
    _rj("asap/mimic/robomimic/dance_0605.onnx",
        "9cb9ecb94036fcb3802fd3598409087fc214ea57c01da1fe880c9087770e74cb", 1476249,
        "none", "ccrpRepo/RoboMimic_Deploy", _NO_LICENSE),
    _rj("beyondmimic/Dance_wose.onnx",
        "7ee4434772d48102c4db25ba1fc7d1a81197652060d5524161edd8fa68f751e5", 7306613,
        "MIT", "HybridRobotics/whole_body_tracking"),
    _rj("beyondmimic/Jump_wose.onnx",
        "89bba0bf38a713ef385b28c472bc5ad054e66095bc88414b8a68cad75ef6c671", 1153973,
        "MIT", "HybridRobotics/whole_body_tracking"),
    _rj("beyondmimic/Violin.onnx",
        "1302c774a0e5d9779a2bf1989f68215899ba30940786ef8cbdb2bfec4b1a8773", 1595450,
        "MIT", "HybridRobotics/whole_body_tracking"),
    _rj("beyondmimic/Waltz.onnx",
        "e1f0eefd3f5578b1c52e45700f18e4279403b462eab53814117dc2f87af47569", 1915129,
        "MIT", "HybridRobotics/whole_body_tracking"),
    _rj("kungfubot2/horse_test_43000.onnx",
        "8d3a0affd0a81199413adf485b311753dcc4e03b96231a654d8aea4f73a15b0d", 5695659,
        "none", "TeleHuman/PBHC", _NO_LICENSE),
    _rj("h2h/h2h.pt",
        "4e2d2bd8b05dbb0b6966376269c54de7ebd6994bbdea60b71b4e103f35545545", 4412814,
        "none", "LeCAR-Lab/human2humanoid", _NO_LICENSE),
    _rj("twist/twist_general_motion_tracker.pt",
        "0ec24c54c1e1502f5c7bd27efb39ecc0630c06b5c01dc640a6d493d672fc515c", 4431430,
        "MIT", "YanjieZe/TWIST"),
])

# ----- SONIC (nvidia/GEAR-SONIC on the Hugging Face Hub) -------------------------------------
_SONIC = "https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/"
_SONIC_LICENSE = "NVIDIA Open Model License"
SONIC = {rel: Source(_SONIC + rel, sha, size, _SONIC_LICENSE) for rel, sha, size in (
    ("model_encoder.onnx",
     "013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3", 50100513),
    ("model_decoder.onnx",
     "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed", 40900688),
    ("low_latency/model_encoder.onnx",
     "60be43157f57d812f38bdbb740a5de5d5d070e8840d9edc16f02a91a6d06255b", 45933505),
    ("low_latency/model_decoder.onnx",
     "c4ac2e74045e7cbfb568f15e6bf47ea7ce023df7a94322af50be223e0a628bab", 149763762),
    ("sonic_v1_1/model_encoder.onnx",
     "fb97de22819b2057b41459802128d91723d91a25f0ad73e7bfc41a9cf8365bae", 50117796),
    ("sonic_v1_1/model_decoder.onnx",
     "34bae8570d4a4421a5391a5c2befd745d4a02d182ec539e5f9da44c091c67509", 149778638),
    ("planner_sonic.onnx",
     "39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea", 773952989),
)}

# ----- WBC-AGILE H2 velocity policy (nvidia/agile_wbc_unitree_h2 on the Hub) ----------------
_AGILE_H2 = ("https://huggingface.co/nvidia/agile_wbc_unitree_h2/resolve/"
             "222da1dfecdb708fb77a64096451ce162feec2da/")
AGILE_H2 = {rel: Source(_AGILE_H2 + rel, sha, size, "NVIDIA Open Model License") for rel, sha, size in (
    ("agile_velocity.yaml",
     "707e63dc7406ebb7f9a4d3c39161ea7a024f17e2f722fcadb7096b80d392ddf4", 10781),
    ("agile_velocity.onnx",
     "c9f9f1d2e5460683967921ead8ed00d165bd1cde623b5efaa0b0ea4f327cfe06", 743142),
    ("agile_velocity_initial_values.safetensors",
     "1868d84bcb5d78cd0eb1456ffc7eac79c8df60d49a8ad5a6effcf2ffa51d473d", 1852),
)}

# ----- Microduck (pollen-robotics/microduck-policies on the Hub, Apache-2.0) -----------------
_DUCK = ("https://huggingface.co/pollen-robotics/microduck-policies/resolve/"
         "236d1835b03ac7b45d962efbf2fe3a6940206112/")
MICRODUCK = {rel: Source(_DUCK + rel, sha, 793705, "Apache-2.0") for rel, sha in (
    ("velstand.onnx", "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a"),
    ("alpha_walking.onnx", "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c"),
    ("alpha_stand.onnx", "1569268713e40deea795dd2922dba50d3621e15a872855408b6b1b125b1c094b"),
)}

# ----- Beni (Mondo-Robotics/Open-Beni, MIT), assets/models/ ----------------------------------
_BENI = ("https://raw.githubusercontent.com/Mondo-Robotics/Open-Beni/"
         "4545b86a131d05519050df11a424368ef9f06b4f/assets/models/")
BENI = {rel: Source(_BENI + rel, sha, 5117454, "MIT") for rel, sha in (
    ("policy.onnx", "7b13d7934a2abd1a8adc41aa0377571194f8595e5d311ae40845d3f85a79b014"),
    ("policy_best.onnx", "c33dcaad00eb0ebeac74ba07343c0989ed0b543b8deb42db6f2e76e09c119f9c"),
)}

# ----- Go2 (robogauge/code, MIT), unitree_cpp_deploy/logs/rsl_rl/<run>/exported/ -------------
_GO2 = ("https://raw.githubusercontent.com/robogauge/code/"
        "f116b00a934262348f41cbfd0d07cc4cb6fbf8d8/unitree_cpp_deploy/logs/rsl_rl/")
GO2 = {f"{run}/policy.onnx": Source(f"{_GO2}{run}/exported/policy.onnx", sha, size, "MIT")
       for run, sha, size in (
    ("go2_moe_cts_expert_goal_137000_0.6745",
     "bc08253fd68f661bf6be5ce5ca70cec555c3fde2c397d23fbe9814a998e056f5", 5191324),
    ("go2_moe_cts_fast_flat_v4_fz_54k",
     "f17226e05b7399cfc8d38a662db07a366477df6bfcfcc099df1f7505146a1bd1", 4136621),
)}

# ----- EngineAI (engineai-robotics/engineai_rl_lab, BSD-3-Clause), renamed on download -------
_ENGINEAI = ("https://raw.githubusercontent.com/engineai-robotics/engineai_rl_lab/"
             "c53f7ec614e34f1ea514cefb935894082f3d4c2a/logs/rsl_rl/")
ENGINEAI = {rel: Source(_ENGINEAI + src, sha, 2991404, "BSD-3-Clause") for rel, src, sha in (
    ("pm01_amp_walk.onnx",
     "amp_velocity_flat_pm01/2026-09-14_22-46-03/export/model_19999.onnx",
     "72139ae4228fbcbb5799dcf8eeac9190952ac01bd77ccc89a1bf1efd1684c744"),
    ("t800_amp_walk.onnx",
     "amp_velocity_flat_t800/2026-09-18_12-15-11/export/model_19999.onnx",
     "049df8f0d24bdad0a34d4b1dd9107c81029a7f6528d1de235494d0493cdd1e9b"),
    ("t800_amp_walk_plane.onnx",
     "amp_velocity_flat_t800/2026-09-14_20-18-10/export/model_19999.onnx",
     "ba3c35c2e678887294f5e82915f7e2151b434107f8f1247f7f6ad9b56bb7bc29"),
)}

# ----- RoboParty (Roboparty/roboparty_inference, GPL-3.0), robots/<robot>/models/ ------------
_ROBOPARTY = ("https://raw.githubusercontent.com/Roboparty/roboparty_inference/"
              "49c7872c9dbb61de4b54799569d3e91d5022f4a4/robots/")
ROBOPARTY = {rel: Source(_ROBOPARTY + rel.replace("/", "/models/", 1), sha, size, "GPL-3.0")
             for rel, sha, size in (
    ("rpo/policy.onnx", "6983bc76d4b6dd2f9d773f7543fb26aec26abacde1da11157da8f50b951a7653",
     2269508),
    ("rpo/policy_amp.onnx", "bcded9c9b87aea055326c72b51060770f37af23aaa6b4fdeaff34db5ffa9bd2d",
     1153413),
    ("rp1/policy.onnx", "b0238db4f963a3e519ca8779b5b4df4d3c0dc398b6b973bb7fbe72b95fc70b78",
     1248439),
    ("rp1/policy_rough.onnx",
     "df2a153fff07a6889cbfccdcbe78c6017687d38208e3dc91db06ec9ebda00fc8", 1248439),
)}

# ----- SuperMimic (KyrieYoung926/supermimic_deploy, MIT), the assets/ bundle -----------------
SUPERMIMIC = {
    "config.json": Source(
        "https://raw.githubusercontent.com/KyrieYoung926/supermimic_deploy/"
        "7e63e3bbd5150d55afbdece28278781800f3ed21/assets/config.json",
        "ebc78334ddaa06bf4abd674ce2be496ea27537feb10d9b8dac78e8b2a7d983c8", 7245, "MIT"),
}

# ----- Anchor 1 (ArchonRobotics/anchor) -------------------------------------------------------
# The weights ship only inside a tarball on the Hub (CC BY-NC 4.0): setup does not unpack
# archives, so the two ONNX files point at it with auto=False and MANUAL says how to unpack.
# The offline motions are plain files in the GitHub repository (Apache-2.0).
_ANCHOR_TARBALL = Source(
    "https://huggingface.co/ArchonRobotics/anchor/resolve/"
    "b63cbc26d96be4726896afafa8b116852252eca0/anchor_1_release_v0_policy.tar.gz",
    "c748503517cc7835870d6bcd411ddd3ba2cf09ebf7b3d9dee41a12242376498a", 55877813,
    "CC BY-NC 4.0", note=_NC, auto=False)
_ANCHOR_MOTIONS = ("https://raw.githubusercontent.com/ArchonRobotics/anchor/"
                   "6d8f0db5fec4d8196706e3183ef208bf4c934307/data/offline/anchor_1_release_v0/")
ANCHOR = {
    "anchor_1_release_v0/encoder.onnx": _ANCHOR_TARBALL,
    "anchor_1_release_v0/decoder.onnx": _ANCHOR_TARBALL,
    **{"motions/" + rel: Source(_ANCHOR_MOTIONS + rel, sha, size, "Apache-2.0")
       for rel, sha, size in (
        ("01_side_steps/hprime.npz",
         "cb7fc6840b5f7e6d62879818401915a3d0db85b83d0b5e99415c1c394145df2b", 222574),
        ("02_repeated_kneel/hprime.npz",
         "4e16e9e754ba0604302d7263ddb11d677828a103cd7f9214d22a7fc33d91cafd", 271618),
        ("03_bend_reach/hprime.npz",
         "ff072ca2829b3f577182fb24f339dfd0918df704daf66212dbca3e3cf736e867", 261007),
        ("04_squat/hprime.npz",
         "d1914e56699599ce05913b9fb5249b864ef655b81588022387208b294484df6b", 246511),
        ("05_squat_walk/hprime.npz",
         "ea83637edeff70be82253bbfbd3f56ddaf9be57bf54969a3974da9a21067274b", 270614),
        ("06_one_hand_floor_touch/hprime.npz",
         "07d99c9720e0ab5afa9f2d120e9f0488a3a9c35dd49e21a2e73bc20ec0e3ebe1", 309483),
        ("07_single_knee_kneel/hprime.npz",
         "ae10f49274ed9a06f0c0b0c658be3c8bf929cb913aeed6fa031bd1083fece2c6", 153346),
        ("08_arms_out_ankle_touch/hprime.npz",
         "5bcef9d94b70f0d392670cdff66eafa016af2d71947362d5ec7e7f051dfd0f3a", 303058),
        ("09_toe_tap/hprime.npz",
         "181dcc7fead4e2c6f18dcf20703c5e652f3246d7239f36ef8ba37af3340609ab", 223084),
    )},
}

#: profile -> {path relative to checkpoint_dir: Source}.
SOURCES: dict[str, dict[str, Source]] = {
    **{p: ROBOJUDO for p in (
        "unitree_loco/unitree_g1", "smooth_loco/unitree_g1", "amo_loco/unitree_g1",
        "asap_tracker/unitree_g1", "beyondmimic_tracker/unitree_g1",
        "kungfubot_tracker/unitree_g1", "protomotions_tracker/unitree_g1",
        "twist_tracker/unitree_g1")},
    "sonic/unitree_g1": SONIC,
    "microduck_loco/pollen_microduck": MICRODUCK,
    "beni_loco/mondo_beni": BENI,
    "unitree_loco/unitree_go2": GO2,
    "engineai_loco/engineai_pm01": ENGINEAI,
    "engineai_loco/engineai_t800": ENGINEAI,
    "roboparty_loco/rpo": ROBOPARTY,
    "roboparty_loco/rp1": ROBOPARTY,
    "supermimic/unitree_g1": SUPERMIMIC,
    "anchor/unitree_g1": ANCHOR,
    "agile_loco/unitree_h2": AGILE_H2,
}

#: profile -> how to get a file with no downloadable source.
MANUAL: dict[str, str] = {
    "supermimic/unitree_g1": (
        "policy.onnx is on Google Drive, linked from supermimic_deploy's README section 2 "
        "(the 180000-step export); save it next to config.json, whose onnx_sha256 it must "
        "match (docs/guides/motion_tracking.md#supermimic)"),
    "blinkmimic/unitree_g1": (
        "No published weights: train a policy with BlinkMimic (fuyichen0725/blinkmimic) or "
        "XMimic (nico-bohlinger/xmimic) and put the checkpoint at this path, or pass the "
        "profile's checkpoint option (docs/guides/motion_tracking.md#blinkmimic)"),
    "manager_policy/unitree_g1": (
        "No published weights: train a G1 task with mjlab (mujocolab/mjlab), export the ONNX "
        "and put it at this path, or pass the profile's path option (the export's metadata "
        "must describe an observation hiwbc.controllers.manager_policy can build)"),
    "anchor/unitree_g1": (
        "encoder.onnx and decoder.onnx come in one tarball (CC BY-NC 4.0, non-commercial use "
        "only); setup does not unpack it. From the checkpoint_dir (~/.cache/hiwbc/anchor): "
        "curl -fLO <url>; echo 'c748503517cc7835870d6bcd411ddd3ba2cf09ebf7b3d9dee41a12242376498a  "
        "anchor_1_release_v0_policy.tar.gz' | sha256sum -c; tar xzf "
        "anchor_1_release_v0_policy.tar.gz --strip-components=1 policy/anchor_1_release_v0 "
        "(docs/guides/motion_tracking.md#anchor)"),
}
