# nuScenes dev-kit.
# Code written by Holger Caesar, 2018.

from typing import Dict, List

from nuscenesdriving import NuScenesDrivIng


# train = [f'{i:03d}' for i in range(50)]
# val = [f'{i:03d}' for i in range(50, 100)]
# test = [f'{i:03d}' for i in range(100, 150)]

train = [
        "drivIng_long_5_expert_traj_route7_10_15_14_46_54",
        "drivIng_long_9_expert_traj_route9_10_13_21_55_04",
        "drivIng_long_8_expert_traj_route7_10_14_15_07_58",
        "drivIng_long_8_expert_traj_route6_10_20_20_01_42",
        "drivIng_long_8_expert_traj_route14_10_20_21_14_34",
        "drivIng_long_8_expert_traj_route5_10_20_19_57_47",
        "drivIng_long_9_expert_traj_route10_10_13_22_03_22",
        "drivIng_long_8_expert_traj_route18_10_22_01_32_19",
        "drivIng_long_9_expert_traj_route3_10_21_22_30_59",
        "drivIng_long_8_expert_traj_route15_10_20_21_18_21",
        "drivIng_long_9_expert_traj_route3_10_13_18_32_13",
        "drivIng_long_3_expert_traj_route0_10_15_11_46_43",
        "drivIng_long_9_expert_traj_route11_10_13_22_07_15",
        "drivIng_long_3_expert_traj_route0_10_14_11_39_25",
        "drivIng_long_4_expert_traj_route5_10_15_14_31_05",
        "drivIng_long_8_expert_traj_route13_10_20_21_10_44",
        "drivIng_long_8_expert_traj_route8_10_14_15_16_05",
        "drivIng_long_9_expert_traj_route6_10_14_12_35_31",
        "drivIng_long_8_expert_traj_route10_10_13_22_30_30",
        "drivIng_long_9_expert_traj_route1_10_20_17_27_39",
        "drivIng_long_5_expert_traj_route2_10_15_13_07_46",
        "drivIng_long_5_expert_traj_route24_10_20_13_47_16",
        "drivIng_long_9_expert_traj_route2_10_14_11_55_40",
        "drivIng_long_9_expert_traj_route12_10_13_22_10_53",
        "drivIng_long_5_expert_traj_route8_10_15_14_53_30",
        "drivIng_long_9_expert_traj_route11_10_14_18_31_52",
        "drivIng_long_8_expert_traj_route5_10_13_19_19_52",
        "drivIng_long_9_expert_traj_route1_10_21_19_35_33",
        "drivIng_long_4_expert_traj_route8_10_15_15_08_44",
        "drivIng_long_9_expert_traj_route3_10_20_17_34_57",
        "drivIng_long_4_expert_traj_route7_10_13_18_34_41",
        "drivIng_long_9_expert_traj_route1_10_13_17_01_47",
        "drivIng_long_8_expert_traj_route1_10_14_11_16_33",
        "drivIng_long_4_expert_traj_route5_10_14_20_21_17",
        "drivIng_long_3_expert_traj_route6_10_15_14_26_47",
        "drivIng_long_9_expert_traj_route14_10_14_19_10_41",
        "drivIng_long_8_expert_traj_route14_10_14_00_47_49",
        "drivIng_long_5_expert_traj_route29_10_20_14_48_54",
        "drivIng_long_8_expert_traj_route11_10_20_21_01_57",
        "drivIng_long_5_expert_traj_route27_10_20_14_38_43",
        "drivIng_long_9_expert_traj_route13_10_13_22_21_12",
        "drivIng_long_9_expert_traj_route2_10_13_17_43_44",
        "drivIng_long_3_expert_traj_route0_10_13_17_55_55",
        "drivIng_long_8_expert_traj_route13_10_14_00_43_30",
        "drivIng_long_8_expert_traj_route6_10_14_15_01_48",
        "drivIng_long_8_expert_traj_route7_10_13_20_35_37",
        "drivIng_long_8_expert_traj_route11_10_14_15_49_27",
        "drivIng_long_8_expert_traj_route1_10_20_18_20_13",
        "drivIng_long_9_expert_traj_route12_10_14_18_42_42",
        "drivIng_long_5_expert_traj_route6_10_15_14_37_19",
        "drivIng_long_9_expert_traj_route2_10_21_19_58_44",
        "drivIng_long_9_expert_traj_route4_10_14_12_11_22",
        "drivIng_long_9_expert_traj_route13_10_14_19_00_17",
        "drivIng_long_9_expert_traj_route4_10_13_19_17_51",
        "drivIng_long_5_expert_traj_route21_10_20_12_57_36",
        "drivIng_long_5_expert_traj_route9_10_15_15_01_51",
        "drivIng_long_9_expert_traj_route4_10_21_23_05_24",
        "drivIng_long_8_expert_traj_route12_10_20_21_07_10",
        "drivIng_long_8_expert_traj_route11_10_13_23_11_56",
        "drivIng_long_9_expert_traj_route8_10_14_15_35_12",
        "drivIng_long_4_expert_traj_route8_10_13_18_39_03",
        "drivIng_long_8_expert_traj_route15_10_14_01_29_36",
        "drivIng_long_3_expert_traj_route6_10_22_00_09_52",
        "drivIng_long_5_expert_traj_route22_10_20_13_04_21",
        "drivIng_long_8_expert_traj_route8_10_20_20_11_33",
        "drivIng_long_8_expert_traj_route2_10_20_18_27_16",
        "drivIng_long_9_expert_traj_route8_10_13_21_50_50",
        "drivIng_long_8_expert_traj_route5_10_14_14_57_05",
        "drivIng_long_8_expert_traj_route14_10_14_16_28_24",
        "drivIng_long_9_expert_traj_route15_10_14_19_18_57",
        "drivIng_long_8_expert_traj_route2_10_14_12_21_36",
        "drivIng_long_4_expert_traj_route0_10_15_11_47_06",
        "drivIng_long_4_expert_traj_route5_10_13_18_21_50",
        "drivIng_long_4_expert_traj_route8_10_15_00_35_23",
        "drivIng_long_4_expert_traj_route0_10_13_16_10_37",
        "drivIng_long_3_expert_traj_route0_10_13_16_10_34",
        "drivIng_long_8_expert_traj_route7_10_20_20_05_50",
        "drivIng_long_8_expert_traj_route12_10_13_23_56_50",
        "drivIng_long_9_expert_traj_route2_10_20_17_31_29",
        "drivIng_long_8_expert_traj_route13_10_14_16_18_32",
        "drivIng_long_5_expert_traj_route25_10_20_13_50_26",
        "drivIng_long_5_expert_traj_route28_10_20_14_45_08",
        "drivIng_long_9_expert_traj_route14_10_13_22_32_01",
        "drivIng_long_8_expert_traj_route10_10_20_20_56_56",
        "drivIng_long_9_expert_traj_route7_10_14_14_20_19",
        "drivIng_long_4_expert_traj_route0_10_14_11_09_09",
        "drivIng_long_8_expert_traj_route2_10_13_19_06_49",
        "drivIng_long_4_expert_traj_route0_10_14_11_39_46",
        "drivIng_long_9_expert_traj_route10_10_14_18_25_21",
        "drivIng_long_8_expert_traj_route12_10_14_16_03_12",
        "drivIng_long_3_expert_traj_route6_10_13_21_15_26",
        "drivIng_long_8_expert_traj_route8_10_13_21_27_51",
        "drivIng_long_8_expert_traj_route16_10_20_21_21_33",
        "drivIng_long_8_expert_traj_route10_10_14_15_31_03",
        "drivIng_long_3_expert_traj_route0_10_21_14_08_27",
        "drivIng_long_5_expert_traj_route5_10_15_14_32_15",
        "drivIng_long_9_expert_traj_route3_10_14_12_01_09",
        "drivIng_long_4_expert_traj_route7_10_15_15_04_07",
        "drivIng_long_0_traj_expert_route2_10_09_16_07_38",
        "drivIng_long_2_traj_expert_route4_10_09_17_12_58",
        "drivIng_long_0_traj_expert_route0_10_09_15_58_50",
        "drivIng_long_2_traj_expert_route7_10_09_17_26_49",
        "drivIng_long_8_traj_expert_route0_10_10_10_57_52",
        "drivIng_long_1_traj_expert_route4_10_09_18_17_12",
        "drivIng_long_2_traj_expert_route0_10_09_16_38_36",
        "drivIng_long_2_traj_expert_route5_10_09_17_20_19",
        "drivIng_long_1_traj_expert_route10_10_09_21_06_33",
        "drivIng_long_1_traj_expert_route9_10_09_21_02_48",
        "drivIng_long_0_traj_expert_route4_10_09_16_17_40",
        "drivIng_long_10_traj_expert_route1_10_10_17_02_48",
        "drivIng_long_2_traj_expert_route12_10_09_18_57_38",
        "drivIng_long_11_traj_expert_route0_10_10_16_59_33",
        "drivIng_long_2_traj_expert_route13_10_09_19_02_16",
        "drivIng_long_0_traj_expert_route10_10_09_18_46_39",
        "drivIng_long_1_traj_expert_route3_10_09_17_27_11",
        "drivIng_long_10_traj_expert_route0_10_10_16_59_28",
        "drivIng_long_2_traj_expert_route11_10_09_18_54_20"
    ]

val = ['drivIng_long_1_traj_expert_route1_10_09_16_36_56', 'drivIng_long_0_traj_expert_route1_10_09_16_03_55', 'drivIng_long_2_traj_expert_route1_10_09_16_43_32', 'drivIng_long_1_traj_expert_route0_10_09_15_58_58', 'drivIng_long_0_traj_expert_route11_10_09_19_33_13', 'drivIng_long_0_traj_expert_route3_10_09_16_11_34', 'drivIng_long_3_traj_expert_route0_10_09_16_54_44', 'drivIng_long_1_traj_expert_route7_10_09_19_47_40']
test = val


def create_splits_logs(split: str, nusc: 'NuScenesDrivIng') -> List[str]:
    """
    Returns the logs in each dataset split of nuScenes.
    Note: Previously this script included the teaser dataset splits. Since new scenes from those logs were added and
          others removed in the full dataset, that code is incompatible and was removed.
    :param split: NuScenesDrivIng split.
    :param nusc: NuScenesDrivIng instance.
    :return: A list of logs in that split.
    """
    # Load splits on a scene-level.
    scene_splits = create_splits_scenes(verbose=False)

    assert split in scene_splits.keys(), 'Requested split {} which is not a known NuScenesDrivIng split.'.format(split)

    # Check compatibility of split with nusc_version.
    version = nusc.version
    if split in {'train', 'val', 'train_detect', 'train_track'}:
        assert version.endswith('trainval'), \
            'Requested split {} which is not compatible with NuScenesDrivIng version {}'.format(split, version)
    elif split in {'mini_train', 'mini_val'}:
        assert version.endswith('mini'), \
            'Requested split {} which is not compatible with NuScenesDrivIng version {}'.format(split, version)
    elif split == 'test':
        assert version.endswith('test'), \
            'Requested split {} which is not compatible with NuScenesDrivIng version {}'.format(split, version)
    else:
        raise ValueError('Requested split {} which this function cannot map to logs.'.format(split))

    # Get logs for this split.
    scene_to_log = {scene['name']: nusc.get('log', scene['log_token'])['logfile'] for scene in nusc.scene}
    logs = set()
    scenes = scene_splits[split]
    for scene in scenes:
        logs.add(scene_to_log[scene])

    return list(logs)


def create_splits_scenes(verbose: bool = False) -> Dict[str, List[str]]:
    """
    Similar to create_splits_logs, but returns a mapping from split to scene names, rather than log names.
    The splits are as follows:
    - train/val/test: The splits of the NuScenesDrivIng dataset.
    - mini_train/mini_val: Train and val splits of the mini subset used for visualization and debugging (8/2 scenes).
    - train_detect/train_track: Two halves of the train split used for separating the training sets of detector and
        tracker if required.
    :param verbose: Whether to print out statistics on a scene level.
    :return: A mapping from split name to a list of scenes names in that split.
    """
    # Use hard-coded splits.
    # all_scenes = train + val + test
    # assert len(all_scenes) == 1000 and len(set(all_scenes)) == 1000, 'Error: Splits incomplete!'
    scene_splits = {'train': train, 'val': val, 'test': test}
                    # 'mini_train': mini_train, 'mini_val': mini_val,
                    # 'train_detect': train_detect, 'train_track': train_track}

    # Optional: Print scene-level stats.
    if verbose:
        for split, scenes in scene_splits.items():
            print('%s: %d' % (split, len(scenes)))
            print('%s' % scenes)

    return scene_splits


if __name__ == '__main__':
    # Print the scene-level stats.
    create_splits_scenes(verbose=True)
