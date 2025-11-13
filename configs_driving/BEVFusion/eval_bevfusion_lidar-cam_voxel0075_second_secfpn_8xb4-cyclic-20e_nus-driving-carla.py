_base_ = [
    '../../configs_driving/BEVFusion/bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic_nus-driving-carla.py'
]

data_root = 'data/driving/di_day/'
metainfo = dict(version='v1.0-test')

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file='nuscenes-driving_infos_test.pkl',
        metainfo=metainfo)
    )
test_dataloader = val_dataloader

val_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-driving_infos_test.pkl',
    dataset_type='driving')

test_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-driving_infos_test.pkl',
    dataset_type='driving')