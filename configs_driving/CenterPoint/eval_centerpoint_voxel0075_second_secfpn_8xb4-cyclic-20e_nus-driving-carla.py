# _base_ = ['../../configs/centerpoint/centerpoint_voxel01_second_secfpn_8xb4-cyclic-20e_nus-3d.py']
_base_ = ['../../configs_driving/CenterPoint/centerpoint_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-driving-carla.py']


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

vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='Det3DLocalVisualizer', vis_backends=vis_backends, name='visualizer',)
default_hooks = dict(  
    visualization=dict(type='Det3DVisualizationHook',
                       draw=True,
                       show=False,  # disable show to avoid potential OOM
                       draw_gt=True,
                       draw_pred=True,
                       vis_task='lidar_det',
                       interval=1))