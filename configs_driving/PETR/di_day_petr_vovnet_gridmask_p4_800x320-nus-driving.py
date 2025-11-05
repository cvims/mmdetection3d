_base_ = [
    '../../projects/PETR/configs/petr_vovnet_gridmask_p4_800x320-nus-driving.py'
]

data_root = 'data/nuscenes-driving/di_day/'


db_sampler = dict(
    data_root=data_root,
    info_path=data_root + 'nuscenes-driving_dbinfos_train.pkl'
)

train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
    )
)

test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
    )
)

val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
    )
)

val_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-driving_infos_val.pkl'
)

test_evaluator = dict(
    data_root=data_root,
    ann_file=data_root + 'nuscenes-driving_infos_test.pkl'
)
