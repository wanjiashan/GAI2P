import math
import torch

class BaseOptions:
    def __init__(self):
        self.epoch = 25
        self.root_path = '.'
        self.save_path = "checkpoints"
        self.log_path = "logs"
        self.accumulation_frame_num = 3
        self.accumulation_frame_skip = 6

        self.crop_original_top_rows = 50
        self.img_scale = 0.5
        self.img_H = 160  # 320 * 0.5
        self.img_W = 512  # 1224 * 0.5 - 50
        self.img_fine_resolution_scale = 32

        self.num_pc = 20480
        self.num_kpt = 64
        self.pc_min_range = -1.0
        self.pc_max_range = 80.0
        self.node_a_num = 1280
        self.node_b_num = 1280
        self.k_ab = 16
        self.k_interp_ab = 3
        self.k_interp_point_a = 3
        self.k_interp_point_b = 3

        # CAM coordinate
        self.P_tx_amplitude = 10
        self.P_ty_amplitude = 0
        self.P_tz_amplitude = 10
        self.P_Rx_amplitude = 0.0 * math.pi / 12.0
        self.P_Ry_amplitude = 2.0 * math.pi
        self.P_Rz_amplitude = 0.0 * math.pi / 12.0
        self.dist_thres = 1.0
        self.img_thres = 0.9
        self.pc_thres = 0.9
        self.pos_margin = 0.2
        self.neg_margin = 1.8
        self.feature_fusion_loss_weight = 0.1
        self.feature_fusion_trans_scale = 10.0

        self.train_batch_size = 1
        self.val_batch_size = 1
        self.num_workers = 8
        self.gpu_ids = [0]
        self.device = torch.device('cuda', self.gpu_ids[0])
        # self.device = torch.device('cpu')
        self.norm = 'gn'
        self.group_norm = 32
        self.norm_momentum = 0.1
        self.activation = 'relu'
        self.lr = 1e-3
        self.min_lr = 1e-5
        self.lr_decay_step = 0.25
        self.lr_decay_scale = 0.5
        self.val_freq = 100

class Options_KITTI(BaseOptions):
    def __init__(self):
        super().__init__()
        self.data_path = "../gai2p_data"


class Options_UAVScenes(BaseOptions):
    def __init__(self):
        super().__init__()
        self.data_path = "data_set/uavscenes"
        self.img_H, self.img_W = 224, 256
        self.num_workers = 2


class Options_HFUT_OP360(BaseOptions):
    def __init__(self):
        super().__init__()
        self.data_path = "data_set/hfut_op360"
        self.img_H, self.img_W = 192, 320
        self.num_workers = 2


DATASETS = {
    "kitti": Options_KITTI,
    "uavscenes": Options_UAVScenes,
    "hfut_op360": Options_HFUT_OP360,
}


def dataset_name(value):
    name = value.lower().replace("-", "").replace("_", "")
    for key in DATASETS:
        if key.replace("_", "") == name:
            return key
    raise ValueError("Expected KITTI, UAVScenes or HFUT-OP360")


def add_dataset_args(parser):
    parser.add_argument("dataset", type=dataset_name, choices=DATASETS)
    parser.add_argument("--data-path", "--data_path", help="Root containing split manifests")
    parser.add_argument("--num-workers", type=int)


def make_options(args):
    opt = DATASETS[args.dataset]()
    opt.dataset = args.dataset
    if args.data_path:
        opt.data_path = args.data_path
    if args.num_workers is not None:
        opt.num_workers = args.num_workers
    return opt


def make_dataset(opt, split, inference=False):
    if opt.dataset == "kitti":
        from .kitti import kitti_pc_img_dataset
        return kitti_pc_img_dataset(opt, split, is_front=False)
    from .registration import RegistrationDataset
    return RegistrationDataset(opt, split, inference=inference)
