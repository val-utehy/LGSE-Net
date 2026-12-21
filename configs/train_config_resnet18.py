from torch import optim

from datasets.coco import CocoDetection
from transforms import presets
from optimizer import param_dict

# Training settings kept identical to the DASH-DETR experiment for a fair comparison.
num_epochs = 12
batch_size = 2
num_workers = 4
pin_memory = True
print_freq = 50
starting_epoch = 0
max_norm = 0.1
train_stage_schedule = None

output_dir = None
find_unused_parameters = False

coco_path = "/home/hieutb/NVDat/Dataset/Blur"
train_transform = presets.detr
train_dataset = CocoDetection(
    img_folder=f"{coco_path}/train2017",
    ann_file=f"{coco_path}/annotations/instances_train2017.json",
    transforms=train_transform,
    train=True,
)
test_dataset = CocoDetection(
    img_folder=f"{coco_path}/val2017",
    ann_file=f"{coco_path}/annotations/instances_val2017.json",
    transforms=None,
)

model_path = "configs/salience_detr/salience_detr_resnet18_800_1333.py"
resume_from_checkpoint = None

learning_rate = 1e-4
optimizer = optim.AdamW(lr=learning_rate, weight_decay=1e-4, betas=(0.9, 0.999))
lr_scheduler = optim.lr_scheduler.MultiStepLR(milestones=[10], gamma=0.1)
param_dicts = param_dict.finetune_backbone_and_linear_projection(lr=learning_rate)
