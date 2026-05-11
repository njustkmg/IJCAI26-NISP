import os
import sys
import time
from absl import app
from absl import flags
from ml_collections.config_flags import config_flags
from PIL import Image
import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms

from ttda_method import ZeroShotCLIP, ZeroShotNTTA, TPT, Tent, SoTTA, TDA, zs_NISP

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

from data.datautils import AugMixAugmenter
from data.build_dataset import build_test_data
from clip.classifier import *
from utils.utils import *
# from utils.losses import *
from data.dataset_class_names import get_classnames


def init_update_config():

    FLAGS.config.data.test_set = FLAGS.test_set
    FLAGS.config.data.OOD_set = FLAGS.OOD_set
    FLAGS.config.gpu = FLAGS.gpu
    FLAGS.config.w_id = FLAGS.w_id
    FLAGS.config.w_ood = FLAGS.w_ood
    FLAGS.config.lcn = FLAGS.lcn
    FLAGS.config.hidn = FLAGS.hidn
    FLAGS.config.update_batch = FLAGS.update_batch
    FLAGS.config.describe = FLAGS.describe
    FLAGS.config.N_C1 = FLAGS.N_C1
    FLAGS.config.N_C2 = FLAGS.N_C2
    FLAGS.config.topk = FLAGS.topk
    
    FLAGS.config.optim.lr = FLAGS.optim_lr

    # for tent setup
    if FLAGS.config.data.test_set in ['I', 'K', 'A', 'R', 'V'] and FLAGS.config.method == "Tent":
        FLAGS.config.optim.optimizer = "SGD" # SGD, Adam, AdamW
        FLAGS.config.optim.lr = 0.00025
        FLAGS.config.optim.weight_decay = 0
        FLAGS.config.optim.momentum = 0.9  
    
    # Construct the base experiment_id
    if FLAGS.config.data.OOD_ratio > 0:
        if FLAGS.config.describe=='0LC':
            experiment_id = (
                f"{FLAGS.config.describe}_{FLAGS.config.optim.lr}_{FLAGS.config.method}_{FLAGS.config.data.test_set}_"
                f"{FLAGS.config.model.arch.replace('/', '_')}_"
                f"{FLAGS.config.data.OOD_ratio}_{FLAGS.config.anlysis_mode}_"
                f"{FLAGS.config.inference.batch_size}_"
                f"{FLAGS.config.inference.threshold_type}"
            )
        else:
            experiment_id = ( #{FLAGS.config.optim.lr}_
                f"{FLAGS.config.optim.lr}_{FLAGS.config.describe}_{FLAGS.config.N_C1}_{FLAGS.config.method}_{FLAGS.config.data.test_set}_"
                f"{FLAGS.config.model.arch.replace('/', '_')}_"
                f"{FLAGS.config.data.OOD_ratio}_{FLAGS.config.anlysis_mode}_"
                f"{FLAGS.config.inference.batch_size}_"
                f"{FLAGS.config.inference.threshold_type}"
            )
    else:
        experiment_id = (
            f"{FLAGS.config.describe}_{FLAGS.config.method}_{FLAGS.config.data.test_set}_"
            f"{FLAGS.config.model.arch.replace('/', '_')}_"
            f"clean_{FLAGS.config.data.OOD_ratio}_{FLAGS.config.anlysis_mode}_"
            f"bs_{FLAGS.config.inference.batch_size}_"
            f"{FLAGS.config.inference.threshold_type}"
        )
    if FLAGS.config.inference.threshold_type == "fixed":
        experiment_id += f"_{FLAGS.config.inference.fixed_threshold}"

    elif FLAGS.config.method in ['ZS-NTTA',"zs_NISP"]:
        experiment_id += f"_para_{FLAGS.config.w_id,FLAGS.config.w_ood,FLAGS.config.lcn,FLAGS.config.hidn,FLAGS.config.N_C1,FLAGS.config.N_C2,FLAGS.config.topk}_{FLAGS.config.inference.inject_noise_type}_{FLAGS.config.inference.gaussian_rate}_ttda_step_{FLAGS.config.inference.using_ttda_step}_queue_{FLAGS.config.inference.queue_length}_classifier_{FLAGS.config.inference.update_classifier}"

    FLAGS.config.logs.experiment_id = experiment_id


def main(argv):
    print(FLAGS.config)
    init_update_config()
    set_random_seed(FLAGS.config.seed)

    result_path = (
        f"{FLAGS.config.logs.path}/"
        f"{FLAGS.config.logs.experiment_group}/"
        f"{FLAGS.config.data.test_set}/"
        f"{FLAGS.config.method}/"
        f"{FLAGS.config.update_batch}/"
        f"{FLAGS.config.logs.experiment_id}/"
        f"{FLAGS.config.data.OOD_set}.txt"
        )
    # print(result_path)
    # exit()

    if os.path.exists(result_path):
        print("========================= file exists, below is the result =========================")
        with open(result_path, 'r') as f:
            print(f.read())
        print(f"========================= file exists: {result_path} =========================")

        skipped_log_path = os.path.join(FLAGS.config.logs.path, "logs", "skipped_experiments.log")
        os.makedirs(os.path.dirname(skipped_log_path), exist_ok=True)
        with open(skipped_log_path, 'a') as log_file:
            log_file.write(result_path + "\n")
    else:
        print("========================= perform TTDA pipeline =========================")
        main_worker(FLAGS.config)


def main_worker(args):
    print("Use GPU: {} for training".format(args.gpu))

    # create model (zero-shot clip model (ViT-L/14@px336) with promptruning)
    classnames = get_classnames(args.data.test_set)
    args.class_num = len(classnames)
    # args.classnames = classnames
    
    print(f'=> loaded {args.data.test_set} classname')

    if args.method == "ZS-CLIP":
        learner_method = ZeroShotCLIP
    elif args.method == "ZS-NTTA":
        learner_method = ZeroShotNTTA
    elif args.method == "zs_NISP":
        learner_method = zs_NISP
    elif args.method == "TPT":
        learner_method = TPT
    elif args.method == "Tent":
        learner_method = Tent
    elif args.method == "SoTTA":
        learner_method = SoTTA
    elif args.method == "TDA":
        learner_method = TDA
    else:
        raise NotImplementedError
    
    learner = learner_method(args)

    normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                     std=[0.26862954, 0.26130258, 0.27577711])

    results = {}
    # for set_id in datasets:
    if args.method == 'TPT':
        base_transform = transforms.Compose([
            transforms.Resize(args.model.resolution, interpolation=BICUBIC),
            transforms.CenterCrop(args.model.resolution)])
        preprocess = transforms.Compose([
            transforms.ToTensor(),
            normalize])
        data_transform = AugMixAugmenter(base_transform, preprocess, n_views=args.inference.batch_size-1, 
                                        augmix=len(args.data.test_set)>1)
        data_corrupt_transform = AugMixAugmenter(None, preprocess, n_views=args.inference.batch_size-1, 
                                        augmix=len(args.data.test_set)>1)
        batchsize = 1
    else:
        data_transform = transforms.Compose([
            transforms.Resize(args.model.resolution, interpolation=BICUBIC),
            transforms.CenterCrop(args.model.resolution),
            transforms.ToTensor(),
            normalize,
        ])
        data_corrupt_transform = transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ])
        batchsize = args.inference.batch_size

    print("evaluating: {}".format(args.data.test_set))

    val_dataset = build_test_data(args, data_transform, data_corrupt_transform)
    print("number of test samples: {}".format(len(val_dataset)))
    # exit()
    val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=batchsize, shuffle=True,
                num_workers=args.data.workers, pin_memory=True)
        
    results[args.data.test_set] = test_time_adapt_eval(val_loader, learner, args)
    del val_dataset, val_loader
    try:
        print("=> Acc. on testset [{}]: @1 {}/ @5 {}".format(args.data.test_set, results[args.data.test_set][0], results[args.data.test_set][1]))
    except:
        print("=> Acc. on testset [{}]: {}".format(args.data.test_set, results[args.data.test_set]))

    print("======== Result Summary ========")
    print("params: nstep	lr	bs")
    print("\t\t [test_set] \t\t Top-1 acc. \t\t Top-5 acc.")
    for id in results.keys():
        print("{}".format(id), end="	")
    print("\n")
    for id in results.keys():
        print("{:.2f}".format(results[id][0]), end="	")
    print("\n")
    print(args.data.OOD_set)
    print(f"ACC_S: {results[id][0]:.2f}")
    print(f"ACC_N: {results[id][1]:.2f}")
    print(f"ACC_H: {results[id][2]:.2f}")
    print(f"AUROC: {results[id][3]:.2f}")
    print(f"FPR95: {results[id][5]:.2f}")
    # print(f"para_{FLAGS.config.w_id,FLAGS.config.w_ood,FLAGS.config.lcn,FLAGS.config.hidn,FLAGS.config.N_C1,FLAGS.config.N_C2,FLAGS.config.topk}")
    result_path = f"{args.logs.path}/{args.logs.experiment_group}/{args.data.test_set}/{args.method}/{args.update_batch}/{FLAGS.config.logs.experiment_id}/"
    os.makedirs(result_path, exist_ok=True)
    with open(f'{result_path}{FLAGS.config.data.OOD_set}.txt', 'w') as f:
        f.write(str(args) + '\n')
        for id in results.keys():
            if args.data.OOD_set != 'None':
                f.write("ACC_S: {:.2f}\t".format(results[id][0]))
                f.write("ACC_N: {:.2f}\t".format(results[id][1]))
                f.write("ACC_H: {:.2f}\t".format(results[id][2]))
                f.write("AUROC: {:.2f}\t".format(results[id][3]))
                f.write("AUPR: {:.2f}\t".format(results[id][4]))
                f.write("FPR95: {:.2f}\t".format(results[id][5]))
                f.write("Time: {:.2f}\t".format(results[id][6]))
                f.write("id_err: {:.2f}\t".format(results[id][7]))
                f.write("ood_err: {:.2f}\t".format(results[id][8]))
            else:
                f.write("ACC: {:.2f}\t".format(results[id][0]))
        f.write("\n\n\n\n")


def test_time_adapt_eval(val_loader, learner, args):
    batch_time = AverageMeter('Time', ':6.3f', Summary.NONE)
    top1 = AverageMeter('Acc@1', ':6.2f', Summary.AVERAGE)
    top5 = AverageMeter('Acc@5', ':6.2f', Summary.AVERAGE)
    to_np = lambda x: x.data.detach().cpu().numpy()
    progress = ProgressMeter(len(val_loader), [batch_time, top1, top5], prefix='Test: ')
    end = time.time()

    correct = []
    unseen_correct= []
    all_correct=[]
    num_open = 0
    num_id_err = 0
    num_ood_err = 0
    predicted_list=[]
    label_list=[]

    conf_ood = []
    conf_id = []
    class_num = args.class_num
    for i, (images, target) in enumerate(val_loader):
        assert args.gpu is not None
        if isinstance(images, list):
            for k in range(len(images)):
                images[k] = images[k].cuda(args.gpu, non_blocking=True)
            image = images[0]
        else:
            if len(images.size()) > 4:
                # when using ImageNet Sampler as the dataset
                assert images.size()[0] == 1
                images = images.squeeze(0)
            images = images.cuda(args.gpu, non_blocking=True)
            image = images
        target = target.cuda(args.gpu, non_blocking=True)
        
        learner.setup(images, target)
        # print(target[:10])
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                output, image_feature_raw = learner.get_output(image)

                assert output.dim() == 2
                _, predicted = output.max(dim=-1) # 1x10
                
                if args.method in ['ZS-NTTA',"zs_NISP"] and args.inference.batch_size == 1:
                    ttda_queue_length = args.inference.ttda_queue_length
                else:
                    ttda_queue_length = args.inference.batch_size
                #!
                if args.method in ['ZS-NTTA',"zs_NISP"] and i * args.inference.batch_size > args.inference.using_ttda_step * ttda_queue_length:
                    unseen_mask, conf = learner.get_unseen_mask(output, image, image_feature_raw, i, target)
                else:
                    unseen_mask = learner.get_unseen_mask(output, image, image_feature_raw, i, target)
                    logit = F.softmax(output, dim=1)
                    conf, _ = logit.max(dim=-1)

                
                if args.method == 'TDA':
                    print(args.method)
                    output = learner.run_test_tda(image_feature_raw, output)
                    _, predicted = output.max(dim=-1)

                if args.method in ['ZS-NTTA',"zs_NISP"] and args.inference.update_classifier == 'TDA':
                    print(args.inference.update_classifier)
                    
                    output = learner.run_test_tda(image_feature_raw, output)
                    _, predicted = output.max(dim=-1)

                valid_mask = target >= 0 #针对纯噪声样本
                conf_ood.extend(conf[(target == class_num) & valid_mask].detach().cpu().tolist())
                conf_id.extend(conf[(target < class_num) & valid_mask].detach().cpu().tolist())

                seen_labels = torch.where((target > class_num - 1) & valid_mask, false, target) #id_label
                unseen_labels = torch.where((target > class_num - 1) & valid_mask, one, false) #ood_tag
                all_labels = torch.where((target > class_num - 1) & valid_mask, one, target) #ood_1 id_label

                correct.append(predicted[valid_mask].eq(seen_labels[valid_mask]))
                unseen_correct.append(predicted[valid_mask].eq(unseen_labels[valid_mask]))
                all_correct.append(predicted[valid_mask].eq(all_labels[valid_mask]))

                num_open += torch.gt(target[valid_mask], class_num - 1).sum()
                
                id_err = ((target < class_num) & (predicted == class_num) & valid_mask).sum() #错误id伪标签
                ood_err = ((target == class_num) & (predicted < class_num) & valid_mask).sum() #错误ood伪标签
                num_id_err += id_err
                num_ood_err += ood_err
                exit()

                predicted_list.append(predicted.long().cpu())
                label_list.append(all_labels.long().cpu())

        if args.data.OOD_set != 'None':
            print(len(torch.cat(correct).cpu().numpy()))
            seen_acc = round(torch.cat(correct).cpu().numpy().sum() / (len(torch.cat(correct).cpu().numpy()) - num_open.cpu().numpy()), 4)
            unseen_acc = round(torch.cat(unseen_correct).cpu().numpy().sum() / num_open.cpu().numpy(), 4)
            h_score = round((2 * seen_acc * unseen_acc) / (seen_acc + unseen_acc), 4)
            print(f'Batch: ({i}/{len(val_loader)})\t Cumulative Results: '
                f'ACC_S: {seen_acc * 100:.2f}\tACC_N: {unseen_acc * 100:.2f}\t'
                f'ACC_H: {h_score * 100:.2f}\tID: {len(torch.cat(correct).cpu().numpy()) - num_open.cpu().numpy():.2f}\t'
                f'OOD: {num_open.cpu().numpy():.2f}, id_err: {num_id_err}, ood_err: {num_ood_err}')

        else:
            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5)) # output: [bs, cls]
                    
            top1.update(acc1[0], image.size(0))
            top5.update(acc5[0], image.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()
            progress.display(i)


    if args.method == "Tent":
        learner.writer.close()

    if args.data.OOD_set != 'None':
        if args.inference.threshold_type == 'adaptive':
            conf_to_save = {
                'conf_ood': conf_ood,
                'conf_id': conf_id
            }
            conf_path = f"{args.logs.conf_path}/{args.logs.experiment_group}/{args.data.test_set}/{args.method}/"
            os.makedirs(conf_path, exist_ok=True)
            pkl_save_path = f'{conf_path}/{args.logs.experiment_id}.pkl'
            save_pkl(pkl_save_path, conf_to_save)

            if args.data.OOD_ratio > 0 or args.method == 'ZS-NTTA':
                plot_distribution(args, conf_id, conf_ood, args.logs.experiment_id)

        if args.data.OOD_ratio > 0:
            auroc, aupr, fpr = get_measures(conf_id, conf_ood)
        else:
            auroc, aupr, fpr = 0, 0, 0
        run_time = time.time() - end
        return [seen_acc * 100, unseen_acc * 100, h_score * 100, auroc * 100, aupr * 100, fpr * 100, run_time, num_id_err, num_ood_err]
    else:
        progress.display_summary()
        return [top1.avg, top5.avg]


FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", None, "Training configuration.", lock_config=False)
flags.DEFINE_string(name='test_set', default='CIFAR-10', help='ID dataset.')
flags.DEFINE_string(name='OOD_set', default='SVHN', help='OOD dataset.')
flags.DEFINE_string(name='describe', default='DE', help='describtion.')

flags.DEFINE_integer(name='gpu', default=0, help='gpu number.')
flags.DEFINE_float(name='w_id', default=0.0, help='w_id.', lower_bound=0.0, upper_bound=10)
flags.DEFINE_float(name='w_ood', default=0.0, help='w_ood.', lower_bound=0.0, upper_bound=10)
flags.DEFINE_integer(name='lcn', default=3, help='lcn.')
flags.DEFINE_integer(name='hidn', default=128, help='hidn.')
flags.DEFINE_integer(name='update_batch', default=469, help='update_batch.')
flags.DEFINE_integer(name='N_C1', default=14, help='NC1.')
flags.DEFINE_integer(name='N_C2', default=14, help='NC2.')
flags.DEFINE_float(name='topk', default=0.1, help='topk.')
flags.DEFINE_float(name='optim_lr', default=0.01, help='optim_lr.')



if __name__ == '__main__':
    app.run(main)