
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from transunet3d_model import TransUNet
from hungarian3d import HungarianMatcher3D, compute_loss_hungarian, cnn_compute_ce_loss, cnn_compute_dice_loss

# ── from network_trainer.py ─────────────
#taken from becks code
def poly_lr(epoch, max_epochs, initial_lr, exponent=0.9):
    return initial_lr * (1 - epoch / max_epochs) ** exponent


def maybe_to_torch(d):
    """
    converts numpy arrays to floats
    """
    if isinstance(d, list):
        d = [maybe_to_torch(i) if not isinstance(i, torch.Tensor) else i for i in d]
    elif not isinstance(d, torch.Tensor):
        d = torch.from_numpy(d).float()
    return d
# ──────────────────────

class TransUNetTrainer:

    def __init__(self,
                 output_folder='./checkpoints',
                 initial_lr=1e-4,         # AdamW default (paper uses 1e-4)
                 max_num_epochs=1000,
                 num_batches_per_epoch=250,
                 num_val_batches_per_epoch=50,
                 fp16=True,               # mixed precision — halves memory
                 save_every=50,
                 num_classes=10,
                 patch_size=(40, 224, 192),
                 batch_size=2,
                 plot_title = "Model",
                 ):

        self.output_folder         = output_folder
        self.initial_lr            = initial_lr
        self.max_num_epochs        = max_num_epochs
        self.num_batches_per_epoch = num_batches_per_epoch
        self.num_val_batches_per_epoch = num_val_batches_per_epoch
        self.fp16                  = fp16
        self.save_every            = save_every
        self.num_classes           = num_classes
        self.patch_size            = patch_size
        self.batch_size            = batch_size
        self.epoch                 = 0
        self.plot_title            = plot_title + " Loss"

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"training on: {self.device}")

        # loss tracking
        self.all_tr_losses  = [None] * self.max_num_epochs
        self.all_val_losses = [None] * self.max_num_epochs

        os.makedirs(output_folder, exist_ok=True)

    def initialize(self):
        """build model, optimizer, matcher, scaler"""

        # ── model ──────────────────────────────────────────────
        self.network = TransUNet(
            input_channels=1,
            base_num_features=32,
            num_classes=self.num_classes,
            num_pool=5,
            pool_op_kernel_sizes=[[1,2,2],[2,2,2],[2,2,2],[2,2,2],[2,2,2]], #might remove if causes issues
            conv_kernel_sizes=[[1,3,3],[3,3,3],[3,3,3],[3,3,3],[3,3,3],[3,3,3]],
            patch_size=list(self.patch_size),
            is_max=True,
            is_max_cls=True,
            is_max_ds=True,
            is_max_hungarian=True,
            mw=1.0,
            deep_supervision=False,
            is_max_bottleneck_transformer=True,
            vit_depth=12,               # paper uses 12 for best results
        ).to(self.device)

        # ── optimizer — AdamW matches paper ──────────────
        self.optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.initial_lr,
            weight_decay=1e-4,
        )

        # ── Hungarian matcher ─────────────────────
        self.matcher = HungarianMatcher3D(
            cost_class=2.0,
            cost_mask=5.0,
            cost_dice=5.0,
        )

        # ── mixed precision scaler ──────────────────────────────
        # from network_trainer.py _maybe_init_amp pattern
        self.amp_grad_scaler = GradScaler(device='cuda') if self.fp16 else None

        print("model initialized")
        total = sum(p.numel() for p in self.network.parameters())
        print(f"total parameters: {total:,}")

    def run_iteration(self, data_generator, do_backprop=True):
        """
        single training or validation step.
        pattern taken directly from network_trainer.py run_iteration()

        note: do_backprop set to false will be used during validation run
        forward and backward pass happen but weights are not updated
        """
        # get batch from generator
        data_dict = next(data_generator)
        data   = maybe_to_torch(data_dict['data']).to(self.device)
        
        if 'target' in data_dict:
            #Transformer decoder mode
            target = [{k: v.to(self.device) for k, v in t.items()} for t in data_dict['target']]
        
        else:
            #CNN mode
            target = [{
                'labels': l.to(self.device),
                'masks' : m.to(self.device),
            } for l, m in zip(data_dict['labels'], data_dict['masks'])]

        # move targets to device
        

        self.optimizer.zero_grad()

        # ── forward + loss ─────────────────────────────────────
        if self.fp16:
            # mixed precision — from network_trainer.py lines 837-846
            with autocast(device_type='cuda'):
                output = self.network(data)
                del data
                        # check for NaN
                #for diagnosing erorr when using TransformerDecoder
                # if torch.isnan(output['pred_masks']).any():
                #     print(f"NaN in pred_masks at epoch {self.epoch}")
                # if torch.isnan(output['pred_logits']).any():
                #     print(f"NaN in pred_logits at epoch {self.epoch}")
                # print(f"pred_masks range: {output['pred_masks'].min():.3f} to {output['pred_masks'].max():.3f}")

                #CNN-Only mode
                if not self.network.is_max:
                    seg = output[0] if isinstance(output, tuple) else output

                    B, C, D, H, W = seg.shape
                    gt_seg = torch.zeros(B, D, H, W,
                                        dtype=torch.long,
                                        device=self.device)
                    for b, t in enumerate(target):
                        for mask, label in zip(t['masks'], t['labels']):
                            gt_seg[b][mask.bool()] = label
                    l =cnn_compute_ce_loss(seg, gt_seg) + cnn_compute_dice_loss(seg,gt_seg,self.num_classes)
                else:    
                    l = compute_loss_hungarian(
                        outputs=output,
                        targets=target,
                        idx=self.epoch,
                        matcher=self.matcher,
                        num_classes=self.num_classes,
                        cost_weight=[2, 5, 5],
                    )
            if do_backprop:
                self.amp_grad_scaler.scale(l).backward()
                self.amp_grad_scaler.step(self.optimizer)
                self.amp_grad_scaler.update()
        else:
            output = self.network(data)
            del data

            if not self.network.is_max:
                #CN-only mode
                seg = output[0] if isinstance(output, tuple) else output

                B, C, D, H, W = seg.shape
                gt_seg = torch.zeros(B, D, H, W,
                                    dtype=torch.long,
                                    device=self.device)
                for b, t in enumerate(target):
                        for mask, label in zip(t['masks'], t['labels']):
                            gt_seg[b][mask.bool()] = label
                l =cnn_compute_ce_loss(seg, gt_seg) + cnn_compute_dice_loss(seg,gt_seg,self.num_classes)
            else:
                #set to batch dice loss
                l = compute_loss_hungarian(
                    outputs=output,
                    targets=target,
                    idx=self.epoch,
                    matcher=self.matcher,
                    num_classes=self.num_classes,
                    cost_weight=[2, 5, 5],
                )
            if do_backprop:
                l.backward()
                self.optimizer.step()

        del target
        return l.detach().cpu().numpy()

    def run_training(self, tr_gen, val_gen):
        """
        main training loop.
        structure taken from network_trainer.py run_training() lines 484-554
        """
        # loss tracking
        self.all_tr_losses  = [None] * self.max_num_epochs
        self.all_val_losses = [None] * self.max_num_epochs
        while self.epoch < self.max_num_epochs:
            print(f"\n── epoch {self.epoch} ──────────────────────")

            # ── train ──────────────────────────
            self.network.train()
            train_losses = [None] * self.num_batches_per_epoch
            for i in range(self.num_batches_per_epoch):
                l = self.run_iteration(tr_gen, do_backprop=True)
                train_losses[i]= l
            self.all_tr_losses[self.epoch] = np.mean(train_losses) #self.all_tr_losses should be len(self.max_num_epochs)
            print(f"train loss: {self.all_tr_losses[self.epoch]:.4f}")

            # ── validate ───────────────────────
            self.network.eval()
            val_losses = [None] * self.num_val_batches_per_epoch
            with torch.no_grad():
                for i in range(self.num_val_batches_per_epoch):
                    l = self.run_iteration(val_gen, do_backprop=False)
                    val_losses[i] = l
            self.all_val_losses[self.epoch] = np.mean(val_losses)
            print(f"val loss:   {self.all_val_losses[self.epoch]:.4f}")

            # ── update learning rate — poly_lr from network_trainer.py
            new_lr = poly_lr(self.epoch, self.max_num_epochs, self.initial_lr, 0.9)
            self.optimizer.param_groups[0]['lr'] = new_lr
            print(f"lr:         {new_lr:.6f}")

            # ── checkpoint ──────────────────────────
            if self.epoch % self.save_every == (self.save_every - 1):
                self.save_checkpoint(f'{self.output_folder}/checkpoint_ep{self.epoch}.pt')

            self.epoch += 1

        # save final
        self.save_checkpoint(f'{self.output_folder}/model_final.pt')
        print("training complete")

        #run final visualization
        self.visualize_loss()

    def visualize_loss(self):
        plt.figure(figsize=(10,7))
        plt.plot(self.all_tr_losses, label='train loss',color='blue')
        plt.plot(self.all_val_losses, label='val loss', color='red')
        plt.xlabel('epoch')
        plt.ylabel('loss')
        plt.title(self.plot_title)
        plt.legend()
        plt.grid(True)
        plt.savefig(self.output_folder + self.plot_title+ '.jpg')
        plt.show()


    def save_checkpoint(self, path):
        """pattern from network_trainer.py save_checkpoint"""
        torch.save({
            'epoch':                    self.epoch,
            'model_state_dict':         self.network.state_dict(),
            'optimizer_state_dict':     self.optimizer.state_dict(),
            'amp_grad_scaler':          self.amp_grad_scaler.state_dict() if self.fp16 else None,
            'all_tr_losses':            self.all_tr_losses,
            'all_val_losses':           self.all_val_losses,
        }, path)
        print(f"checkpoint saved: {path}")


    def load_checkpoint(self, path):
        """resume training from checkpoint"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.fp16 and checkpoint['amp_grad_scaler'] is not None:
            self.amp_grad_scaler.load_state_dict(checkpoint['amp_grad_scaler'])
        self.epoch          = checkpoint['epoch']
        self.all_tr_losses  = checkpoint['all_tr_losses']
        self.all_val_losses = checkpoint['all_val_losses']
        print(f"resumed from epoch {self.epoch}")