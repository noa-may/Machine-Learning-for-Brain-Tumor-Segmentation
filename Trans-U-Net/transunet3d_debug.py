import torch
from transunet3d_model import TransUNet #importing the class
from hungarian3d import HungarianMatcher3D,compute_loss_hungarian

# ------- 1. Instantiate the model --------------------------------------------------------------------------------------------------------------------------------------------------------------------------

#For Transformer make sure the patch size = the D,W,H of the dummy values in torch.randn

#Using Transformer Encoder,Decoder (Max PPB+)--------

#deepsupervision --- controls whether CNN decoder produces multi-scale outputs

input_channels,base_num_features, num_classes, num_pool = 1, 32, 10, 5
d,h,w = 224,224,192

model = TransUNet(input_channels,base_num_features, num_classes, num_pool,
                  patch_size=[d, h, w],
                  is_max_bottleneck_transformer=True,
                  vit_depth=5,
                  mw= 1.0,
                  is_max=True,
                  is_max_cls=True,
                  is_max_ds=True,
                  is_max_hungarian=True,
                  deep_supervision=False)


#Standard CNN
#TransUnet(input_channels, base_num_features, num_classes, num_pool)
#model = TransUNet(1,32,10,5)
#---------------------------------------------------------------------------------------------------------------------------------------------------


model.eval()

print(f"is_max:     {model.is_max}")
print(f"is_max_cls: {model.is_max_cls}")
print(f"is_max_ds:  {model.is_max_ds}")
print(f"is_max_ms:  {model.is_max_ms}")
print(f"mw:         {model.mw}")


print("\n")
#print(model.predictor)
#print(model.hungarian_matcher)



#----- 2. Set up hooks --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

run = True
if run:
    captured = {}

    def make_hook(name):
        def hook(module, input, output):
            if isinstance(output, dict):
                 captured[name+ '_masks'] = output['pred_masks'].detach()
                 captured[name+ '_logits'] = output['pred_logits'].detach()

            elif isinstance(output, tuple):
                 captured[name] = output[0].detach()
            else:
                 captured[name] = output.detach()
        return hook

    #------- CNN -------------------------------------------------------------------------------------------------------------
    #Encoder blocks when downscaling
    #print("Encoder portion-------------\n")
    model.conv_blocks_context[0].blocks[0].register_forward_hook(make_hook('Encoder  stage 1'))
    model.conv_blocks_context[1].blocks[0].register_forward_hook(make_hook('Encoder  stage 2'))
    model.conv_blocks_context[2].blocks[0].register_forward_hook(make_hook('Encoder  stage 3'))
    model.conv_blocks_context[3].blocks[0].register_forward_hook(make_hook('Encoder  stage 4'))
    model.conv_blocks_context[4].blocks[0].register_forward_hook(make_hook('Encoder  stage 5'))

    #Decoder blocks when upscaling
    #print("Decoder portion-------------\n")
    model.conv_blocks_localization[0][0].blocks[0].register_forward_hook(make_hook('Decoder stage 1'))
    model.conv_blocks_localization[1][0].blocks[0].register_forward_hook(make_hook('Decoder stage 2'))
    model.conv_blocks_localization[2][0].blocks[0].register_forward_hook(make_hook('Decoder stage 3'))
    model.conv_blocks_localization[3][0].blocks[0].register_forward_hook(make_hook('Decoder stage 4'))
    model.conv_blocks_localization[4][0].blocks[0].register_forward_hook(make_hook('Decoder stage 5'))
    #------------------------------------------------------------------------------------------------------------------------


    #--Transformer-----------------------------------------------------------------------------------------------------------
    #1. Patch embedding
    #model.transformer.embeddings.register_forward_hook(make_hook('vit_path_embed'))

    #2. Attention Layer weights - therefore we can tell if the weights are changing
    for i in range(len(model.transformer.encoder.layer)):
         model.transformer.encoder.layer[i].attn. softmax.register_forward_hook(make_hook(f"vit_attn_layer_{i}"))
    #3. Full encoder output
    #$model.transformer.encoder.register_forward_hook(make_hook('vit_encoder_output'))

    #Transoformer decoder output
    model.predictor.register_forward_hook(make_hook('transformer_decoder_output'))

    #3. Full Transformer output
    #model.transformer.register_forward_hook(make_hook('vit_full_output'))

    #Masked decoder predictions - model doesnt support intermediate predictions will add if necessary
    #for i in range(len(model.predictor))


    # ------------------------------------------------------------------------------------------------------------------------


    # ---3. Run a forward pass ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    #batch_size, channels, depth, height, width
    x = torch.randn(1, 1, d, h, w)
    with torch.no_grad():
        output = model(x)
        print(f"output type: {type(output)}")
        if isinstance(output, dict):
            print("→ branch 1: is_max_cls=True, is_max_ds=True, deep_supervision=False")
            print(f"  keys: {output.keys()}")
        elif isinstance(output, list):
            print("→ branch 1 with deep supervision ON")
            print(f"  output[0] keys: {output[0].keys()}")
        elif isinstance(output, tuple):
            print("→ branch 2: masks only, no class logits")

    #Testing to make sure Hungarian works for loss functions------------------------------------------------------------------
    #Display masks and logits for output from Transformer decoder for loss functions
    #print(output['pred_masks'].shape)  #tells you B, N_q, D, H, W
    #print(output['pred_logits'].shape) #tells you B, N_q, num_classes

    B, N_q, D, H, W = output['pred_masks'].shape
    num_classes = output['pred_logits'].shape[-1]

    #From our scans we have to have ground truth labels, and ground truth masks
    targets = [{
         'labels': torch.randint(0, num_classes, (N_q,)),
         'masks': torch.randint(0,2, (N_q, D, H, W)).float(),
    }]

    matcher = HungarianMatcher3D(cost_class=2.0, cost_mask=5.0,cost_dice=5.0)
    matcher.eval()

    with torch.no_grad():
         indicies = matcher(output, targets)

    #THIS IS DONE LATER DOWN FOR VISUAL ORDER
    # print("\n------Hungarian Matcher output-------")
    # row_ind, col_ind = indicies[0]
    # print(f"\nMatched {len(row_ind)} pairs:")
    # for q, gt in zip(row_ind.tolist(), col_ind.tolist()):
    #     print(f"  query {q} → gt organ {gt}")

    # ------------------------------------------------------------------------------------------------------------------------

    # -- 4. Inspect -------------
    print(f"\nWe have {len(model.conv_blocks_context)} convolutional kernels (conv_kernel_size)\n")
    print("----------Checking downsampling dimensional changes----------------------------------------------------\n")
    print("        batchsize,channel,Depth,heigh,width\n")

    items_per_block = 5
    i = 0
    for name, tensor in captured.items():
            if i == items_per_block or i == items_per_block * 2 or i == items_per_block * 3:
                print("\n")
            print(f"{name}: {tensor.shape}  "
                f"min={tensor.min():.3f}  "
                f"max={tensor.max():.3f}  "
                f"nan={tensor.isnan().any()}")
            i += 1


    print("\n")
    print("----------Checking weights being refined within each block----------------------------------------------------")
    print("        Output,input,[FILTER SIZE]")
    print("\nEncoder\n")
    print(model.conv_blocks_context[0].blocks[0].conv.weight.shape)
    print(model.conv_blocks_context[0].blocks[1].conv.weight.shape)
    # print(model.conv_blocks_context[1].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_context[1].blocks[1].conv.weight.shape)
    # print(model.conv_blocks_context[2].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_context[2].blocks[1].conv.weight.shape)
    # print(model.conv_blocks_context[3].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_context[3].blocks[1].conv.weight.shape)
    print("\nDecoder\n")
    print(model.conv_blocks_localization[0][0].blocks[0].conv.weight.shape)
    print(model.conv_blocks_localization[0][1].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_localization[1][0].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_localization[1][1].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_localization[2][0].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_localization[2][1].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_localization[3][0].blocks[0].conv.weight.shape)
    # print(model.conv_blocks_localization[3][1].blocks[0].conv.weight.shape)

    #printed here for visual
    print("\n------Hungarian Matcher output-------")
    row_ind, col_ind = indicies[0]
    print(f"\nMatched {len(row_ind)} pairs:")
    for q, gt in zip(row_ind.tolist(), col_ind.tolist()):
        print(f"  query {q} → gt organ {gt}")

    # basic sanity checks
    assert len(row_ind) == N_q, "wrong number of matched pairs"
    assert len(set(row_ind.tolist())) == N_q, "duplicate query indices"
    assert len(set(col_ind.tolist())) == N_q, "duplicate gt indices"
    print("\nSanity checks passed")


    #Testing Hungarian and calling loss functions

    # need B=2 for BatchNorm in train mode
    # rebuild input and targets with batch size 2
    x_train = torch.randn(2, 1, d, h, w).float()

    targets_train = [
        {
            'labels': torch.randint(0, num_classes, (N_q,)),
            'masks':  torch.randint(0, 2, (N_q, D, H, W)).float(),
        }
        for _ in range(2)   # one dict per scan in batch
    ]

    # switch to train mode so computation graph gets built
    model.train()
    predictions_train = model(x_train)

    # compute loss using Beckschen's function
    loss = compute_loss_hungarian(
        outputs=predictions_train,
        targets=targets_train,
        idx=0,
        matcher=matcher,
        num_classes=num_classes,
        cost_weight=[2, 5, 5],
    )

    print(f"\n── Loss ────────────────────────────────")
    print(f"total loss: {loss.item():.4f}")

    # ── 9. Backward pass ────────────────────────────────────────────
    loss.backward()
    print("backward pass complete ✓")

    # verify gradients flowed through the model
    print("\n── Gradient check (first 3 params with grad) ──")
    count = 0
    for name, param in model.named_parameters():
        if param.grad is not None and count < 3:
            print(f"  {name}: grad norm={param.grad.norm():.4f}")
            count += 1

    print("\n── Segmentation output inspection ──────────────")

    pred_masks  = output['pred_masks']         # (B, N_q, D, H, W)
    pred_logits = output['pred_logits']        # (B, N_q, num_classes)

    print(f"pred_masks  shape: {pred_masks.shape}")
    print(f"pred_logits shape: {pred_logits.shape}")
    print(f"pred_masks  range: {pred_masks.min():.3f} to {pred_masks.max():.3f}")
    print(f"pred_masks  nan:   {pred_masks.isnan().any()}")

    # convert logits to probabilities
    mask_probs = pred_masks.sigmoid()
    print(f"mask_probs  range: {mask_probs.min():.3f} to {mask_probs.max():.3f}")

    # which query fires strongest at each voxel
    query_per_voxel = mask_probs.argmax(dim=1)    # (B, D, H, W)
    print(f"\nquery_per_voxel shape: {query_per_voxel.shape}")
    print(f"unique queries firing:  {query_per_voxel.unique().tolist()}")

    # what class each query predicts
    class_per_query = pred_logits.argmax(dim=-1)  # (B, N_q)
    print(f"class per query:        {class_per_query[0].tolist()}")

    # final label map
    B_out = pred_masks.shape[0]
    final_seg = class_per_query[
        torch.arange(B_out).view(B_out,1,1,1).expand_as(query_per_voxel),
        query_per_voxel
    ]                                             # (B, D, H, W)
    print(f"\nfinal_seg shape:   {final_seg.shape}")
    print(f"unique classes:    {final_seg.unique().tolist()}")
    print(f"\nclass distribution:")
    for c in final_seg.unique().tolist():
        count = (final_seg == c).sum().item()
        pct   = count / final_seg.numel() * 100
        print(f"  class {c}: {count:6d} voxels ({pct:.1f}%)")

    print("\nFull pipeline verified:")
    print("  ✓ CNN encoder")
    print("  ✓ Transformer encoder")
    print("  ✓ CNN decoder")
    print("  ✓ Transformer decoder")
    print("  ✓ Hungarian matcher")
    print("  ✓ Loss computation")
    print("  ✓ Backward pass")