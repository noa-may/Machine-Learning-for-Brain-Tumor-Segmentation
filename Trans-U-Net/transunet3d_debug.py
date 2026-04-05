import torch
from transunet3d_model import TransUNet #importing the class

# ------- 1. Instantiate the model ----------

#For Transformer make sure the patch size = the D,W,H of the dummy values in torch.randn
model = TransUNet(1,32,10,5,
                  patch_size=[32, 64, 64],
                  is_max_bottleneck_transformer=True,
                  vit_depth=5,
                  mw= 1.0,
                  is_max=True,
                  is_max_cls=True,
                  is_max_ds=True)

#TransUnet(input_channels, base_num_features, num_classes, num_pool)
#model = TransUNet(1,32,10,5)

model.eval()

#print(len(model.conv_blocks_context[0].blocks)) 2
#print(model.conv_blocks_context[0].blocks[1].conv.weight.shape)
# print(type(model.conv_blocks_context[0]))
# print(type(model.conv_blocks_localization[0][0].blocks[0]))
# print(model.conv_blocks_localization[0][0].blocks[0].conv.weight.shape)

#print(model.transformer)
print("\n")
#----- 2. Set up hooks -------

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
   

    #Transformer
    #1. Patch embedding
    #model.transformer.embeddings.register_forward_hook(make_hook('vit_path_embed'))

    #2. Attention Layer weights - therefore we can tell if the weights are changing
    for i in range(len(model.transformer.encoder.layer)):
         model.transformer.encoder.layer[i].attn. softmax.register_forward_hook(make_hook(f"vit_attn_layer_{i}"))
    #3. Full encoder output
    #$model.transformer.encoder.register_forward_hook(make_hook('vit_encoder_output'))
    model.predictor.register_forward_hook(make_hook('transformer_decoder_output'))
    #3. Full Transformer output
    #model.transformer.register_forward_hook(make_hook('vit_full_output'))


    # ---3. Run a forward pass -------
    #batch_size, channels, depth, height, width 
    x = torch.randn(1, 1, 32, 64, 64)
    with torch.no_grad():
        output = model(x)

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


