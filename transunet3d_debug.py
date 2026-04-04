import torch
from transunet3d_model import TransUNet #importing the class

# ------- 1. Instantiate the model ----------
#input_channels, base_num_features, num_classes, num_pool
model = TransUNet(1,32,9,4)
model.eval()

#print(len(model.conv_blocks_context[0].blocks)) 2
#print(model.conv_blocks_context[0].blocks[1].conv.weight.shape)
print(type(model.conv_blocks_context[0]))
print(type(model.conv_blocks_localization[0][0].blocks[0]))
print(model.conv_blocks_localization[0][0].blocks[0].conv.weight.shape)
print("\n")
#----- 2. Set up hooks -------

run = True
if run:
    captured = {}

    def make_hook(name):
        def hook(module, input, output):
            captured[name] = output.detach()
        return hook

    #Encoder blocks when downscaling
    #print("Encoder portion-------------\n")
    model.conv_blocks_context[0].blocks[0].register_forward_hook(make_hook('Encoder  stage 1'))
    model.conv_blocks_context[1].blocks[0].register_forward_hook(make_hook('Encoder  stage 2'))
    model.conv_blocks_context[2].blocks[0].register_forward_hook(make_hook('Encoder  stage 3'))
    model.conv_blocks_context[3].blocks[0].register_forward_hook(make_hook('Encoder  stage 4'))

    #Decoder blocks when upscaling
    #print("Decoder portion-------------\n")
    model.conv_blocks_localization[0][0].blocks[0].register_forward_hook(make_hook('Decoder stage 1'))
    model.conv_blocks_localization[1][0].blocks[0].register_forward_hook(make_hook('Decoder stage 2'))
    model.conv_blocks_localization[2][0].blocks[0].register_forward_hook(make_hook('Decoder stage 3'))
    model.conv_blocks_localization[3][0].blocks[0].register_forward_hook(make_hook('Decoder stage 4'))
   

    # ---3. Run a forward pass -------
    #input_channels, base_num_features, num_classes, num_pool    
    x = torch.randn(1, 1, 32, 224, 192)
    with torch.no_grad():
        output = model(x)

    # -- 4. Inspect -------------
    print(f"\nWe have {len(model.conv_blocks_context)} convolutional kernels (conv_kernel_size)\n")
    print("----------Checking downsampling dimensional changes----------------------------------------------------\n")
    print("        batchsize,channel,Depth,heigh,width\n")
    i = 0
    for name, tensor in captured.items():
            if i == 4:
                 print("\n")
            print(f"{name}: {tensor.shape}  "
                f"min={tensor.min():.3f}  "
                f"max={tensor.max():.3f}  "
                f"nan={tensor.isnan().any()}")
            i +=1
    
    print("\n")
    print("----------Checking weights being refined within each block----------------------------------------------------")
    print("        Output,input,[FILTER SIZE]")
    print("\nEncoder\n")
    print(model.conv_blocks_context[0].blocks[0].conv.weight.shape)
    print(model.conv_blocks_context[0].blocks[1].conv.weight.shape)
    print(model.conv_blocks_context[1].blocks[0].conv.weight.shape)
    print(model.conv_blocks_context[1].blocks[1].conv.weight.shape)
    print(model.conv_blocks_context[2].blocks[0].conv.weight.shape)
    print(model.conv_blocks_context[2].blocks[1].conv.weight.shape)
    print(model.conv_blocks_context[3].blocks[0].conv.weight.shape)
    print(model.conv_blocks_context[3].blocks[1].conv.weight.shape)
    print("\nDecoder\n")
    print(model.conv_blocks_localization[0][0].blocks[0].conv.weight.shape)
    print(model.conv_blocks_localization[0][1].blocks[0].conv.weight.shape)
    print(model.conv_blocks_localization[1][0].blocks[0].conv.weight.shape)
    print(model.conv_blocks_localization[1][1].blocks[0].conv.weight.shape)
    print(model.conv_blocks_localization[2][0].blocks[0].conv.weight.shape)
    print(model.conv_blocks_localization[2][1].blocks[0].conv.weight.shape)
    print(model.conv_blocks_localization[3][0].blocks[0].conv.weight.shape)
    print(model.conv_blocks_localization[3][1].blocks[0].conv.weight.shape)
          
