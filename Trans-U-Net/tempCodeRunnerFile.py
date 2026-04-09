pred_masks  = output['pred_masks']         # (B, N_q, D, H, W)
    # pred_logits = output['pred_logits']        # (B, N_q, num_classes)

    # print(f"pred_masks  shape: {pred_masks.shape}")
    # print(f"pred_logits shape: {pred_logits.shape}")
    # print(f"pred_masks  range: {pred_masks.min():.3f} to {pred_masks.max():.3f}")
    # print(f"pred_masks  nan:   {pred_masks.isnan().any()}")

    # # convert logits to probabilities
    # mask_probs = pred_masks.sigmoid()
    # print(f"mask_probs  range: {mask_probs.min():.3f} to {mask_probs.max():.3f}")

    # # which query fires strongest at each voxel
    # query_per_voxel = mask_probs.argmax(dim=1)    # (B, D, H, W)
    # print(f"\nquery_per_voxel shape: {query_per_voxel.shape}")
    # print(f"unique queries firing:  {query_per_voxel.unique().tolist()}")

    # # what class each query predicts
    # class_per_query = pred_logits.argmax(dim=-1)  # (B, N_q)
    # print(f"class per query:        {class_per_query[0].tolist()}")

    # # final label map
    # B_out = pred_masks.shape[0]
    # final_seg = class_per_query[
    #     torch.arange(B_out).view(B_out,1,1,1).expand_as(query_per_voxel),
    #     query_per_voxel
    # ]                                             # (B, D, H, W)
    # print(f"\nfinal_seg shape:   {final_seg.shape}")
    # print(f"unique classes:    {final_seg.unique().tolist()}")
    # print(f"\nclass distribution:")
    # for c in final_seg.unique().tolist():
    #     count = (final_seg == c).sum().item()
    #     pct   = count / final_seg.numel() * 100
    #     print(f"  class {c}: {count:6d} voxels ({pct:.1f}%)")