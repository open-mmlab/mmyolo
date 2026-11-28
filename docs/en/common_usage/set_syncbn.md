# Enabling and disabling SyncBatchNorm

In distributed training, set the top-level `sync_bn` field in your config to `"torch"` to convert BatchNorm layers to PyTorch SyncBatchNorm:

```python
sync_bn = "torch"
```

Set `sync_bn = None` to disable this conversion, including when a base config enables it. If the model configuration explicitly uses `norm_cfg=dict(type="SyncBN")`, change those layers to `type="BN"` to use regular BatchNorm.

For non-distributed training, the standard MMEngine runner converts SyncBatchNorm back to regular BatchNorm.
