# 开启和关闭 SyncBatchNorm

分布式训练时，在配置文件的顶层设置 `sync_bn = "torch"`，将 BatchNorm 层转换为 PyTorch SyncBatchNorm：

```python
sync_bn = "torch"
```

设置 `sync_bn = None` 可关闭这一转换，也可覆盖基础配置中的设置。如果模型配置显式使用了 `norm_cfg=dict(type="SyncBN")`，请将对应层的 `type` 改为 `"BN"`，以使用普通 BatchNorm。

非分布式训练时，MMEngine 的标准 Runner 会将 SyncBatchNorm 转换回普通 BatchNorm。
