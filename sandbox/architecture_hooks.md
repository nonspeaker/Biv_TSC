# 插件化钩子系统设计存档

当前实现先保留轻量注册表：

- aeon 传统算法注册在 `src/biv_tsc/models/aeon/registry.py`
- CLI 通过 `--classifier` 选择算法 tag
- 算法参数通过 `--classifier-params` 传入 JSON

后续如果需要训练前后钩子，可以在 `biv_tsc.models.aeon` 下扩展：

- `before_fit`
- `after_fit`
- `after_predict`
- `export_artifacts`
