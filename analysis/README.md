# 阶段 A—E 分析脚本

推荐直接运行完整工作流：

```bat
call .venv\Scripts\activate.bat
python analysis\run_all.py
```

也可以按顺序运行：

```bat
python analysis\01_prepare_analysis_data.py
python analysis\02_data_quality_and_eda.py
python analysis\03_price_models.py
python analysis\04_visibility_models.py
```

其中：

- `01` 完成分析口径、样本边界和派生字段；
- `02` 完成质量诊断、描述统计、非参数检验和首批 9 张图；
- `03` 完成展示价格模型；
- `04` 重新估计完整的价格与可见性模型，并生成五项研究问题结论。

完整运行后可执行机器验收：

```bat
python analysis\05_validate_outputs.py
```

只有在人工逐图查看 9 张图之后，才可使用
`--confirm-visual-qa` 将本轮视觉验收写入图表目录。

所有机器可读结果写入 `data/analysis/`，首批 9 张图及阶段 D 新增的
3 张稳健性图写入
`data/analysis/figures/`。配置、图表去留意见和模型口径集中在
`config/analysis.json`。

阶段 D、E 推荐一键执行：

```bat
python analysis\run_stage_de.py
```

也可以分别运行：

```bat
python analysis\06_validate_results.py
python analysis\07_export_web_data.py
```

阶段 D 输出 12 项敏感性检查、验证后结论、证据矩阵和最终 12 张图；
其中 10 张进入前端核心或方法候选。阶段 E 输出 `data/web/` 下
10 个严格 JSON 文件，但不创建网页。
