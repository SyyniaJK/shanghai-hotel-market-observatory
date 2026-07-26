# 上海景区周边酒店展示价格、搜索可见性与区位条件研究

本项目使用高德 Web 服务确定 6 个上海景点，使用飞猪 AI 官方 Node CLI 搜索附近酒店，构建“景区—入住日期—酒店”横截面观测；随后用酒店名称和地址重新匹配高德酒店 POI，在统一的 GCJ-02 坐标中补充交通、商圈与周边环境变量。

## 研究设计

- 6 个景区：上海迪士尼度假区、外滩—南京东路、豫园—城隍庙、朱家角古镇、上海海昌海洋公园、上海欢乐谷；
- 42 个入住日期，覆盖近期普通日、普通对照日、节前、2026 年中秋、双节衔接工作日和国庆；
- 每个完整采集块固定包含 `6 × 42 = 252` 个查询场景；
- 正式样本已完成距离升序和评分降序两个完整查询块；
- 每完成一整块才清洗并判断：跨排序去重后有展示价格的正式观测达到 1500 条就停止；
- 当前基线为 3611 条有价正式观测、99 家酒店、6 个景点和 42 个入住日期；
- 两个已完成块使用相同的 252 个研究场景，但当前酒店集合不重叠，因此没有跨排序正式重复。

同一家酒店出现在不同景区或不同入住日期时继续保留；同一景区、日期、酒店跨排序重复出现时只生成一条正式观测。跨排序重复不会被当作新增样本。

`display_price`统一解释为`flyai_search_display_price`。酒店未出现只表示未进入该查询策略的本次 Top 10，不能解释为售罄；展示价也不是结算价或最终支付价。本项目不研究房型、早餐、退改或库存。交通和区位变量只用于相关性分析，不作因果解释。

## Windows CMD 安装

需要 Python 3.11+ 和 Node.js 18+。打开“命令提示符（CMD）”：

```bat
cd /d "D:\OneDrive\X-File\U\U2S3\JK\shanghai_hotel_project"
node --version
npm.cmd --version

py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[dev]"
npm.cmd install
```

`package.json`将`@fly-ai/flyai-cli`精确固定为 1.0.16。项目只调用`node_modules`中的本地 CLI，不依赖全局安装。CMD 不会触发 PowerShell 的`npm.ps1 cannot be loaded`问题；即使身处 PowerShell，也可用`npm.cmd`。

在项目`.env`中确认：

```dotenv
AMAP_KEY=你的高德Web服务Key
FLYAI_API_KEY=你的飞猪AIKey
```

不需要淘宝 AppKey、AppSecret 或 Session。密钥只通过环境变量传入，不进入命令参数、日志或 Git。

## 正式启动

先做一次测试：

```bat
call .venv\Scripts\activate.bat
hotel-data status
hotel-data test-amap
hotel-data test-flyai
```

`test-flyai`只查询一个景区和一个日期，不修改正式 CSV。确认输出中`ready_for_bulk_collection`为`true`后，关闭 Windows 自动睡眠、接通电源，并执行：

```bat
scripts\run_overnight.cmd
```

脚本默认研究标签为`cross_section_2026_summer`，直接调用虚拟环境 Python，无需激活环境。也可以指定自定义标签：

```bat
scripts\run_overnight.cmd cross_section_2026_summer
```

夜间脚本自动完成：

1. 检查 Node、本地飞猪 CLI 和密钥；
2. 首次运行将旧的 5 景区快照数据移入`data\archive\legacy_snapshot_1_20260726`；
3. 必要时重新采集 6 个景点；
4. 创建或恢复不可混采的研究清单；
5. 逐块采集、保存原始 JSON、清洗并跨排序去重；
6. 达到 1500 条后停止，或完成全部九块；
7. 重建 SQLite 并生成 JSON、Markdown 质量报告。

也可在已激活虚拟环境的 CMD 中分步执行：

```bat
hotel-data collect-study --study-label cross_section_2026_summer
hotel-data clean
hotel-data load-db
hotel-data quality-report
hotel-data build-analysis
hotel-data research-analysis
```

旧命令`collect-prices --snapshot-label ...`和两快照间隔逻辑已经移除。

## 阶段 A、B、C 研究分析

在清洗和高德增强完成后，执行：

```bat
hotel-data research-analysis
```

也可以运行 `python analysis\run_all.py`，或依次运行 `analysis\`
下的四个编号脚本。工作流完成五项最终研究问题：

1. 不同景区周边酒店展示价格是否存在差异；
2. 节假日、周末和预订提前期如何关联展示价格；
3. 酒店星级、高德评分、类型和商圈如何关联价格；
4. 景区距离、地铁可达性和周边环境如何关联价格与搜索可见性；
5. 两个查询排序块的结果结构有何差异。

本阶段固定生成首批 9 张诊断图，而不是机械制作完整分析清单。
`data\analysis\chart_catalog.csv`记录每张图进入后续前端的建议：
核心叙事图优先保留，关系图必须结合模型稳定性和选择偏差再决定。
当前阶段不生成网页或交互式前端。

## 阶段 D、E：结果验证与前端数据导出

完成阶段 A—C 后执行：

```bat
hotel-data complete-stage-de
```

也可以分别执行：

```bat
hotel-data validate-results
hotel-data export-web-data
```

阶段 D 完成指南要求的 12 项敏感性检查，将最终图扩展到 12 张，并筛选
10 张前端核心/方法候选。阶段 E 在 `data\web\` 下生成 10 个严格 JSON
数据文件和元数据清单；JSON 不包含 `NaN` 或 `Infinity`，日期、金额、
距离、坐标和比率单位均已固定。本阶段仍不创建网页。

阶段 D 验证发现，高德评分的价格系数存在查询块异质性，因此已从最终
摘要结论中删除“评分稳定正相关”的表述。前端和课程报告应读取
`validated_research_findings.json`，而不是直接复用阶段 C 的探索性表述。

## 高德酒店与区位增强

高德增强与飞猪采集使用独立断点，不会修改研究采集清单。推荐先小批量验证，再继续完整运行：

```bat
hotel-data enrich-hotels-amap --limit 5 --review-only
hotel-data enrich-hotels-amap --review-only
```

打开`data\interim\amap_hotel_match_review.csv`，对`medium`、`low`和地理编码回退项填写：

- `accept_1`、`accept_2`或`accept_3`：接受对应候选；
- `accept_geocode`：接受达到规定精度的地址地理编码；
- `reject`：确认无可靠匹配；
- `review_note`：记录判断依据。

需要长期保留或提交版本控制的人工决定可写入
`data\interim\amap_hotel_match_decisions.csv`；它会覆盖临时候选展示表中的同酒店决定。

完成复核后继续：

```bat
hotel-data enrich-hotels-amap
hotel-data enrich-accessibility
hotel-data clean
hotel-data load-db
hotel-data quality-report
```

第一条增强命令补充高德评分、商圈、酒店类型及酒店/餐饮/便利店周边计数；第二条命令补充最近地铁、1 公里地铁站数，并为每条正式观测计算酒店到对应景点的 GCJ-02 直线距离。命令均按`flyai_shid`保存断点，重跑会跳过已成功酒店；`--force`才会重新请求并消耗额外配额。

## 挂机、风控与续跑

- 正常请求间隔 5 秒，每 10 次请求主动暂停 20 秒；
- 服务端风控时先原子保存断点，再固定等待 600 秒并重试同一场景；
- 风控循环不设上限；鉴权失败、参数错误、额度耗尽或计划哈希变化会立即停止；
- 超时和普通进程错误由飞猪客户端最多进行 2 次指数退避重试；
- Ctrl+C、CMD 关闭或电脑重启后，重新执行同一命令和研究标签即可跳过已完成场景；
- 程序只会在完成整块 252 个场景后判断 1500 条门槛，不会在块中途停止。

所有入住日期必须晚于采集日。任一日期过期时，程序会在请求前终止，不会自动篡改研究日期。

## 输出

```text
data/raw/amap/                          高德原始响应
data/raw/flyai/                         飞猪AI正式原始响应
data/interim/study_runs/<label>.json    原子断点、计划哈希与采集块状态
data/interim/search_exposures_raw.csv   已完成整块的原始曝光汇总
data/interim/enrichment_runs/amap_hotel_enrichment.json
                                        独立高德增强断点
data/interim/amap_hotel_enrichment.csv  一酒店一行的高德增强主数据
data/interim/amap_hotel_match_review.csv
                                        候选匹配与人工复核表
data/interim/amap_hotel_match_decisions.csv
                                        稳定保存的人工复核决定
data/processed/attractions.csv          6个景点
data/processed/hotels.csv               飞猪实体与高德酒店/交通/周边字段
data/processed/search_exposures.csv     各查询块原始搜索曝光
data/processed/search_observations.csv  正式观测、提前期、周末与景点距离
data/processed/attraction_date_summary.csv
data/processed/query_blocks.csv
data/processed/hotel_price_summary.csv
                                        酒店价格波动分析视图
data/processed/hotel_attraction_visibility_summary.csv
                                        分查询块的酒店—景点可见性视图
data/logs/overnight_*.log               每次夜间运行的独立日志
data/logs/data_quality_report.*         验收报告
data/shanghai_hotel_prices.sqlite       7张研究表
```

完整字段见[数据字典](docs/数据字典.md)，密钥和 API 设置见[API 从零入门教程](docs/API从零入门教程.md)，课程要求映射见[课程要求对应表](docs/课程要求对应表.md)。

## 离线验证

```bat
call .venv\Scripts\activate.bat
python -m pytest
python -m compileall -q src tests
hotel-data status
```

正式样本验收要求：6 个景区、42 个唯一未来入住日期、所有已启动采集块均完整完成 252 个场景、有价正式观测不少于 1500、重复数为 0、关键字段完整率不少于 95%。高德增强另行披露酒店匹配覆盖率、置信度、评分/商圈非空率、跨城市酒店、人工复核数和周边搜索截断数。
