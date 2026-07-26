# 上海景区附近酒店搜索展示价与搜索可见性横截面研究

本项目使用高德 Web 服务确定 6 个上海景点，使用飞猪 AI 官方 Node CLI 搜索附近酒店，构建“景区—入住日期—酒店”横截面观测。研究对象是搜索展示价和 Top 10 搜索可见性，不再比较两次快照的时间变化。

## 研究设计

- 6 个景区：上海迪士尼度假区、外滩—南京东路、豫园—城隍庙、朱家角古镇、上海海昌海洋公园、上海欢乐谷；
- 42 个入住日期，覆盖近期普通日、普通对照日、节前、2026 年中秋、双节衔接工作日和国庆；
- 每个完整采集块固定包含 `6 × 42 = 252` 个查询场景；
- 查询块按距离、评分、低价、高价、综合排序及 1—5 星级分层依次执行；
- 每完成一整块才清洗并判断：跨排序去重后有展示价格的正式观测达到 1500 条就停止；
- 九块全部完成仍不足 1500 条时保留全部成果，报告标记为 `needs_attention` 并返回非零状态。

同一家酒店出现在不同景区或不同入住日期时继续保留；同一景区、日期、酒店跨排序重复出现时只生成一条正式观测。跨排序重复不会被当作新增样本。

`display_price`统一解释为`flyai_search_display_price`。酒店未出现只表示未进入该查询策略的本次 Top 10，不能解释为售罄；展示价也不是结算价或最终支付价。本项目不研究房型、早餐、退改、库存或交通便利度。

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
```

旧命令`collect-prices --snapshot-label ...`和两快照间隔逻辑已经移除。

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
data/processed/attractions.csv          6个景点
data/processed/hotels.csv               以flyai_shid建立的酒店实体
data/processed/search_exposures.csv     各查询块原始搜索曝光
data/processed/search_observations.csv  跨排序去重后的正式观测
data/processed/attraction_date_summary.csv
data/processed/query_blocks.csv
data/logs/overnight_*.log               每次夜间运行的独立日志
data/logs/data_quality_report.*         验收报告
data/shanghai_hotel_prices.sqlite       7张研究表
```

首次正式运行前，现有 578 条旧数据仍保持原位；只有启动`collect-study`或`run-overnight`时才会归档，而且不会删除或参与新研究。`.env`不会移动。

完整字段见[数据字典](docs/数据字典.md)，密钥和 API 设置见[API 从零入门教程](docs/API从零入门教程.md)，课程要求映射见[课程要求对应表](docs/课程要求对应表.md)。

## 离线验证

```bat
call .venv\Scripts\activate.bat
python -m pytest
python -m compileall -q src tests
hotel-data status
```

正式验收要求：6 个景区、42 个唯一未来入住日期、所有已启动采集块均完整完成 252 个场景、跨排序去重后有价观测不少于 1500、正式重复数为 0、关键字段完整率不少于 95%。
