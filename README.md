# 上海景区附近酒店搜索展示价与搜索可见性变化

本项目使用高德 Web 服务获取 5 个上海景点，使用飞猪 AI 官方 Node CLI 搜索景点附近酒店，研究两次快照之间的 Top 10 搜索可见性、名次和搜索展示价变化。

## 研究口径

- 5 个景区：上海迪士尼度假区、外滩—南京东路、豫园—城隍庙、朱家角古镇、上海海昌海洋公园；
- 24 个入住日期；
- 2 次快照，间隔必须为 22—26 小时；
- 每个“景区 × 入住日期”查询最多返回 10 家；
- 最大观测数：`5 × 24 × 2 × 10 = 2400`。

同一家酒店出现在不同景区搜索中时，保留为不同搜索场景。某家酒店没有出现在第二次结果中，只能说明它未进入该场景的 Top 10，不能解释为售罄。`display_price`统一属于`flyai_search_display_price`，不是结算价或最终支付价。

项目不再使用淘宝开放平台 AppKey、酒店目录匹配、房型、早餐、退改、库存或价格计划数据。

## 安装（Windows CMD）

需要 Python 3.11+ 和 Node.js 18+。推荐打开“命令提示符（CMD）”，执行：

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

CMD 不受 PowerShell 的`npm.ps1 cannot be loaded`执行策略限制，因此无需运行`Set-ExecutionPolicy`。已创建虚拟环境时，只需执行`call .venv\Scripts\activate.bat`，不必重复创建。

`package.json`把`@fly-ai/flyai-cli`精确固定为`1.0.16`。Python 只调用项目内`node_modules`中的 CLI，不使用全局`flyai`。

项目已有`.env`时不要覆盖，只需确认包含：

```dotenv
AMAP_KEY=你的高德Web服务Key
FLYAI_API_KEY=你的飞猪AIKey
```

密钥只通过环境变量传入，不进入命令参数、日志或 Git。

## 执行顺序

先完成冒烟测试：

```bat
hotel-data status
hotel-data test-amap
hotel-data collect-attractions
hotel-data test-flyai
```

`test-flyai`仅查询第一个景区和第一个未来入住日期，验证 Key、项目本地 Node CLI、JSON 结构和展示价格字段；原始响应进入`data/raw/smoke_test/flyai`，不会修改正式 CSV。只有`ready_for_bulk_collection=true`时才开始正式采集。

第一次快照：

```bat
hotel-data collect-prices --snapshot-label snapshot_1
```

22—26 小时后执行第二次快照和后续处理：

```bat
hotel-data collect-prices --snapshot-label snapshot_2
hotel-data clean
hotel-data load-db
hotel-data quality-report
```

以上`hotel-data`命令可直接在已激活虚拟环境的 CMD 中运行，是推荐方式。

仓库中的一键脚本是 PowerShell 脚本；如需在 CMD 中调用，可执行：

```bat
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_daily_snapshot.ps1" -SnapshotLabel snapshot_1
REM 22—26小时后，同时执行清洗、入库和质量报告
powershell -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_daily_snapshot.ps1" -SnapshotLabel snapshot_2 -Finalize
```

脚本不会自行等待 24 小时。

## 中断续跑

每完成一个“景区 × 入住日”查询，程序就会：

1. 保存飞猪 AI 原始 JSON；
2. 原子更新`data/interim/flyai_runs/<snapshot_label>.json`；
3. 中断后用相同标签跳过已完成场景；
4. 全部 120 个场景完成后，才原子写入`search_observations_raw.csv`。

同一标签正式写入后再次执行不会重复请求。所有配置入住日期必须晚于采集日；过期时程序会在发出请求前终止，不会自动改日期。

正式采集默认每次请求后间隔 6 秒，每完成 10 次请求主动冷却 60 秒。若服务端返回 HTTP 403 风控，程序不会继续自动重试，而会保留断点并进入 30 分钟冷却；冷却结束后使用相同标签即可续跑。

## 输出

```text
data/raw/amap/                         高德原始响应
data/raw/flyai/                        正式飞猪AI原始响应
data/interim/flyai_runs/               可恢复快照清单
data/interim/search_observations_raw.csv
data/processed/attractions.csv         景点
data/processed/hotels.csv              以flyai_shid建立的酒店实体
data/processed/search_observations.csv 清洗后搜索观测
data/processed/search_changes.csv      Top 10、名次及展示价变化
data/processed/attraction_date_summary.csv
data/logs/data_quality_report.*        验收报告
data/shanghai_hotel_prices.sqlite      6张研究表
```

完整字段见[数据字典](docs/数据字典.md)，API 设置见[API 从零入门教程](docs/API从零入门教程.md)，课程要求映射见[课程要求对应表](docs/课程要求对应表.md)。

## 离线验证

```bat
python -m pytest
hotel-data status
```

正式验收要求两个快照各完成 120 个场景、总搜索观测至少 1000、带展示价格观测至少 1000、关键字段完整率至少 95%、正式表重复数为 0。带展示价格观测不足 1000 时质量报告状态为`needs_attention`。
