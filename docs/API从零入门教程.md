# 高德与飞猪 AI API 从零入门教程

## 1. 本项目需要什么

只需要两项凭证：

| 服务 | 用途 | 环境变量 |
|---|---|---|
| 高德 Web 服务 API | 景点、酒店匹配、地理编码、地铁与周边 POI | `AMAP_KEY` |
| 飞猪 AI 开放平台 | 搜索景点附近酒店及展示价格 | `FLYAI_API_KEY` |

不需要淘宝开放平台的 AppKey、AppSecret 或 Session。飞猪 AI Key 不能替代高德 Key：酒店曝光与价格来自飞猪 AI；酒店的统一空间坐标、评分、商圈、地铁和周边 POI 来自高德。

## 2. 安装运行环境（Windows CMD）

安装 Python 3.11+ 和 Node.js 18+ 后，在 CMD 中执行：

```bat
cd /d "D:\OneDrive\X-File\U\U2S3\JK\shanghai_hotel_project"
node --version
npm.cmd --version
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
pip install -e ".[dev]"
npm.cmd install
```

如果 PowerShell 报`npm.ps1 cannot be loaded`，不是缺少 npm。改用 CMD，或在 PowerShell 中执行`npm.cmd`即可。

`npm.cmd install`安装项目锁定的`@fly-ai/flyai-cli@1.0.16`。Python 会调用：

```text
node_modules/@fly-ai/flyai-cli/dist/flyai-bundle.cjs
```

## 3. 配置密钥

在项目根目录创建或修改`.env`：

```dotenv
AMAP_KEY=替换为你的高德Web服务Key
FLYAI_API_KEY=替换为你的飞猪AIKey
```

安全规则：

- 不把 Key 写在 CMD 参数中；
- 不把 Key 写入源码、截图、报告或日志；
- `.env`已被`.gitignore`排除；
- 飞猪 Key 只通过子进程环境变量`FLYAI_API_KEY`传入；
- 调用异常文本会对 Key 脱敏。

## 4. 高德接口

本项目使用高德 Web 服务的文字搜索、周边搜索和地理编码能力。首先根据`config/project.json`中的名称查找以下景点：

1. 上海迪士尼度假区；
2. 外滩—南京东路；
3. 豫园—城隍庙；
4. 朱家角古镇；
5. 上海海昌海洋公园；
6. 上海欢乐谷。

执行：

```bat
hotel-data test-amap
hotel-data collect-attractions
```

景点数据写入`data/processed/attractions.csv`。酒店增强使用配置中的 POI 类型：

| 类别 | 类型码 | 半径 |
|---|---:|---:|
| 住宿 | `100000` | 1000 米 |
| 餐饮 | `050000` | 500 米 |
| 便利店 | `060200` | 500 米 |
| 地铁站/出入口 | `150500` | 最远 5000 米；1 公里内计数 |

类型码依据高德官方 POI 分类表配置在`config/project.json`，不会散落在分析脚本中。周边查询完整翻页，但同一请求参数最多只能取得接口允许的记录数；达到上限时保存`nearby_counts_truncated=true`。

## 5. 飞猪 AI 酒店搜索

项目使用官方`search-hotel`能力。参考：

- [飞猪 AI 快速开始](https://flyai.open.fliggy.com/docs/quickstart)
- [官方酒店搜索说明](https://github.com/alibaba-flyai/flyai-skill/blob/main/skills/flyai/references/search-hotel.md)
- [飞猪 AI FAQ](https://flyai.open.fliggy.com/docs/faq)

Python 包装器固定传入：

```text
search-hotel
--dest-name 上海
--poi-name <景点名称>
--hotel-types 酒店
--sort <排序>
--check-in-date <入住日期>
--check-out-date <次日>
[--hotel-stars <1,2或3或4或5>]
```

项目本地 CLI 1.0.16 支持：

- `distance_asc`
- `rate_desc`
- `price_asc`
- `price_desc`
- `no_rank`
- 可选`--hotel-stars`，接受逗号分隔的 1—5 星级。

每次最多返回 10 项。解析字段包括酒店 ID、名称、地址、品牌、星级、评分、坐标、详情链接、排名和搜索展示价格。响应内重复`flyai_shid`只保留名次最前项；缺少价格的酒店仍作为搜索曝光保留。

先运行单查询测试：

```bat
hotel-data test-flyai
```

它只使用第一个景点和第一个入住日期，不修改正式 CSV。只有输出`ready_for_bulk_collection: true`时才启动批量采集。

## 6. 42 个日期

`config/target_dates.csv`固定保存：

- 2026-08-04—08-17：14 个近期普通日期；
- 2026-09-10—09-19：10 个普通对照日期；
- 2026-09-20—09-24：5 个节前日期，9 月 20 日标记为调休工作日；
- 2026-09-25—09-27：3 个中秋法定假期；
- 2026-09-28—09-30：3 个双节衔接工作日；
- 2026-10-01—10-07：7 个国庆法定假期。

节假日依据[国务院办公厅关于 2026 年部分节假日安排的通知](https://www.gov.cn/zhengce/zhengceku/202511/content_7047091.htm)。CSV 显式保存日期类型、分析组、星期和是否法定假期。

每次正式采集前都会检查全部日期是否晚于当天。日期到期时程序在发出网络请求前停止，不会自动换日期。

## 7. 九个完整采集块

每块都是`6景区 × 42日期 = 252`个场景：

| 顺序 | `query_block` | 排序 | 星级 |
|---:|---|---|---|
| 1 | `sort_distance_asc` | `distance_asc` | 不限 |
| 2 | `sort_rate_desc` | `rate_desc` | 不限 |
| 3 | `sort_price_asc` | `price_asc` | 不限 |
| 4 | `sort_price_desc` | `price_desc` | 不限 |
| 5 | `sort_no_rank` | `no_rank` | 不限 |
| 6 | `stars_1_2_distance_asc` | `distance_asc` | 1,2 |
| 7 | `stars_3_distance_asc` | `distance_asc` | 3 |
| 8 | `stars_4_distance_asc` | `distance_asc` | 4 |
| 9 | `stars_5_distance_asc` | `distance_asc` | 5 |

每完成整块才清洗、跨排序去重并判断有价正式观测是否达到 1500。达到即停止；未达到就自动进入下一块。九块耗尽仍不足时生成`needs_attention`报告，不伪造或复制样本。

## 8. CMD 夜间启动

接通电源并关闭 Windows 自动睡眠，然后执行：

```bat
scripts\run_overnight.cmd
```

该脚本直接调用`.venv\Scripts\python.exe`，无需手动激活环境。它会自动归档旧快照、补采第六个景点、运行所有必要采集块、清洗、入库并生成质量报告。

分步命令为：

```bat
call .venv\Scripts\activate.bat
hotel-data collect-study --study-label cross_section_2026_summer
hotel-data clean
hotel-data load-db
hotel-data quality-report
hotel-data build-analysis
```

## 9. 风控与中断

程序默认每次请求间隔 5 秒，每 10 次请求暂停 20 秒。触发飞猪服务端风控时：

1. 原子保存当前清单；
2. 记录风控事件；
3. 固定等待 600 秒；
4. 重试同一场景；
5. 再次风控就再次等待，不设循环上限。

鉴权失败、参数错误、额度耗尽和计划哈希不一致会立即停止。超时或普通 CLI 进程错误最多指数退避重试 2 次。

每个已完成场景都会写入原始 JSON 和研究清单。Ctrl+C、CMD 关闭或电脑重启后，重新运行同一命令与标签即可跳过已完成场景。

## 10. 高德酒店增强与人工复核

先验证少量候选，不采集周边 POI：

```bat
hotel-data enrich-hotels-amap --limit 5 --review-only
```

检查`data/interim/amap_hotel_match_review.csv`后再运行全部候选：

```bat
hotel-data enrich-hotels-amap --review-only
```

自动匹配同时考虑名称、地址、行政区、是否为住宿类型，以及仅作辅助的原飞猪坐标距离。只有`high`候选自动进入正式增强主数据；`medium`、`low`和地理编码回退需要在复核 CSV 中填写决定：

```text
accept_1
accept_2
accept_3
accept_geocode
reject
```

建议把确认后的`flyai_shid`、`review_decision`和`review_note`复制到
`data/interim/amap_hotel_match_decisions.csv`。该文件优先于自动重建的候选展示表，适合版本控制和审计。

复核完成后执行：

```bat
hotel-data enrich-hotels-amap
hotel-data enrich-accessibility
hotel-data clean
hotel-data load-db
hotel-data quality-report
```

断点位于`data/interim/enrichment_runs/amap_hotel_enrichment.json`。原始响应逐次写入`data/raw/amap/YYYY-MM-DD`，不会覆盖；日志和异常不记录高德 Key。默认重跑跳过已成功酒店，只有显式`--force`才重新请求。

酒店和景点都使用高德 GCJ-02 坐标计算`attraction_distance_km`。飞猪坐标的坐标系未知，只用于候选匹配的弱辅助，不参与正式距离计算，也不调用坐标转换接口猜测其类型。

## 11. 解释边界

- `display_price`是搜索展示价，不是结算价或最终支付价；
- 未出现只表示未进入本次 Top 10，不表示售罄；
- 排名只能在对应排序曝光内解释；
- 同一酒店跨排序重复出现只计一条正式观测；
- `nearest_metro_distance_m`和`attraction_distance_km`都是直线距离，不是步行路径；
- 高德评分会变化，必须与`amap_enriched_at`一起披露；
- 交通、商圈、竞争密度与价格之间只能作相关性解释；
- 不得从本项目得出房型、库存、早餐、退改或支付价格结论。
