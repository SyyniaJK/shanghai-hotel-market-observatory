# 从零调用高德与飞猪 AI 酒店搜索

本教程适用于完全没有 API 经验的使用者。项目只需要两个凭证：

- `AMAP_KEY`：高德 Web 服务 Key，只获取 5 个研究景点；
- `FLYAI_API_KEY`：飞猪 AI Key，获取酒店 Top 10 搜索结果和搜索展示价。

不需要淘宝开放平台的`TAOBAO_APP_KEY`、`TAOBAO_APP_SECRET`或`TAOBAO_SESSION`。

## 1. 先理解本项目采集什么

一次飞猪 AI 查询对应一个固定场景：

```text
一个景区 + 一个入住日期 + 一个退房日期 + 一个快照
```

项目共有：

```text
5个景区 × 24个入住日期 = 每个快照120次查询
120次查询 × 2次快照 × 最多10家 = 最多2400条观测
```

酒店缺席只代表“未进入本次 Top 10”，不代表售罄。价格是搜索结果页展示价，不是结算价、支付价，也不包含房型、早餐、退改和库存结论。

## 2. 安装运行环境

安装 Python 3.11+ 与 [Node.js 18+](https://nodejs.org/)，然后在 PowerShell 中确认：

```powershell
python --version
node --version
npm --version
```

进入项目并安装依赖：

```powershell
cd "D:\OneDrive\X-File\U\U2S3\JK\shanghai_hotel_project"
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
npm install
```

`npm install`依据`package.json`安装项目本地`@fly-ai/flyai-cli@1.0.16`。不要使用全局 CLI；项目调用固定在当前目录的`node_modules`中。

## 3. 申请高德 Web 服务 Key

1. 打开[高德开放平台控制台](https://console.amap.com/dev/key/app)并登录；
2. 创建应用；
3. 添加 Key 时选择“Web 服务”；
4. 复制 Key。

本项目只调用高德地理/地点搜索来确认 5 个景点，不再使用高德搜索周边酒店。高德官方说明可参考[Web 服务 API Key 获取指南](https://lbs.amap.com/api/webservice/guide/create-project/get-key)。

## 4. 获取飞猪 AI Key

1. 打开[飞猪 AI 开放平台](https://flyai.open.fliggy.com/)并登录；
2. 按平台页面创建或复制 API Key；
3. 阅读[快速开始](https://flyai.open.fliggy.com/docs/quickstart)；
4. 遇到权限或价格字段问题时查看[FAQ](https://flyai.open.fliggy.com/docs/faq)。

本项目使用官方`search-hotel`能力。返回字段和示例见[官方酒店搜索说明](https://github.com/alibaba-flyai/flyai-skill/blob/main/skills/flyai/references/search-hotel.md)。

## 5. 配置 `.env`

若项目已有`.env`，直接编辑它，不要覆盖：

```dotenv
AMAP_KEY=你的高德Web服务Key
FLYAI_API_KEY=你的飞猪AIKey
```

安全规则：

- 不把 Key 写进 PowerShell 命令参数；
- 不把 Key 贴进截图、报告或代码；
- 不提交`.env`；
- 不运行会把 Key 写入用户主目录的 CLI 配置命令；
- 日志只记录非敏感查询条件。

检查配置状态：

```powershell
hotel-data status
```

它只输出“是否已配置”，不会输出 Key 内容。

## 6. 测试高德并采集景点

```powershell
hotel-data test-amap
hotel-data collect-attractions
```

成功后应生成`data/processed/attractions.csv`，包含 5 个景点的高德 POI ID、地址和 GCJ-02 坐标。

## 7. 测试飞猪 AI

```powershell
hotel-data test-flyai
```

程序选取第一个景区和`target_dates.csv`中的第一个未来入住日期，验证：

- `FLYAI_API_KEY`是否可用；
- Node.js与项目本地 CLI 是否可用；
- 响应是否为可解析 JSON；
- 是否有酒店 ID；
- 是否至少有一个可见展示价格。

测试只写入`data/raw/smoke_test/flyai`，不会写入正式搜索观测。若输出`ready_for_bulk_collection=false`，先解决问题，不要开始 120 次正式查询。

## 8. Python 实际调用的命令

每个场景固定使用：

```text
search-hotel
--dest-name 上海
--poi-name <景点名称>
--hotel-types 酒店
--sort distance_asc
--check-in-date <入住日期>
--check-out-date <次日>
```

Python通过 Node 直接执行项目内 CLI bundle，参数使用列表传入且`shell=False`。Key只放入子进程环境变量`FLYAI_API_KEY`。

官方返回的`data.itemList`最多 10 项。项目解析：

- `shId`、名称、地址、品牌、星级；
- 评分、评分说明；
- 经度、纬度；
- 详情链接、主图；
- 原始展示价格和人民币数值；
- 在当前响应中的搜索名次。

同一响应中若`shId`重复，只保留排名最前的一项。缺少价格的酒店仍保留，`price_visible=false`；缺少`shId`的项不能建立酒店实体，因此不进入正式观测并在清单中计数。

## 9. 正式采集与续跑

第一次：

```powershell
hotel-data collect-prices --snapshot-label snapshot_1
```

每次调用超时 60 秒，场景之间默认间隔 6 秒；每完成 10 次请求主动冷却 60 秒。网络、进程或超时错误最多重试 2 次，退避时间按 1 秒、2 秒递增。鉴权、参数和额度错误立即停止。

若返回`HTTP 403`和`Abnormal access behavior detected by risk control`，说明请求被服务端风控拒绝。程序不会高频重试，而会保存断点并进入默认 30 分钟冷却。冷却后使用同一个快照标签续跑即可，禁止删除清单或改用新标签重复已经完成的请求。冷却时间是本项目的保守保护值，并非官方公开阈值。

每完成一个场景，程序立即保存：

- 原始 JSON：`data/raw/flyai/...`；
- 完成清单：`data/interim/flyai_runs/snapshot_1.json`。

中断后再次使用相同标签即可继续：

```powershell
hotel-data collect-prices --snapshot-label snapshot_1
```

已完成场景不会重复请求。只有 120 个场景全部完成后，程序才原子写入`data/interim/search_observations_raw.csv`并把清单标记为`finalized`。

## 10. 第二次快照和处理

第一次开始后的 22—26 小时运行：

```powershell
hotel-data collect-prices --snapshot-label snapshot_2
hotel-data clean
hotel-data load-db
hotel-data quality-report
```

时间不足 22 小时或超过 26 小时时，第二次采集会在请求前停止。`clean`输出三类变化：

- `visible_both`：两次均进入 Top 10；
- `entered_top10`：只在第二次进入 Top 10；
- `left_top10`：只在第一次进入 Top 10。

只有两次均可见价格时才计算金额和百分比变化。排名变化定义为`第二次名次 - 第一次名次`，正数表示名次数字变大。

## 11. 日期预检

`config/target_dates.csv`固定包含 24 个入住日期。每次`test-flyai`和`collect-prices`都会先检查所有日期是否晚于采集日。任一日期到期时，程序在所有网络请求之前终止，不会自动改日期。

当前日期计划从 2026-07-28 开始，因此两次正式快照必须在最早入住日期之前完成。

## 12. 常见问题

### 提示找不到 Node.js

重新安装 Node.js 18+，关闭并重新打开 PowerShell，再确认：

```powershell
node --version
npm --version
```

### 提示找不到项目本地飞猪 CLI

在项目根目录执行：

```powershell
npm install
```

### Key 已配置但仍鉴权失败

确认`.env`中没有多余引号或空格，Key来自飞猪 AI 开放平台，而不是淘宝开放平台 AppKey。重新运行`hotel-data test-flyai`，不要直接批量重试。

### 返回酒店但没有价格

飞猪 AI FAQ说明部分结果可能不直接展示价格。项目会保留酒店的搜索可见性观测，但冒烟测试要求至少一个价格可见；正式数据中带价格观测不足 1000 时，质量报告为`needs_attention`。

### 第二次找不到某家酒店

只能表述为“该酒店未进入本次 Top 10”。不要写成售罄、无房或没有库存。
