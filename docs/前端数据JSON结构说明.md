# 前端数据 JSON 结构说明

## 1. 使用范围

`data/web/` 是阶段 E 固定的前端数据产品。它只提供经过阶段 D 验证的
指标、图表数据和方法元数据，不包含网页代码。

推荐前端首先读取 `metadata.json`，再按页面模块加载其他文件。
所有 JSON 均使用 UTF-8、`schema_version = 1.0.0`，且不允许出现
`NaN`、`Infinity` 或 `-Infinity`。

## 2. 通用数据包结构

除 `metadata.json` 外，每个文件使用以下外层结构：

```json
{
  "schema_version": "1.0.0",
  "dataset_id": "price_by_attraction_date",
  "description": "数据集用途",
  "grain": "景区—入住日期",
  "analysis_version": "1.0.0",
  "data_as_of": "2026-07-26",
  "row_count": 252,
  "units": {},
  "caveats": [],
  "data": []
}
```

前端必须检查：

1. `schema_version`是否受支持；
2. `row_count`是否等于`data.length`；
3. 图表旁是否展示该文件的关键`caveats`；
4. 不将缺失值自动转换为0；
5. 不在前端重新估计模型或改变指标分母。

## 3. 文件清单

### 3.1 `overview.json`

粒度：一行一个 KPI。

核心字段：

- `metric_id`：稳定机器标识；
- `label`：中文展示名称；
- `value`：数值；
- `unit`：`条`、`家`、`个`、`CNY`或`percent`。

适合概览 KPI 卡片。国庆模型效应来自酒店—景区固定效应模型，不是简单
平均价格之差。

### 3.2 `price_by_attraction_date.json`

粒度：景区—入住日期，共 252 行。

核心字段：

- `attraction_id`、`attraction_name`；
- `checkin_date`：ISO `YYYY-MM-DD`；
- `analysis_group`、`date_label`、`is_weekend`；
- `observations`、`hotels`；
- `minimum_price`、`p25_price`、`median_price`、`mean_price`、
  `p75_price`、`maximum_price`。

适合景区日期曲线、tooltip和日期筛选。未采样日期之间不能插值为真实连续
调价历史。

### 3.3 `price_by_date_group.json`

粒度：日期分析组，共 6 行。

包含：

- 描述性价格和酒店内中位溢价；
- Bootstrap区间；
- 相对近期组的固定效应模型估计、95%区间和p值；
- `sort_order`。

前端应使用`sort_order`，不要按中文标签字典序排列。

### 3.4 `hotel_profiles.json`

粒度：一酒店一行，共 99 行。

包含酒店名称、地址、品牌、星级、高德评分、酒店类型、商圈、行政区、
匹配置信度、最近地铁、POI计数、典型展示价、平均出现率和图片链接。

POI字段配套保留：

- `*_truncated`；
- `poi_result_incomplete`。

只要不完整标志为真，对应POI计数就只能解释为返回下界。

### 3.5 `hotel_map.json`

粒度：一酒店点位一行，共 87 家高置信上海酒店。

坐标字段：

- `amap_hotel_longitude`；
- `amap_hotel_latitude`；
- 坐标系固定为 GCJ-02。

同时包含典型价格、出现率、地铁和最近研究景区字段。不得与WGS84或其他
坐标系直接混用。

### 3.6 `visibility.json`

粒度：酒店—景区—查询块，共 113 行。

核心字段：

- `planned_checkin_dates`；
- `appeared_checkin_dates`；
- `appearance_rate`；
- `median_rank`、`rank_volatility`；
- `top3_appearance_count`、`top3_rate_when_visible`；
- 典型价格和景区距离。

样本只包含至少出现过一次的酒店，不能把`appearance_rate`解释为整个
上海酒店市场的绝对Top 10入选概率。

### 3.7 `model_price_coefficients.json`

粒度：模型—关注系数，共 8 行。

包括：

- 日期模型：国庆、中秋、周末；
- 典型价格模型：星级、评分、景区距离、地铁距离、地铁站数量；
- 系数、标准误、95%区间、p值；
- 换算后的`effect_pct`和区间；
- `headline_status`。

高德评分的`headline_status`为
`downgraded_query_block_heterogeneity`，不得作为稳定摘要结论。

### 3.8 `model_visibility_coefficients.json`

粒度：可见性模型关注系数，共 5 行。

同时提供 log-odds 和赔率比。当前 5 个关注项均为
`no_clear_association`。这表示当前样本未发现明确关联，不表示真实影响为0。

### 3.9 `quality_summary.json`

粒度：一项数据质量、字段覆盖或稳健性检查一行。

`section`取值：

- `data_quality`；
- `field_coverage`；
- `robustness`。

`status = caveat`的记录允许展示，但局限必须同步出现。

### 3.10 `metadata.json`

整个数据包的入口文件，包括：

- 单位规范；
- 分析设计和模型说明；
- 枚举值；
- 必须披露的局限；
- 其他9个文件的粒度、行数、大小和SHA-256。

## 4. 统一单位与枚举

- 价格：人民币元，代码中使用`CNY`；
- 米制距离：字段名以`_m`结尾；
- 公里距离：字段名以`_km`结尾；
- 比率：默认0到1；
- 百分比：字段名以`_pct`结尾或单位明确为`percent`；
- 日期：ISO `YYYY-MM-DD`；
- 坐标：GCJ-02；
- 查询块：`sort_distance_asc`、`sort_rate_desc`。

## 5. 自动验证

重新生成：

```bat
hotel-data complete-stage-de
```

验证：

```bat
python analysis\05_validate_outputs.py
python -m pytest
```

验证项目包括文件齐全、严格JSON解析、非有限数值、行数一致性、模型满秩、
12项稳健性检查、10张最终核心图和被降级结论状态。
