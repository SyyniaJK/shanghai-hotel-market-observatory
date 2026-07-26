# 数据质量报告

- 生成时间：2026-07-26T21:32:21+08:00
- 状态：`passed`
- 原始搜索曝光：3611
- 跨排序去重观测：3611
- 有展示价格观测：3611
- 独立酒店：99
- 跨排序重复率：0.0%
- 关键字段完整率：100.0%

## 验收条件

- 通过：six_configured_attractions
- 通过：forty_two_unique_checkin_dates
- 通过：all_started_query_blocks_complete_with_252_contexts
- 通过：at_least_1500_deduplicated_priced_observations
- 通过：formal_observation_duplicates_zero
- 通过：formal_exposure_duplicates_zero
- 通过：critical_field_completeness_at_least_95_percent
- 通过：all_checkin_dates_future_at_collection
- 通过：no_room_inventory_sold_out_or_checkout_semantics

## 已启动采集块

- `cross_section_2026_summer/sort_distance_asc`：finalized，252/252 个场景
- `cross_section_2026_summer/sort_rate_desc`：finalized，252/252 个场景

## 高德数据增强

- 状态：`passed`
- 酒店匹配覆盖：92.93% (92/99)
- 匹配置信度：high=89，medium=5，low=4，unmatched=1
- 高德评分非空率：89.9%
- 商圈非空率：66.67%
- 周边搜索截断记录：89
- 分类截断：住宿=79，餐饮=86，便利店=36

## 解释边界

结果未出现只表示未进入该景区、入住日期和查询策略的本次 Top 10，不能解释为售罄。
价格字段均为飞猪AI酒店搜索展示价，不代表结算价或最终支付价。
跨排序重复曝光只贡献一条正式观测，不用于扩大样本量。
