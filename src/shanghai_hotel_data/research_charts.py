from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .settings import DATA_DIR
from .result_validation import (
    DATE_TERMS,
    PRICE_TERMS,
    SENSITIVITY_COEFFICIENTS_FILE,
)
from .research import (
    ANALYSIS_DIR,
    ATTRACTION_SUMMARY_FILE,
    CHART_CATALOG_FILE,
    DATE_GROUP_SUMMARY_FILE,
    FIELD_COVERAGE_FILE,
    FIGURES_DIR,
    HOTEL_ATTRACTION_MODEL_FILE,
    HOTEL_DATE_PANEL_FILE,
    _atomic_write_csv,
    _to_bool,
)


BLUE = "#3274A1"
GOLD = "#E2A23A"
ORANGE = "#D96B2B"
OLIVE = "#7C8A3B"
PINK = "#C45B84"
INK = "#252A31"
GREY = "#7A818B"
LIGHT_GREY = "#E6E9ED"
OPEN_BLUE = "#D9E8F3"
OPEN_GOLD = "#F6E6C5"
BLOCK_COLORS = {
    "sort_distance_asc": BLUE,
    "sort_rate_desc": GOLD,
}


def _configure_style() -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in (
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ):
        if candidate in available:
            plt.rcParams["font.family"] = candidate
            break
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#B6BCC5",
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": "#545B65",
            "ytick.color": "#545B65",
            "text.color": INK,
            "axes.grid": True,
            "grid.color": LIGHT_GREY,
            "grid.linewidth": 0.8,
            "grid.alpha": 0.8,
            "axes.axisbelow": True,
            "axes.unicode_minus": False,
            "savefig.facecolor": "white",
        }
    )


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    fig.savefig(
        temporary,
        format="png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    os.replace(temporary, path)


def _subtitle(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, 0.935, text, ha="left", va="top", fontsize=9, color=GREY)


def _short_name(value: object, length: int = 16) -> str:
    text = str(value)
    return text if len(text) <= length else f"{text[: length - 1]}…"


def _add_trend(
    axis: plt.Axes,
    x: pd.Series,
    y: pd.Series,
    *,
    color: str = ORANGE,
    log_x: bool = False,
    log_y: bool = False,
) -> None:
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    frame = frame.loc[frame["y"].gt(0)]
    if len(frame) < 8 or frame["x"].nunique() < 3:
        return
    fit_x = np.log1p(frame["x"]) if log_x else frame["x"]
    fit_y = np.log(frame["y"]) if log_y else frame["y"]
    coefficients = np.polyfit(fit_x, fit_y, deg=1)
    grid = np.linspace(frame["x"].min(), frame["x"].max(), 100)
    prediction_x = np.log1p(grid) if log_x else grid
    prediction = coefficients[0] * prediction_x + coefficients[1]
    if log_y:
        prediction = np.exp(prediction)
    axis.plot(
        grid,
        prediction,
        color=color,
        linewidth=1.8,
        linestyle="--",
        label="未调整线性趋势",
    )


def _figure_01(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    coverage = pd.read_csv(ANALYSIS_DIR / FIELD_COVERAGE_FILE)
    field_labels = {
        "display_price": "展示价格",
        "attraction_distance_km": "景点距离",
        "amap_hotel_longitude": "高德坐标",
        "amap_rating": "高德评分",
        "business_area": "商圈",
        "hotel_typecode": "酒店类型",
        "nearest_metro_distance_m": "最近地铁距离",
        "metro_station_count_1km": "1公里地铁数",
        "nearby_hotel_count_1km": "周边住宿计数",
        "restaurant_count_500m": "周边餐饮计数",
        "convenience_store_count_500m": "便利店计数",
    }
    coverage["label"] = coverage["field"].map(field_labels)
    coverage["coverage_percent"] = coverage["coverage_rate"] * 100
    coverage = coverage.sort_values("coverage_percent")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6.8),
        gridspec_kw={"width_ratios": [1.25, 1]},
    )
    axes[0].barh(
        coverage["label"],
        coverage["coverage_percent"],
        color=BLUE,
        edgecolor=INK,
        linewidth=0.4,
    )
    axes[0].set_xlim(0, 105)
    axes[0].set_xlabel("非空覆盖率（%）")
    axes[0].set_title("核心字段覆盖")
    for index, value in enumerate(coverage["coverage_percent"]):
        axes[0].text(
            min(value + 1, 101),
            index,
            f"{value:.1f}%",
            va="center",
            fontsize=8,
        )

    poi_specs = [
        (
            "周边住宿（1公里）",
            "nearby_hotel_count_1km",
            "nearby_hotel_count_1km_truncated",
        ),
        (
            "餐饮（500米）",
            "restaurant_count_500m",
            "restaurant_count_500m_truncated",
        ),
        (
            "便利店（500米）",
            "convenience_store_count_500m",
            "convenience_store_count_500m_truncated",
        ),
    ]
    labels: list[str] = []
    complete_values: list[int] = []
    incomplete_values: list[int] = []
    for label, value_column, flag_column in poi_specs:
        eligible = hotels[value_column].notna()
        incomplete = int(_to_bool(hotels.loc[eligible, flag_column]).sum())
        labels.append(label)
        incomplete_values.append(incomplete)
        complete_values.append(int(eligible.sum()) - incomplete)
    positions = np.arange(len(labels))
    axes[1].barh(
        positions,
        complete_values,
        color=OPEN_BLUE,
        edgecolor=BLUE,
        label="返回完整",
    )
    axes[1].barh(
        positions,
        incomplete_values,
        left=complete_values,
        color=GOLD,
        edgecolor=INK,
        linewidth=0.4,
        label="返回不完整",
    )
    axes[1].set_yticks(positions, labels)
    axes[1].set_xlabel("获得计数的酒店数")
    axes[1].set_title("周边POI返回完整性")
    axes[1].legend(frameon=False, loc="lower right")
    for index, (complete, incomplete) in enumerate(
        zip(complete_values, incomplete_values, strict=True)
    ):
        axes[1].text(
            complete + incomplete + 1,
            index,
            f"{incomplete}家不完整",
            va="center",
            fontsize=8,
        )

    fig.suptitle(
        "核心字段覆盖与周边POI返回完整性",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "酒店层n=99；获得周边计数n=92。POI不完整计数应解释为检索下界。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, len(coverage), "字段/POI类别", "方法页核心候选"


def _figure_02(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    values = panel["display_price"].dropna()
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 7.2),
        gridspec_kw={"height_ratios": [3, 1]},
    )
    axes[0].hist(
        values,
        bins=45,
        color=OPEN_BLUE,
        edgecolor=BLUE,
        linewidth=0.7,
    )
    median = float(values.median())
    p95 = float(values.quantile(0.95))
    axes[0].axvline(
        median,
        color=ORANGE,
        linewidth=2,
        label=f"中位数 {median:.0f}元",
    )
    axes[0].axvline(
        p95,
        color=GREY,
        linewidth=1.5,
        linestyle="--",
        label=f"P95 {p95:.0f}元",
    )
    axes[0].set_ylabel("正式观测数")
    axes[0].set_xlabel("飞猪AI搜索展示价（元）")
    axes[0].legend(frameon=False)
    axes[0].set_title("价格直方图")

    axes[1].boxplot(
        values,
        vert=False,
        patch_artist=True,
        boxprops={"facecolor": OPEN_GOLD, "edgecolor": GOLD},
        medianprops={"color": ORANGE, "linewidth": 2},
        whiskerprops={"color": GREY},
        capprops={"color": GREY},
        flierprops={
            "marker": "o",
            "markersize": 2.5,
            "markerfacecolor": BLUE,
            "markeredgecolor": "none",
            "alpha": 0.35,
        },
    )
    axes[1].set_yticks([])
    axes[1].set_xlabel("飞猪AI搜索展示价（元）")
    axes[1].set_title("价格箱线图")

    fig.suptitle(
        "正式观测展示价格分布",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        f"n={len(values):,}条正式观测；展示价不是结算价或最终支付价。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, len(values), "酒店—景区—入住日期", "概览页核心候选"


def _figure_03(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    order = (
        panel.groupby("attraction_name")["display_price"]
        .median()
        .sort_values()
        .index.tolist()
    )
    values = [
        panel.loc[
            panel["attraction_name"].eq(name), "display_price"
        ].dropna()
        for name in order
    ]
    fig, axis = plt.subplots(figsize=(12, 6.8))
    artists = axis.boxplot(
        values,
        tick_labels=order,
        vert=False,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": ORANGE, "linewidth": 2},
        whiskerprops={"color": GREY},
        capprops={"color": GREY},
    )
    for patch in artists["boxes"]:
        patch.set_facecolor(OPEN_BLUE)
        patch.set_edgecolor(BLUE)
    axis.set_xlabel("飞猪AI搜索展示价（元）")
    axis.set_ylabel("景区")
    axis.set_title("各景区正式观测价格分布")
    fig.suptitle(
        "6个景区周边酒店展示价格比较",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "箱体为P25–P75，橙线为中位数；景区酒店构成不同，属于分布比较。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, len(panel), "酒店—景区—入住日期", "价格叙事核心候选"


def _figure_04(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    summary = (
        panel.groupby(
            ["attraction_name", "checkin_date", "analysis_group"],
            sort=True,
        )
        .agg(
            median_price=("display_price", "median"),
            observations=("display_price", "size"),
        )
        .reset_index()
    )
    summary["checkin_date"] = pd.to_datetime(summary["checkin_date"])
    attractions = sorted(summary["attraction_name"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    for axis, attraction in zip(
        axes.flat, attractions, strict=True
    ):
        frame = summary.loc[
            summary["attraction_name"].eq(attraction)
        ].sort_values("checkin_date")
        frame["date_segment"] = (
            frame["checkin_date"].diff().dt.days.fillna(0).gt(3).cumsum()
        )
        axis.scatter(
            frame["checkin_date"],
            frame["median_price"],
            color=BLUE,
            s=13,
            zorder=3,
        )
        for _, segment in frame.groupby("date_segment"):
            axis.plot(
                segment["checkin_date"],
                segment["median_price"],
                color=BLUE,
                linewidth=1.6,
            )
        axis.set_title(attraction, loc="left", fontweight="bold")
        axis.set_ylabel("中位展示价（元）")
        axis.tick_params(axis="x", rotation=45, labelsize=8)
    fig.suptitle(
        "6个景区的42个未来入住日期价格曲线",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "每点为景区—入住日期中位价；线段只连接相邻采样日，空档不插值；不是连续爬取历史。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, len(summary), "景区—入住日期", "日期叙事核心候选"


def _figure_05(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    summary = pd.read_csv(ANALYSIS_DIR / DATE_GROUP_SUMMARY_FILE)
    x = np.arange(len(summary))
    center = summary["median_premium_pct"].to_numpy()
    lower = center - summary["premium_ci_low"].to_numpy()
    upper = summary["premium_ci_high"].to_numpy() - center
    fig, axis = plt.subplots(figsize=(12, 6.5))
    axis.errorbar(
        x,
        center,
        yerr=np.vstack([lower, upper]),
        fmt="o",
        markersize=8,
        color=BLUE,
        ecolor=GREY,
        capsize=5,
        linewidth=1.6,
    )
    axis.axhline(0, color=INK, linewidth=1)
    axis.set_xticks(x, summary["analysis_group_label"])
    axis.set_ylabel("相对酒店近期中位价的中位溢价（%）")
    axis.set_title("日期组价格溢价及酒店聚类Bootstrap 95%区间")
    for index, value in enumerate(center):
        axis.text(
            index,
            value + (2 if value >= 0 else -3),
            f"{value:.1f}%",
            ha="center",
            fontsize=9,
        )
    fig.suptitle(
        "不同入住日期组的酒店内价格溢价",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "每条观测相对该酒店近期入住日中位价；重复酒店通过聚类Bootstrap处理。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, len(summary), "日期组汇总", "节假日叙事核心候选"


def _figure_06(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    model = pd.read_csv(
        ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    model["sample_primary_spatial"] = _to_bool(
        model["sample_primary_spatial"]
    )
    frame = model.loc[model["sample_primary_spatial"]].copy()
    specs = [
        ("amap_rating", "高德评分", False),
        ("attraction_distance_km", "酒店到对应景区直线距离（公里）", True),
        ("nearest_metro_distance_m", "最近地铁距离（米）", True),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    for axis, (column, label, log_x) in zip(
        axes,
        specs,
        strict=True,
    ):
        for block, group in frame.groupby("reference_query_block"):
            axis.scatter(
                group[column],
                group["median_display_price"],
                s=34,
                alpha=0.7,
                color=BLOCK_COLORS.get(block, GREY),
                edgecolor="white",
                linewidth=0.5,
                label=block,
            )
        _add_trend(
            axis,
            frame[column],
            frame["median_display_price"],
            log_x=log_x,
            log_y=True,
        )
        if log_x:
            axis.set_xscale("symlog", linthresh=100 if "metro" in column else 1)
        axis.set_yscale("log")
        axis.set_xlabel(label)
        axis.set_ylabel("酒店—景区中位展示价（元，对数刻度）")
        axis.set_title(label.replace("酒店到对应景区", "景点"))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[:2],
        labels[:2],
        loc="upper right",
        frameon=False,
        ncols=2,
    )
    fig.suptitle(
        "酒店质量与区位变量和典型展示价格的关系",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        f"主空间样本的酒店—景区组合n={len(frame)}；虚线为未调整趋势，正式结论以多变量模型为准。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    return (
        fig,
        len(frame),
        "高置信上海酒店—景区",
        "补充候选：评分关系较稳定，距离关系不稳定",
    )


def _figure_07(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    model = pd.read_csv(
        ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    persistence = model.sort_values(
        ["appearance_rate", "observation_count", "hotel_name"],
        ascending=[True, False, True],
    ).head(12)
    volatility = model.sort_values(
        ["rank_volatility", "observation_count"],
        ascending=[False, False],
    ).head(12)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5))

    left = persistence.sort_values("appearance_rate", ascending=False)
    axes[0].barh(
        [
            _short_name(
                f"{row.hotel_name}｜{row.attraction_name}",
                length=20,
            )
            for row in left.itertuples(index=False)
        ],
        left["appearance_rate"] * 100,
        color=BLUE,
        edgecolor=INK,
        linewidth=0.4,
    )
    axes[0].set_xlim(0, 105)
    axes[0].set_xlabel("42个入住日期中的出现率（%）")
    axes[0].set_title("出现率较低的酒店—景区组合")

    right = volatility.sort_values("rank_volatility")
    axes[1].barh(
        [
            _short_name(
                f"{row.hotel_name}｜{row.attraction_name}",
                length=20,
            )
            for row in right.itertuples(index=False)
        ],
        right["rank_volatility"],
        color=GOLD,
        edgecolor=INK,
        linewidth=0.4,
    )
    axes[1].set_xlabel("可见时名次标准差")
    axes[1].set_title("排名波动较大的酒店—景区组合")

    fig.suptitle(
        "搜索出现率与排名波动",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "出现率仅针对至少出现过一次的酒店；未出现不能解释为售罄。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, len(model), "酒店—景区—查询块", "搜索可见性核心候选"


def _figure_08(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    model = pd.read_csv(
        ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    fig, axis = plt.subplots(figsize=(11.5, 7))
    for block, group in model.groupby("reference_query_block"):
        axis.scatter(
            group["median_display_price"],
            group["appearance_rate"] * 100,
            s=35 + group["observation_count"] * 1.2,
            alpha=0.65,
            color=BLOCK_COLORS.get(block, GREY),
            edgecolor="white",
            linewidth=0.5,
            label=block,
        )
    axis.set_xscale("log")
    axis.set_xlabel("酒店—景区中位展示价（元）")
    axis.set_ylabel("42个入住日期中的出现率（%）")
    axis.set_title("点大小表示该酒店—景区组合的正式观测数")
    axis.legend(frameon=False, loc="lower right")
    fig.suptitle(
        "典型展示价格与搜索出现率",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "n=113；只纳入曾出现酒店且多变量模型无5%显著项，本图仅用于诊断，不进入前端主叙事。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return (
        fig,
        len(model),
        "酒店—景区—查询块",
        "排除主叙事：模型无明确关联且存在选择偏差",
    )


def _figure_09(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    attractions = pd.read_csv(
        ANALYSIS_DIR / "attraction_analysis_profile.csv"
    )
    model = pd.read_csv(
        ANALYSIS_DIR / HOTEL_ATTRACTION_MODEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    hotel_metrics = (
        model.groupby("flyai_shid")
        .agg(
            median_display_price=("median_display_price", "median"),
            mean_appearance_rate=("appearance_rate", "mean"),
            reference_query_block=(
                "reference_query_block",
                lambda value: "|".join(
                    sorted(value.dropna().astype(str).unique())
                ),
            ),
        )
        .reset_index()
    )
    map_frame = hotels.merge(
        hotel_metrics,
        on="flyai_shid",
        how="inner",
        validate="one_to_one",
    ).dropna(subset=["amap_hotel_longitude", "amap_hotel_latitude"])
    map_frame["sample_primary_spatial"] = _to_bool(
        map_frame["sample_primary_spatial"]
    )
    map_frame = map_frame.loc[map_frame["sample_primary_spatial"]].copy()

    fig, axis = plt.subplots(figsize=(12, 9))
    sizes = 30 + 130 * map_frame["mean_appearance_rate"].fillna(0)
    points = axis.scatter(
        map_frame["amap_hotel_longitude"],
        map_frame["amap_hotel_latitude"],
        c=map_frame["median_display_price"],
        s=sizes,
        cmap="plasma",
        alpha=0.72,
        edgecolor="white",
        linewidth=0.5,
    )
    axis.scatter(
        attractions["longitude"],
        attractions["latitude"],
        marker="*",
        s=260,
        color=INK,
        edgecolor="white",
        linewidth=0.8,
        label="研究景区",
        zorder=5,
    )
    label_offsets = {
        "外滩-南京东路": (8, 18, "left"),
        "豫园-城隍庙": (8, -18, "left"),
        "上海海昌海洋公园": (-8, 8, "right"),
    }
    for row in attractions.itertuples(index=False):
        x_offset, y_offset, alignment = label_offsets.get(
            row.attraction_name,
            (7, 7, "left"),
        )
        axis.annotate(
            row.attraction_name,
            (row.longitude, row.latitude),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            ha=alignment,
        )
    colorbar = fig.colorbar(points, ax=axis, pad=0.02)
    colorbar.set_label("酒店中位展示价（元）")
    axis.set_xlabel("经度（GCJ-02）")
    axis.set_ylabel("纬度（GCJ-02）")
    axis.set_title("点大小表示平均搜索出现率；星形为研究景区")
    axis.legend(frameon=False, loc="lower left")
    fig.suptitle(
        "酒店与研究景区的GCJ-02空间分布",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        f"无底图验证视图；含{len(map_frame)}家高置信上海匹配酒店并使用高德统一坐标，前端可替换为交互地图。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, len(map_frame), "酒店点位", "空间叙事核心候选"


def _figure_10(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    summary = (
        panel.groupby(
            ["attraction_name", "reference_query_block"],
            as_index=False,
        )
        .agg(
            median_price=("display_price", "median"),
            observations=("display_price", "size"),
            hotels=("flyai_shid", "nunique"),
        )
    )
    order = (
        summary.groupby("attraction_name")["median_price"]
        .median()
        .sort_values()
        .index.tolist()
    )
    pivot = summary.pivot(
        index="attraction_name",
        columns="reference_query_block",
        values="median_price",
    ).reindex(order)
    fig, axis = plt.subplots(figsize=(12, 7))
    y = np.arange(len(order))
    for index, attraction in enumerate(order):
        values = pivot.loc[attraction].dropna()
        if len(values) == 2:
            axis.plot(
                values.to_numpy(),
                [index, index],
                color="#AAB0B8",
                linewidth=1.5,
                zorder=1,
            )
    for block, color, marker in (
        ("sort_distance_asc", BLUE, "o"),
        ("sort_rate_desc", GOLD, "s"),
    ):
        axis.scatter(
            pivot[block],
            y,
            s=80,
            color=color,
            marker=marker,
            edgecolor=INK,
            linewidth=0.5,
            label={
                "sort_distance_asc": "距离升序查询块",
                "sort_rate_desc": "评分降序查询块",
            }[block],
            zorder=2,
        )
    axis.set_yticks(y, order)
    axis.set_xlim(left=0)
    axis.set_xlabel("查询块内展示价格中位数（元）")
    axis.set_title("相同景区在两个互不重叠酒店样本中的价格中位数")
    axis.legend(frameon=False, loc="lower right")
    fig.suptitle(
        "各景区展示价格的查询块对照",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "每个查询块均覆盖6景区×42日期；酒店集合无交集，连线只表示样本差异，不表示排序效应。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, len(summary), "景区—查询块", "查询块异质性核心候选"


def _sensitivity_coefficients() -> pd.DataFrame:
    path = ANALYSIS_DIR / SENSITIVITY_COEFFICIENTS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"缺少 {path}，请先运行 hotel-data validate-results"
        )
    return pd.read_csv(path)


def _coefficient_panel(
    axis: plt.Axes,
    frame: pd.DataFrame,
    *,
    spec_order: list[str],
    spec_labels: dict[str, str],
    title: str,
    x_label: str,
) -> None:
    data = (
        frame.set_index("spec_id")
        .reindex(spec_order)
        .dropna(subset=["effect_pct"])
        .reset_index()
    )
    y = np.arange(len(data))
    center = data["effect_pct"].to_numpy(dtype=float)
    lower = center - data["effect_ci_low_pct"].to_numpy(dtype=float)
    upper = data["effect_ci_high_pct"].to_numpy(dtype=float) - center
    colors = [
        ORANGE if spec_id.endswith("main") else BLUE
        for spec_id in data["spec_id"]
    ]
    axis.errorbar(
        center,
        y,
        xerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor=GREY,
        capsize=4,
        linewidth=1.3,
    )
    axis.scatter(
        center,
        y,
        s=55,
        c=colors,
        edgecolor=INK,
        linewidth=0.5,
        zorder=3,
    )
    axis.axvline(0, color=INK, linewidth=1)
    axis.set_yticks(
        y,
        [spec_labels.get(value, value) for value in data["spec_id"]],
    )
    axis.set_title(title)
    axis.set_xlabel(x_label)
    axis.invert_yaxis()


def _figure_11(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    coefficients = _sensitivity_coefficients()
    source_specs = {
        "d04_date_all_prices": "全部价格（主规格）",
        "d04_date_without_outliers": "剔除IQR异常值",
        "d05_date_sort_distance_asc": "距离排序块",
        "d05_date_sort_rate_desc": "评分排序块",
    }
    working = coefficients.loc[
        coefficients["spec_id"].isin(source_specs)
        & coefficients["canonical_term"].isin(DATE_TERMS)
    ].copy()
    working["spec_id"] = working["spec_id"].replace(
        {"d04_date_all_prices": "d04_date_all_prices_main"}
    )
    source_specs["d04_date_all_prices_main"] = source_specs.pop(
        "d04_date_all_prices"
    )
    spec_order = [
        "d04_date_all_prices_main",
        "d04_date_without_outliers",
        "d05_date_sort_distance_asc",
        "d05_date_sort_rate_desc",
    ]
    terms = [
        ("national_day", "国庆相对近期"),
        ("mid_autumn", "中秋相对近期"),
        ("weekend", "周末相对非周末"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2))
    for axis, (term, label) in zip(axes, terms, strict=True):
        _coefficient_panel(
            axis,
            working.loc[working["canonical_term"].eq(term)],
            spec_order=spec_order,
            spec_labels=source_specs,
            title=label,
            x_label="估计价格变化及95%区间（%）",
        )
    fig.suptitle(
        "日期价格效应的敏感性规格对照",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "同一酒店—景区固定效应；点为对数价格系数换算百分比，区间使用酒店聚类标准误。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    return (
        fig,
        len(working),
        "模型规格—日期效应",
        "日期效应稳健性核心候选",
    )


def _figure_12(
    panel: pd.DataFrame,
    hotels: pd.DataFrame,
) -> tuple[plt.Figure, int, str, str]:
    coefficients = _sensitivity_coefficients()
    source_specs = {
        "d06_with_query_block_control": "主规格",
        "d04_hotel_without_outliers": "剔除IQR异常值",
        "d06_without_query_block_control": "不控制查询块",
        "d05_hotel_sort_distance_asc": "距离排序块",
        "d05_hotel_sort_rate_desc": "评分排序块",
    }
    working = coefficients.loc[
        coefficients["spec_id"].isin(source_specs)
        & coefficients["canonical_term"].isin(PRICE_TERMS)
    ].copy()
    working["spec_id"] = working["spec_id"].replace(
        {"d06_with_query_block_control": "d06_with_query_block_control_main"}
    )
    source_specs["d06_with_query_block_control_main"] = source_specs.pop(
        "d06_with_query_block_control"
    )
    spec_order = [
        "d06_with_query_block_control_main",
        "d04_hotel_without_outliers",
        "d06_without_query_block_control",
        "d05_hotel_sort_distance_asc",
        "d05_hotel_sort_rate_desc",
    ]
    terms = [
        ("star_level", "星级序位+1", "价格变化（%）"),
        ("amap_rating", "高德评分+0.1", "价格变化（%）"),
        (
            "attraction_distance",
            "景区距离加1后翻倍",
            "价格变化（%）",
        ),
        (
            "metro_distance",
            "地铁距离加1后翻倍",
            "价格变化（%）",
        ),
        ("metro_station_count", "1公里地铁站+1", "价格变化（%）"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for axis, (term, title, x_label) in zip(
        axes.flat,
        terms,
        strict=False,
    ):
        _coefficient_panel(
            axis,
            working.loc[working["canonical_term"].eq(term)],
            spec_order=spec_order,
            spec_labels=source_specs,
            title=title,
            x_label=x_label,
        )
    axes.flat[-1].axis("off")
    axes.flat[-1].text(
        0,
        0.78,
        "判读规则",
        fontsize=13,
        fontweight="bold",
        transform=axes.flat[-1].transAxes,
    )
    axes.flat[-1].text(
        0,
        0.48,
        "• 区间跨0：当前样本没有明确关联\n"
        "• 同一变量跨规格方向变化：不进入摘要\n"
        "• 查询块酒店集合无交集：块间差异非排序效应",
        fontsize=10,
        linespacing=1.6,
        transform=axes.flat[-1].transAxes,
    )
    fig.suptitle(
        "酒店质量与区位系数的敏感性规格对照",
        x=0.01,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    _subtitle(
        fig,
        "点为模型系数换算的可解释百分比；评分的查询块异质性使其不再作为稳定摘要结论。",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return (
        fig,
        len(working),
        "模型规格—酒店质量与区位效应",
        "模型稳健性核心方法候选",
    )


FIGURE_BUILDERS: dict[
    str,
    Callable[
        [pd.DataFrame, pd.DataFrame],
        tuple[plt.Figure, int, str, str],
    ],
] = {
    "01_data_coverage_and_poi_completeness": _figure_01,
    "02_overall_price_distribution": _figure_02,
    "03_attraction_price_boxplot": _figure_03,
    "04_attraction_date_price_curves": _figure_04,
    "05_date_group_price_premium": _figure_05,
    "06_hotel_factor_price_relationships": _figure_06,
    "07_search_visibility_and_rank_volatility": _figure_07,
    "08_price_visibility_relationship": _figure_08,
    "09_hotel_attraction_map": _figure_09,
    "10_attraction_price_by_query_block": _figure_10,
    "11_date_effect_sensitivity": _figure_11,
    "12_price_factor_sensitivity": _figure_12,
}


def build_core_figures(
    config: dict[str, Any],
) -> dict[str, Any]:
    _configure_style()
    panel = pd.read_csv(
        ANALYSIS_DIR / HOTEL_DATE_PANEL_FILE,
        dtype={"flyai_shid": "string"},
    )
    hotels = pd.read_csv(
        ANALYSIS_DIR / "hotel_analysis_profile.csv",
        dtype={"flyai_shid": "string"},
    )
    catalog_records: list[dict[str, Any]] = []
    for chart in config["charts"]:
        chart_id = str(chart["chart_id"])
        builder = FIGURE_BUILDERS[chart_id]
        fig, rows, grain, judgment = builder(panel, hotels)
        output = FIGURES_DIR / f"{chart_id}.png"
        _save_figure(fig, output)
        catalog_records.append(
            {
                **chart,
                "output_path": str(output.relative_to(DATA_DIR)),
                "source_rows": rows,
                "grain": grain,
                "generation_status": "generated",
                "visual_qa_status": "pending_manual_inspection",
                "selection_judgment": judgment,
            }
        )
    catalog = pd.DataFrame(catalog_records)
    _atomic_write_csv(catalog, ANALYSIS_DIR / CHART_CATALOG_FILE)
    return {
        "figure_count": len(catalog),
        "figure_directory": str(FIGURES_DIR),
        "chart_catalog": str(ANALYSIS_DIR / CHART_CATALOG_FILE),
        "frontend_core_candidates": int(
            catalog["frontend_decision"].isin(
                ["core", "core_methodology"]
            ).sum()
        ),
        "frontend_conditional_candidates": int(
            catalog["frontend_decision"].str.startswith("conditional").sum()
        ),
        "frontend_supporting_candidates": int(
            catalog["frontend_decision"].eq("supporting_only").sum()
        ),
        "frontend_excluded_from_main_story": int(
            catalog["frontend_decision"]
            .eq("exclude_from_frontend_main_story")
            .sum()
        ),
    }
