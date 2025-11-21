#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px


def load_cases_csv(path: str) -> pd.DataFrame:
    """
    CSV を読み込み:
    - 先頭列 'Date' を日時にパース
    - 数値列の空白やカンマを除去し、数値化（欠損は 0）
    - 列名の前後空白を除去
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if "Date" not in df.columns:
        raise ValueError("CSV に 'Date' 列が見つかりません。")

    # 日付パース
    # 例: 2020/1/16 のようなフォーマットに対応
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", infer_datetime_format=True)
    if df["Date"].isna().any():
        raise ValueError("日付のパースに失敗しました。'Date' 列をご確認ください。")

    # 数値化
    value_cols = [c for c in df.columns if c != "Date"]
    for c in value_cols:
        # 空白・カンマ等を除去してから数値化
        df[c] = (
            df[c]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
            .replace({"": "0"})
        )
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    return df


def wide_to_long(df: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """
    Date + 各都道府県列のワイド形式を、ロング形式へ変換。
    """
    long_df = df.melt(id_vars=["Date"], var_name="Prefecture", value_name=value_name)
    return long_df


def make_bar_race(
    long_df: pd.DataFrame,
    value_col: str,
    title: str,
    top_n: int = 15,
    outfile: Optional[str] = None,
    frame_duration_ms: int = 300,
) -> px.bar:
    """
    Plotly のアニメーション付き横棒グラフ（バーチャートレース）を作成。
    long_df: columns = [Date, Prefecture, <value_col>]
    """
    # 都道府県名の前後空白を除去
    long_df["Prefecture"] = long_df["Prefecture"].astype(str).str.strip()

    # 'ALL' は全国合計。都道府県のランキングから除外（必要に応じて含めたい場合は下2行をコメントアウト）
    mask_is_pref = long_df["Prefecture"].str.upper() != "ALL"
    long_df = long_df.loc[mask_is_pref].copy()

    # 各日付での順位を計算し、上位N件のみ残す
    long_df["rank"] = (
        long_df.groupby("Date")[value_col]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    long_df = long_df[long_df["rank"] <= top_n].copy()

    # 0埋めしても良いように範囲を少し広めに
    x_max = float(long_df[value_col].max()) * 1.1 if len(long_df) else 1.0

    # アニメーション作成
    fig = px.bar(
        long_df.sort_values(["Date", value_col], ascending=[True, True]),
        x=value_col,
        y="Prefecture",
        color="Prefecture",
        animation_frame=long_df["Date"].dt.strftime("%Y-%m-%d"),
        orientation="h",
        title=title,
        range_x=[0, x_max],
        height=800,
        labels={value_col: value_col, "Prefecture": "都道府県", "Date": "日付"},
    )
    # 更新間隔（ミリ秒）
    if fig.layout.updatemenus and fig.layout.updatemenus[0].buttons:
        fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = frame_duration_ms
        fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = int(frame_duration_ms * 0.8)

    # 背景や凡例など調整
    fig.update_layout(
        showlegend=False,
        xaxis_title=value_col,
        yaxis_title="都道府県",
        plot_bgcolor="white",
    )
    fig.update_xaxes(gridcolor="#f0f0f0")
    fig.update_yaxes(autorange="reversed")  # 上位が上に来るように反転

    if outfile:
        fig.write_html(outfile, include_plotlyjs="cdn")
        print(f"Saved: {outfile}")

    return fig


def build_cumulative_from_daily(daily_df: pd.DataFrame) -> pd.DataFrame:
    """
    日次（増分）データから列毎に累積和を取り、累積CSV相当の DataFrame を作成。
    """
    cum_df = daily_df.copy()
    for c in cum_df.columns:
        if c == "Date":
            continue
        cum_df[c] = cum_df[c].cumsum()
    return cum_df


def main():
    parser = argparse.ArgumentParser(
        description="日本の都道府県別 新規陽性者のアニメーション可視化（バーチャートレース）"
    )
    parser.add_argument("--daily", required=True, help="日次のCSV（例: newly_confirmed_cases_daily.csv）")
    parser.add_argument("--second", default=None, help="2つ目のCSV（任意。累積など別指標がある場合）")
    parser.add_argument("--top", type=int, default=15, help="フレーム毎に表示する上位N都道府県（デフォルト15）")
    parser.add_argument("--outdir", default="out", help="出力ディレクトリ（デフォルト: out）")
    parser.add_argument("--frame-ms", type=int, default=300, help="アニメーション1フレームの時間[ms]（デフォルト300）")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1) 日次CSVを読み込み
    daily_df = load_cases_csv(args.daily)
    daily_long = wide_to_long(daily_df, value_name="DailyCases")

    # 2) 2つ目のCSVがあれば読み込み（列構成が同一前提）。無ければ日次から累積を組み立て
    if args.second:
        second_df = load_cases_csv(args.second)
        second_long = wide_to_long(second_df, value_name="SecondValue")
        # second_long 用のバーチャート（列名から可視化タイトルを決める）
        title_second = "2つ目CSVのバーチャートレース"
        make_bar_race(
            long_df=second_long,
            value_col="SecondValue",
            title=title_second,
            top_n=args.top,
            outfile=os.path.join(args.outdir, "bar_race_second.html"),
            frame_duration_ms=args.frame_ms,
        )
    else:
        # 日次から累積を構築して、累積のバーチャートも作る
        cum_df = build_cumulative_from_daily(daily_df)
        cum_long = wide_to_long(cum_df, value_name="CumulativeCases")
        make_bar_race(
            long_df=cum_long,
            value_col="CumulativeCases",
            title="累積陽性者数（推計：日次の累積和）｜バーチャートレース",
            top_n=args.top,
            outfile=os.path.join(args.outdir, "bar_race_cumulative.html"),
            frame_duration_ms=args.frame_ms,
        )

    # 3) 日次のバーチャートレース
    make_bar_race(
        long_df=daily_long,
        value_col="DailyCases",
        title="新規陽性者数（日次）｜バーチャートレース",
        top_n=args.top,
        outfile=os.path.join(args.outdir, "bar_race_daily.html"),
        frame_duration_ms=args.frame_ms,
    )

    # 4) 全国合計（ALL）のアニメーション付き折れ線（シンプルな推移確認用）
    # Plotly の line で animation_frame 使うより、通常のトレースの方が見やすいケースが多いので静的に保存
    all_series = daily_df[["Date", "ALL"]].copy()
    fig_line = px.line(
        all_series,
        x="Date",
        y="ALL",
        title="全国合計（ALL）の推移",
        labels={"ALL": "新規陽性者（全国合計）", "Date": "日付"},
    )
    line_out = os.path.join(args.outdir, "line_all.html")
    fig_line.write_html(line_out, include_plotlyjs="cdn")
    print(f"Saved: {line_out}")

    print("完了しました。out/ ディレクトリ内の HTML をブラウザで開いてください。")


if __name__ == "__main__":
    main()