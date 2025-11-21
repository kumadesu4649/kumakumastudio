import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, PillowWriter
import argparse
import os
import sys
import shutil

# --- 変更: CSV 読み込みの追加 ---
def load_series_from_csv(path, col):
	# path: CSV ファイルパス, col: 列名（文字列）
	df = pd.read_csv(path)
	if col not in df.columns:
		raise KeyError(f"Column '{col}' not found in CSV. Available columns: {list(df.columns)}")
	series = df[col].dropna().values.astype(float)
	if series.size == 0:
		raise ValueError(f"Column '{col}' has no data after dropping NaN")
	return series

def normalize(s):
	return (s - np.min(s)) / (np.max(s) - np.min(s))

def parse_args():
	p = argparse.ArgumentParser(description="Morph two time series (CSV or dummy).")
	p.add_argument("--csv", "-c", help="CSV file path. If omitted, use dummy data.", default=None)
	p.add_argument("--col-a", help="Column name for series A", default="ALL")
	p.add_argument("--col-b", help="Column name for series B", default="Tokyo")
	p.add_argument("--out", "-o", help="Output mp4 filename", default=None)
	return p.parse_args()

args = parse_args()

# --- 変更: --csv が指定されていなければスクリプトと同じフォルダに DEFAULT_CSV があるか探す ---
if not args.csv:
	script_dir = os.path.dirname(os.path.abspath(__file__))
	default_path = os.path.join(script_dir, "newly_confirmed_cases_daily.csv")
	if os.path.isfile(default_path):
		args.csv = default_path
		# 実行時に簡潔に知らせる（任意）
		print(f"Using default CSV found: {default_path}")

if args.csv:
	if not os.path.isfile(args.csv):
		print(f"CSV file not found: {args.csv}", file=sys.stderr)
		sys.exit(1)
	try:
		# CSV を一度読み、日付列があれば検出して扱う
		df = pd.read_csv(args.csv)
		# 日付列候補を順に試す
		date_col = None
		candidates = ["Date", "date", "DATE", "日付", "day", "ds"]
		for c in candidates:
			if c in df.columns:
				dates_try = pd.to_datetime(df[c], errors="coerce")
				if dates_try.notna().sum() > 0:
					date_col = c
					break
		if date_col is None:
			# 先頭列を試す
			try:
				dates_try = pd.to_datetime(df.iloc[:, 0], errors="coerce")
				if dates_try.notna().sum() > 0:
					date_col = df.columns[0]
			except Exception:
				date_col = None

		if args.col_a not in df.columns:
			raise KeyError(f"Column '{args.col_a}' not found in CSV. Available columns: {list(df.columns)}")
		if args.col_b not in df.columns:
			raise KeyError(f"Column '{args.col_b}' not found in CSV. Available columns: {list(df.columns)}")

		series_a = df[args.col_a].dropna().values.astype(float)
		series_b = df[args.col_b].dropna().values.astype(float)
		dates = None
		if date_col is not None:
			dates = pd.to_datetime(df[date_col]).values
	except Exception as e:
		print(f"Error loading CSV: {e}", file=sys.stderr)
		sys.exit(1)
else:
	# ダミーデータ
	np.random.seed(0)
	length = 400
	x = np.arange(length)
	series_a = np.sin(x / 25) * 1000 + 3000 + np.random.normal(0, 80, length)
	series_b = np.cos((x - 40) / 30) * 800 + 3200 + np.random.normal(0, 70, length)

# 両シリーズの長さを合わせる（CSV の場合など）
min_len = min(series_a.size, series_b.size)
series_a = series_a[:min_len]
series_b = series_b[:min_len]
length = min_len
x = np.arange(length)

# 日付があれば年情報を作る（CSV 読み込み時に `dates` が設定されている）
dates_arr = None
years = None
colors_map = {}
last_vline = None
if 'dates' in locals() and dates is not None:
	try:
		dates_arr = np.array(dates)[:length]
		years = np.array([pd.Timestamp(d).year for d in dates_arr])
		unique_years = np.unique(years)
		cmap = plt.get_cmap('tab10')
		colors_map = {y: cmap(i % cmap.N) for i, y in enumerate(unique_years)}
		prev_year = int(years[0])
	except Exception:
		dates_arr = None
		years = None

a_norm = normalize(series_a)
b_norm = normalize(series_b)

frames = 90            # 中間フレーム数
easing = lambda r: 0.5 - 0.5 * np.cos(np.pi * r)  # cosine ease (0→1)

fig, ax = plt.subplots(figsize=(10,4))
ax.set_xlim(0, length-1)
ax.set_ylim(-0.05, 1.05)
line, = ax.plot([], [], lw=2)
title = ax.text(0.5, 1.05, "", ha="center", va="bottom", transform=ax.transAxes, fontsize=14)

# 見やすくするための軸ラベルと年ラベル（もし日付があれば）
ax.set_ylabel('Normalized value (0–1)')
if years is not None:
	try:
		tick_idxs = [0] + [i for i in range(1, len(years)) if years[i] != years[i-1]]
		tick_labels = [str(years[i]) for i in tick_idxs]
		ax.set_xticks(tick_idxs)
		ax.set_xticklabels(tick_labels, rotation=45, ha='right')
		ax.set_xlabel('Year')
	except Exception:
		ax.set_xlabel('Time (index)')
else:
	ax.set_xlabel('Time (index)')

# 凡例で元の列名を示す（1行のみの凡例）
try:
	ax.legend([line], [f"{args.col_a} → {args.col_b}"], loc='upper right')
except Exception:
	pass

# 出力ファイル名決定（後で writer によって拡張子を調整する）
out_fname = args.out if args.out else ("morph_" + (os.path.splitext(os.path.basename(args.csv))[0] if args.csv else "a_to_b") + ".mp4")

# --- 変更: ffmpeg の有無を確認し、なければ PillowWriter にフォールバック ---
def find_ffmpeg():
	# matplotlib の設定で既にパスが指定されていればそれを使う
	ffmpeg_rc = plt.rcParams.get("animation.ffmpeg_path", None)
	if ffmpeg_rc and os.path.isfile(ffmpeg_rc):
		return ffmpeg_rc
	# PATH 上に ffmpeg があればそちらを使う
	ff = shutil.which("ffmpeg")
	if ff:
		return ff
	# Windows の場合に .exe の指定を探す（which で拾えないケースは稀）
	ff_exe = shutil.which("ffmpeg.exe")
	if ff_exe:
		return ff_exe
	return None

ffmpeg_path = find_ffmpeg()
if ffmpeg_path:
	writer = FFMpegWriter(fps=30, metadata={'artist': 'TemporalMorph'}, bitrate=1800)
else:
	# ffmpeg が見つからないので GIF 出力にフォールバック
	print("ffmpeg not found in PATH. Falling back to GIF output using PillowWriter.")
	# もし拡張子が .mp4 のままなら .gif に変更
	if out_fname.lower().endswith(".mp4"):
		out_fname = out_fname[:-4] + ".gif"
	writer = PillowWriter(fps=30)

# writer.saving を安全に実行し、FileNotFoundError 等を親切に扱う
try:
	# 追加: 前フレームの fill アーティスト参照を保持
	last_fill = None
	with writer.saving(fig, out_fname, dpi=120):
		for f in range(frames+1):
			r = f / frames
			alpha = easing(r)
			morph = (1 - alpha) * a_norm + alpha * b_norm
			line.set_data(x, morph)
			# 年情報があればその年に応じて色・タイトル・垂直線を更新
			color = "#1f77b4"
			if years is not None:
				cur_idx = int(r * (length - 1))
				cur_year = int(years[cur_idx])
				color = colors_map.get(cur_year, color)
				line.set_color(color)
				title.set_text(f"A→B morph  α={alpha:.2f}  Year={cur_year}")
				# 垂直線を年に合わせて更新（前回のラインを削除）
				if last_vline is not None:
					try:
						last_vline.remove()
					except Exception:
						pass
				last_vline = ax.axvline(cur_idx, color=color, alpha=0.6, lw=1)
			else:
				title.set_text(f"A→B morph  α={alpha:.2f}")
			# 修正: ArtistList を直接操作せず、前回の fill オブジェクトを remove() する
			if last_fill is not None:
				try:
					last_fill.remove()
				except Exception:
					# 削除に失敗しても続行
					pass
			last_fill = ax.fill_between(x, morph, 0, alpha=0.15, color=color)
			# 明示的に描画を更新してからフレームを grab する
			fig.canvas.draw()
			writer.grab_frame()
except FileNotFoundError as e:
	print("Animation writer failed to start. Ensure ffmpeg is installed and on your PATH.", file=sys.stderr)
	print("Download ffmpeg from https://ffmpeg.org/ and add the ffmpeg executable to PATH, or install pillow and let the script produce a GIF.", file=sys.stderr)
	sys.exit(1)