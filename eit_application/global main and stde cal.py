import os
import re
import json
import numpy as np
import csv
from tkinter import Tk, filedialog, messagebox

# ---------- 工具：去注释 JSON ----------
def clean_json_text(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)  # 块注释
    text = re.sub(r"(^|\s)//.*?$", "", text, flags=re.M)  # 行/行尾注释
    return text

def load_json_with_comments(filepath, encoding="utf-8"):
    with open(filepath, "r", encoding=encoding) as f:
        raw = f.read()
    cleaned = clean_json_text(raw)
    return json.loads(cleaned)

# ---------- 提取：固定列切片(0-15) ----------
def extract_voltage_array_flat(data, kind="array_real", meas_index=0, col_slice=(0, 16)):
    meas = data["meas"][meas_index]
    array = meas["voltage"][kind]
    matrix = np.array(array)
    n_rows, n_cols = matrix.shape
    start, end = col_slice
    if not (0 <= start < end <= n_cols):
        raise ValueError(f"col_slice {col_slice} out of bounds [0,{n_cols}).")
    matrix = matrix[:, start:end]  # 固定响应列
    return matrix.flatten()

# ---------- 统计 ----------
def stats_mean_std(x, ddof=0):
    x = np.asarray(x)
    x = np.abs(x)  #取绝对值  如果＃掉就是计算正常的
    n = x.size
    if n == 0:
        return (np.nan, np.nan, 0)
    mean = float(np.mean(x))
    std  = float(np.std(x, ddof=ddof))
    return (mean, std, n)

# ---------- 主流程 ----------
FRAME_PATTERN = re.compile(r"^Frame(\d+)\.json$", re.IGNORECASE)

def should_take_file(filename, start_idx=20, end_idx=49):
    m = FRAME_PATTERN.match(filename)
    if not m:
        return False
    idx = int(m.group(1))
    return start_idx <= idx <= end_idx

def process_folder(folder_path,
                   kind="array_real",
                   col_slice=(0,16),
                   start_idx=20,
                   end_idx=49,
                   ddof=0,
                   float_format="{:.6g}"):
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(".json")]
    target_files = [f for f in files if should_take_file(f, start_idx, end_idx)]
    target_files.sort(key=lambda x: int(FRAME_PATTERN.match(x).group(1)) if FRAME_PATTERN.match(x) else 1e9)

    if not target_files:
        raise FileNotFoundError(f"未找到 {start_idx}..{end_idx} 范围内的 Frame*.json。")

    all_values = []

    for fname in target_files:
        fpath = os.path.join(folder_path, fname)
        try:
            data = load_json_with_comments(fpath)
            vec  = extract_voltage_array_flat(data, kind=kind, col_slice=col_slice)
            all_values.append(vec)
        except Exception as e:
            print(f"⚠️ 跳过 {fname}: {e}")

    if not all_values:
        raise RuntimeError("目标范围内的 JSON 均解析失败。")

    all_values = np.concatenate(all_values)  # 拼成一个大数组
    mean, std, n = stats_mean_std(all_values, ddof=ddof)

    out_csv = os.path.join(folder_path, f"abs_global_stats_Frame{start_idx}-{end_idx}_{kind}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frames","cols_used","n_values","mean","std"])
        writer.writeheader()
        writer.writerow({
            "frames": f"{start_idx}-{end_idx}",
            "cols_used": f"{col_slice[0]}-{col_slice[1]-1}",
            "n_values": n,
            "mean": float_format.format(mean),
            "std": float_format.format(std),
        })

    return out_csv, n

# ---------- 主程序入口 ----------
def main():
    Tk().withdraw()
    messagebox.showinfo("选择文件夹", "请选择包含 Frame*.json 的文件夹（只处理 Frame20–49，全局统计）")
    folder = filedialog.askdirectory(title="选择包含 JSON 文件的文件夹")
    if not folder:
        print("❗ 未选择文件夹，程序结束。")
        return

    try:
        out_csv, n = process_folder(
            folder_path=folder,
            kind="array_real",   # 默认处理实部
            col_slice=(0,16),    # 固定响应列 0–15
            start_idx=20,
            end_idx=49
        )
        msg = f"✅ 全局统计完成！\n共处理 {n} 个数据点（Frame20–49 所有响应列）。\nCSV 保存到：\n{out_csv}"
        print(msg)
        messagebox.showinfo("完成", msg)
    except Exception as e:
        print(f"❌ 出错：{e}")
        messagebox.showerror("错误", str(e))

if __name__ == "__main__":
    main()