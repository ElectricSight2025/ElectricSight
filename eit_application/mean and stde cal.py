import os
import re
import json
import csv
import numpy as np
from tkinter import Tk, filedialog, messagebox

# ---------- 工具：去注释 JSON ----------
def clean_json_text(text):
    """
    去掉 /* ... */ 块注释与 // 行/行尾注释，得到可解析 JSON 文本。
    """
    import re
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)        # 块注释
    text = re.sub(r"(^|\s)//.*?$", "", text, flags=re.M)      # 行/行尾注释
    return text

def load_json_with_comments(filepath, encoding="utf-8"):
    with open(filepath, "r", encoding=encoding) as f:
        raw = f.read()
    cleaned = clean_json_text(raw)
    return json.loads(cleaned)

# ---------- 提取：固定列切片(0-15) ----------
def extract_voltage_vector(data, kind="array_real", meas_index=0, col_slice=(0, 16)):
    """
    从 data["meas"][meas_index]["voltage"][kind] 提取二维数组，
    仅截取 [start, end) 列（默认 0–15），再展平为 1D（长度=行数*选取列数）。
    注意：不取绝对值，保留正负号。
    """
    meas = data["meas"][meas_index]
    array = meas["voltage"][kind]
    matrix = np.array(array)
    if matrix.ndim != 2:
        raise ValueError(f"'{kind}' is not a 2D array.")
    n_rows, n_cols = matrix.shape
    start, end = col_slice
    if not (0 <= start < end <= n_cols):
        raise ValueError(f"col_slice {col_slice} out of bounds [0,{n_cols}).")
    sub = matrix[:, start:end]            # 只取响应列
    vec = sub.flatten()                   # 展平，长度 = n_rows * (end-start)
    return vec

# ---------- 统计：teamleader 的“向量法” ----------
def compute_mean_and_std_vector_method(frame_vectors, ddof=0):
    """
    frame_vectors: shape [N_frames, N_channels]
    返回:
      mean_abs_scalar : 均压向量绝对值的均值
      std_resid       : raw residuals 的整体 std
    """
    F = np.asarray(frame_vectors)               # [N, M]
    if F.ndim != 2 or F.shape[0] < 1:
        raise ValueError("frame_vectors must be 2D with at least 1 frame.")
    mean_vec = F.mean(axis=0)                   # (1) 每通道平均 -> mean vector
    mean_abs_scalar = float(np.mean(np.abs(mean_vec)))  # (2) 对 mean vector 取绝对值再平均
    resid = F - mean_vec                        # (3) raw residuals (不取 abs)
    std_resid = float(resid.std(ddof=ddof))     # (4) std of raw residuals
    return mean_abs_scalar, std_resid

# ---------- 仅处理 Frame20..Frame49 ----------
FRAME_PATTERN = re.compile(r"^Frame(\d+)\.json$", re.IGNORECASE)

def should_take_file(filename, start_idx=20, end_idx=49):
    m = FRAME_PATTERN.match(filename)
    if not m:
        return False
    idx = int(m.group(1))
    return start_idx <= idx <= end_idx

def process_folder_vector_method(folder_path,
                                 kind="array_real",
                                 col_slice=(0,16),
                                 start_idx=20,
                                 end_idx=49,
                                 ddof=0,
                                 out_name=None):
    """
    读取文件夹中 Frame[start_idx..end_idx].json（含首尾），
    提取响应列，按 teamleader 的向量法计算统计量并输出 CSV。
    """
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(".json")]
    target_files = [f for f in files if should_take_file(f, start_idx, end_idx)]
    target_files.sort(key=lambda x: int(FRAME_PATTERN.match(x).group(1)) if FRAME_PATTERN.match(x) else 1e9)

    if not target_files:
        raise FileNotFoundError(f"未找到 {start_idx}..{end_idx} 范围内的 Frame*.json。")

    frame_vecs = []
    skipped = []

    for fname in target_files:
        fpath = os.path.join(folder_path, fname)
        try:
            data = load_json_with_comments(fpath)
            vec  = extract_voltage_vector(data, kind=kind, col_slice=col_slice)
            frame_vecs.append(vec)
        except Exception as e:
            skipped.append((fname, str(e)))

    if not frame_vecs:
        raise RuntimeError("目标范围内的 JSON 均解析失败。")

    F = np.vstack(frame_vecs)  # [N_frames, N_channels]
    mean_scalar, std_resid = compute_mean_and_std_vector_method(F, ddof=ddof)

    n_frames, n_channels = F.shape
    n_values_total = n_frames * n_channels

    # 输出 CSV
    if out_name is None:
        out_name = f"vector_stats_Frame{start_idx}-{end_idx}_{kind}.csv"
    out_csv = os.path.join(folder_path, out_name)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frames", "cols_used", "n_frames", "n_channels", "n_values_total",
                "mean_vector_mean", "std_residuals"
            ]
        )
        writer.writeheader()
        writer.writerow({
            "frames": f"{start_idx}-{end_idx}",
            "cols_used": f"{col_slice[0]}-{col_slice[1]-1}",   # 0-15
            "n_frames": n_frames,
            "n_channels": n_channels,                          # 256
            "n_values_total": n_values_total,                  # N*M
            "mean_vector_mean": f"{mean_scalar:.6g}",
            "std_residuals": f"{std_resid:.6g}",
        })

    # 可选：写跳过日志
    log_path = None
    if skipped:
        log_path = os.path.join(folder_path, f"skipped_Frame{start_idx}-{end_idx}_{kind}.log")
        with open(log_path, "w", encoding="utf-8") as f:
            for fname, err in skipped:
                f.write(f"{fname}\t{err}\n")

    return out_csv, log_path, skipped, (n_frames, n_channels)

# ---------- 主程序入口 ----------
def main():
    # 选择文件夹
    Tk().withdraw()
    messagebox.showinfo("选择文件夹", "请选择包含 Frame*.json 的文件夹（只处理 Frame20–49，向量法统计）")
    folder = filedialog.askdirectory(title="选择包含 JSON 文件的文件夹")
    if not folder:
        print("❗ 未选择文件夹，程序结束。")
        return

    try:
        out_csv, log_path, skipped, shape = process_folder_vector_method(
            folder_path=folder,
            kind="array_real",    # 处理实部；若要虚部改成 "array_imag"
            col_slice=(0,16),     # 固定响应列 0–15
            start_idx=20,
            end_idx=49,
            ddof=0,               # 团队若需要“样本标准差”，改为 ddof=1
            out_name=None         # 自定义文件名可改成 "your_name.csv"
        )
        n_frames, n_channels = shape
        msg = (
            f"✅ 统计完成！\n"
            f"帧范围：Frame20–Frame49（实际读到 {n_frames} 帧）\n"
            f"通道数：{n_channels}（响应列 0–15 × 行数 16）\n"
            f"CSV 保存到：\n{out_csv}"
        )
        if skipped:
            msg += f"\n\n⚠️ 有 {len(skipped)} 个文件被跳过（详见同目录 log）。"
        print(msg)
        messagebox.showinfo("完成", msg)
    except Exception as e:
        print(f"❌ 出错：{e}")
        messagebox.showerror("错误", str(e))

if __name__ == "__main__":
    main()

