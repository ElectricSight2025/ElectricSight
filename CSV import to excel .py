import pandas as pd
from tkinter import Tk, filedialog
import os

# 创建文件选择窗口
def select_csv_file():
    root = Tk()
    root.withdraw()  # 隐藏主窗口
    file_path = filedialog.askopenfilename(
        title="选择CSV文件", 
        filetypes=[("CSV文件", "*.csv")]
    )
    return file_path

# 创建文件夹选择窗口
def select_save_folder():
    root = Tk()
    root.withdraw()  # 隐藏主窗口
    folder_path = filedialog.askdirectory(title="选择保存Excel的文件夹")
    return folder_path

# 主函数：选择文件并保存到Excel
def csv_to_excel():
    # 选择CSV文件
    csv_file = select_csv_file()
    if not csv_file:
        print("未选择任何CSV文件")
        return
    
    # 选择保存路径
    save_folder = select_save_folder()
    if not save_folder:
        print("未选择保存的文件夹")
        return
    
    # 读取CSV数据
    try:
        data = pd.read_csv(csv_file)
    except Exception as e:
        print(f"CSV文件读取失败: {e}")
        return
    
    # 构建Excel文件路径
    excel_filename = os.path.splitext(os.path.basename(csv_file))[0] + ".xlsx"
    excel_path = os.path.join(save_folder, excel_filename)
    
    # 保存到Excel
    data.to_excel(excel_path, index=False)
    print(f"成功将数据导入到: {excel_path}")

# 执行主函数
if __name__ == "__main__":
    csv_to_excel()
