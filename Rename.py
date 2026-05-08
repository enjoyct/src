import os

# ===== 修改这里 =====
folder_path = r"C:/Users/lenovo/Desktop/硝酸盐_B8-B11/B11"   # 改成你的文件夹路径
prefix = "UV-A0-B11-D"
# ====================

files = os.listdir(folder_path)

# 只处理文件（不处理子文件夹）
files = [f for f in files if os.path.isfile(os.path.join(folder_path, f))]

files.sort()  # 排序

for index, filename in enumerate(files, start=1):
    old_path = os.path.join(folder_path, filename)

    # 获取文件后缀
    file_ext = os.path.splitext(filename)[1]

    # 不带前导0
    new_name = f"{prefix}{index}{file_ext}"
    new_path = os.path.join(folder_path, new_name)

    os.rename(old_path, new_path)

print("重命名完成！")