#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据预处理运行脚本
"""

import os
import sys

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from unify_dataset_format import DatasetUnifier

def main():
    """主运行函数"""
    print("数据预处理工具启动...")
    print("当前工作目录:", os.getcwd())
    
    # 创建统一器实例
    unifier = DatasetUnifier(base_path="../data")
    
    # 运行格式统一
    try:
        unifier.run()
        print("\n[SUCCESS] 数据预处理完成!")
    except Exception as e:
        print(f"\n[ERROR] 处理过程中出现错误: {e}")
        print("请检查数据集文件是否存在且格式正确。")

if __name__ == "__main__":
    main()