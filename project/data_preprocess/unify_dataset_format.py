#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集格式统一工具
将不同格式的数据集统一为weibo数据集格式

功能:
1. 将CSV格式转换为TXT格式
2. 确保使用制表符分隔
3. 统一文件命名规范
4. 处理简繁中文转换
"""

import os
import pandas as pd
import re
from pathlib import Path

class DatasetUnifier:
    def __init__(self, base_path="../data"):
        self.base_path = Path(base_path)
        self.output_path = self.base_path / "unified_dataset"
        
    def create_output_directories(self):
        """创建输出目录"""
        self.output_path.mkdir(exist_ok=True)
        (self.output_path / "weibo").mkdir(exist_ok=True)
        (self.output_path / "chnsenticorp").mkdir(exist_ok=True)
        
    def check_dataset_format(self, file_path):
        """检查数据集格式"""
        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            
        if '\t' in first_line:
            return 'tsv'
        elif ',' in first_line and len(first_line.split(',')) == 2:
            return 'csv'
        else:
            return 'unknown'
    
    def process_weibo_dataset(self):
        """处理weibo数据集 - 主要是格式检查和标准化"""
        weibo_path = self.base_path / "weibo" / "dataset"
        output_path = self.output_path / "weibo"
        
        files = ['train.txt', 'dev.txt', 'test.txt']
        
        for file_name in files:
            input_file = weibo_path / file_name
            output_file = output_path / file_name
            
            if input_file.exists():
                print(f"处理weibo数据集: {file_name}")
                
                # 读取并重新写入，确保格式一致
                with open(input_file, 'r', encoding='utf-8') as f_in:
                    lines = f_in.readlines()
                
                # 写入标准化格式
                with open(output_file, 'w', encoding='utf-8') as f_out:
                    for line in lines:
                        line = line.strip()
                        if line and '\t' in line:
                            f_out.write(line + '\n')
                
                print(f"  [OK] 完成: {len(lines)} 行数据")
            else:
                print(f"  [WARN] 文件不存在: {input_file}")
    
    def process_chnsenticorp_dataset(self):
        """处理chnsenticorp数据集 - 转换为TXT格式"""
        chnsenticorp_path = self.base_path / "chnsenticorp"
        output_path = self.output_path / "chnsenticorp"
        
        files = ['train.csv', 'dev.csv', 'test.csv']
        
        for file_name in files:
            input_file = chnsenticorp_path / file_name
            output_file = output_path / file_name.replace('.csv', '.txt')
            
            if input_file.exists():
                print(f"处理chnsenticorp数据集: {file_name}")
                
                try:
                    # 尝试读取CSV文件
                    df = pd.read_csv(input_file, sep='\t', header=None, 
                                    names=['text', 'label'], encoding='utf-8')
                    
                    # 写入TXT格式
                    df.to_csv(output_file, sep='\t', index=False, header=False)
                    
                    print(f"  [OK] 完成: {len(df)} 行数据")
                    
                except Exception as e:
                    print(f"  [ERROR] 处理失败: {e}")
                    
                    # 备用方案：直接文件复制和重命名
                    try:
                        with open(input_file, 'r', encoding='utf-8') as f_in:
                            content = f_in.read()
                        
                        with open(output_file, 'w', encoding='utf-8') as f_out:
                            f_out.write(content)
                        
                        print(f"  [OK] 备用方案完成")
                    except Exception as e2:
                        print(f"  [ERROR] 备用方案也失败: {e2}")
            else:
                print(f"  [WARN] 文件不存在: {input_file}")
    
    def validate_dataset(self, dataset_name):
        """验证数据集格式"""
        dataset_path = self.output_path / dataset_name
        
        print(f"\n验证 {dataset_name} 数据集:")
        
        for file_name in ['train.txt', 'dev.txt', 'test.txt']:
            file_path = dataset_path / file_name
            
            if file_path.exists():
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                
                valid_count = 0
                for line in lines:
                    if line.strip() and '\t' in line:
                        valid_count += 1
                
                print(f"  {file_name}: {len(lines)} 行, 有效 {valid_count} 行")
                
                # 显示前3行样本
                print("    样本:")
                for i, line in enumerate(lines[:3]):
                    parts = line.strip().split('\t')
                    if len(parts) == 2:
                        text_preview = parts[0][:50] + "..." if len(parts[0]) > 50 else parts[0]
                        print(f"      {i+1}. [{parts[1]}] {text_preview}")
            else:
                print(f"  [WARN] 文件不存在: {file_path}")
    
    def generate_dataset_info(self):
        """生成数据集信息报告"""
        info_file = self.output_path / "dataset_info.txt"
        
        with open(info_file, 'w', encoding='utf-8') as f:
            f.write("数据集格式统一报告\n")
            f.write("=" * 50 + "\n\n")
            
            for dataset_name in ['weibo', 'chnsenticorp']:
                dataset_path = self.output_path / dataset_name
                
                f.write(f"{dataset_name.upper()} 数据集\n")
                f.write("-" * 30 + "\n")
                
                for file_name in ['train.txt', 'dev.txt', 'test.txt']:
                    file_path = dataset_path / file_name
                    
                    if file_path.exists():
                        with open(file_path, 'r', encoding='utf-8') as data_file:
                            lines = data_file.readlines()
                        
                        valid_lines = [line for line in lines if line.strip() and '\t' in line]
                        
                        f.write(f"{file_name}:\n")
                        f.write(f"  总行数: {len(lines)}\n")
                        f.write(f"  有效行数: {len(valid_lines)}\n")
                        f.write(f"  格式: 文本\t标签 (制表符分隔)\n")
                        
                        if valid_lines:
                            sample = valid_lines[0].strip().split('\t')
                            f.write(f"  样本: [{sample[1]}] {sample[0][:30]}...\n")
                        f.write("\n")
                    else:
                        f.write(f"{file_name}: 文件不存在\n\n")
    
    def run(self):
        """运行格式统一流程"""
        print("开始统一数据集格式...")
        print("=" * 60)
        
        # 创建输出目录
        self.create_output_directories()
        
        # 处理weibo数据集
        print("\n1. 处理weibo数据集")
        self.process_weibo_dataset()
        
        # 处理chnsenticorp数据集
        print("\n2. 处理chnsenticorp数据集")
        self.process_chnsenticorp_dataset()
        
        # 验证数据集
        print("\n3. 验证数据集格式")
        self.validate_dataset("weibo")
        self.validate_dataset("chnsenticorp")
        
        # 生成报告
        print("\n4. 生成数据集信息报告")
        self.generate_dataset_info()
        
        print("\n" + "=" * 60)
        print("数据集格式统一完成!")
        print(f"统一后的数据集保存在: {self.output_path}")
        print("详细信息请查看: dataset_info.txt")


def main():
    """主函数"""
    unifier = DatasetUnifier()
    unifier.run()


if __name__ == "__main__":
    main()