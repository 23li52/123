"""
数据集验证脚本
检查MVTec AD和VisA数据集是否正确配置
"""

import os
import sys

# 项目路径
project_root = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(project_root)

print("="*60)
print("数据集验证")
print("="*60)

# MVTec AD
mvtec_path = os.path.join(parent_dir, 'mvtec_anomaly_detection')
print(f"\n【MVTec AD】")
print(f"路径: {mvtec_path}")
print(f"存在: {os.path.exists(mvtec_path)}")

if os.path.exists(mvtec_path):
    classes = [d for d in os.listdir(mvtec_path) 
               if os.path.isdir(os.path.join(mvtec_path, d)) and not d.startswith('.')]
    print(f"类别数: {len(classes)}")
    print(f"类别: {classes}")
    
    # 检查bottle类别的结构
    bottle_path = os.path.join(mvtec_path, 'bottle')
    if os.path.exists(bottle_path):
        train_path = os.path.join(bottle_path, 'train', 'good')
        test_path = os.path.join(bottle_path, 'test')
        gt_path = os.path.join(bottle_path, 'ground_truth')
        
        train_count = len(os.listdir(train_path)) if os.path.exists(train_path) else 0
        
        test_count = 0
        if os.path.exists(test_path):
            for t in os.listdir(test_path):
                t_dir = os.path.join(test_path, t)
                if os.path.isdir(t_dir):
                    test_count += len(os.listdir(t_dir))
        
        print(f"\n  bottle类别详情:")
        print(f"    训练集(正常): {train_count} 张")
        print(f"    测试集: {test_count} 张")
        print(f"    ground_truth存在: {os.path.exists(gt_path)}")

# VisA
visa_path = os.path.join(parent_dir, 'VisA_20220922')
print(f"\n【VisA】")
print(f"路径: {visa_path}")
print(f"存在: {os.path.exists(visa_path)}")

if os.path.exists(visa_path):
    classes = [d for d in os.listdir(visa_path) 
               if os.path.isdir(os.path.join(visa_path, d)) and not d.startswith('.')]
    print(f"类别数: {len(classes)}")
    print(f"类别: {classes}")
    
    # 检查candle类别的结构
    candle_path = os.path.join(visa_path, 'candle', 'Data', 'Images')
    if os.path.exists(candle_path):
        normal_path = os.path.join(candle_path, 'Normal')
        anomaly_path = os.path.join(candle_path, 'Anomaly')
        
        normal_count = len(os.listdir(normal_path)) if os.path.exists(normal_path) else 0
        anomaly_count = len(os.listdir(anomaly_path)) if os.path.exists(anomaly_path) else 0
        
        print(f"\n  candle类别详情:")
        print(f"    正常图像: {normal_count} 张")
        print(f"    异常图像: {anomaly_count} 张")
        print(f"    训练集(80%正常): {int(normal_count * 0.8)} 张")
        print(f"    测试集(20%正常+异常): {int(normal_count * 0.2) + anomaly_count} 张")

print("\n" + "="*60)
print("验证完成")
print("="*60)

# 测试数据加载
print("\n测试数据加载...")
try:
    sys.path.insert(0, project_root)
    import default as c
    
    # 测试MVTec
    c.dataset = 'mvtec'
    c.class_name = 'bottle'
    c.data_path = mvtec_path
    from datasets import MVTecDataset
    
    train_set = MVTecDataset(c, is_train=True)
    test_set = MVTecDataset(c, is_train=False)
    
    print(f"\nMVTec bottle加载成功:")
    print(f"  训练集: {len(train_set)} 张")
    print(f"  测试集: {len(test_set)} 张")
    
    # 测试VisA
    c.dataset = 'visa'
    c.class_name = 'candle'
    c.data_path = visa_path
    from datasets import VisADataset
    
    train_set = VisADataset(c, is_train=True)
    test_set = VisADataset(c, is_train=False)
    
    print(f"\nVisA candle加载成功:")
    print(f"  训练集: {len(train_set)} 张")
    print(f"  测试集: {len(test_set)} 张")
    
    print("\n✓ 所有数据集验证通过!")
    
except Exception as e:
    print(f"加载失败: {e}")
    import traceback
    traceback.print_exc()
