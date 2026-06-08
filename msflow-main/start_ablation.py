"""
快速启动消融实验
优先级最高的任务：验证改进效果

使用方法:
    cd "d:\desktop\新建文件夹 (5)\msflow-main"
    python start_ablation.py
"""

import os
import sys

# 确保在正确的目录
if not os.path.exists('main.py'):
    print("错误: 请在 msflow-main 目录下运行此脚本")
    print("使用: cd \"d:\\desktop\\新建文件夹 (5)\\msflow-main\"")
    sys.exit(1)

print("="*70)
print("GM-Gated-MSFlow 消融实验启动器")
print("="*70)
print("\n优先级最高的任务：验证改进效果")
print("\n将运行 MVTec 5个类别的消融实验 (A0-A5):")
print("  - bottle, capsule, leather, tile, transistor")
print("\n实验配置:")
print("  A0: 基线 MSFlow")
print("  A1: + GMM Prior")
print("  A2: + Attention Gate")
print("  A3: + PALM Loss")
print("  A4: + GMM + Gate")
print("  A5: 完整模型")
print("\n预期结果:")
print("  如果 A5 相比 A0 提升 < 0.5%，需要重新考虑方向")
print("  如果 A5 相比 A0 提升 >= 0.5%，继续完整实验")
print("\n" + "="*70)

input("\n按 Enter 开始运行实验，或 Ctrl+C 取消...")

# 运行消融实验
import subprocess

cmd = [sys.executable, 'run_ablation_quick.py', '--gpu', '0']
result = subprocess.run(cmd)

if result.returncode == 0:
    print("\n实验完成!")
    print("\n下一步:")
    print("  1. 查看结果: python collect_results.py")
    print("  2. 如果改进有效，运行完整实验")
    print("  3. 如果改进无效，重新考虑方向")
else:
    print("\n实验失败，请检查错误信息")