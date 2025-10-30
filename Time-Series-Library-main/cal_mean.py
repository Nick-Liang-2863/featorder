import re
import numpy as np
def read_last_five_metrics(file_path,label):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            # 读取所有非空行
            lines = [line.strip() for line in file if line.strip()]
            
            # 获取最后五行（不足五行则取所有）
            last_five = lines[-5:] if len(lines) >= 5 else lines
            
            # 定义正则表达式匹配模式：提取mse和mae后的数值
            # 模式解释：匹配 "mse: " 后的数字（支持整数/浮点数），再匹配 "mae: " 后的数字
            if label=='regression':
                pattern1 = r'.*mae:(\d+\.?\d*)'
                pattern2=r'.*corr:(\d+\.?\d*)'
            elif label=='classification':
                pattern1 = r'.*accuracy:(\d+\.?\d*)'
                pattern2=r'.*auc:(\d+\.?\d*)'
            metrics = []
            for line in last_five:
                match = re.match(pattern1, line)
                if match:
                    # 提取两组数值并转换为float
                    a = float(match.group(1))
                else:
                    print(f"警告：行 '{line}' 格式不匹配，已跳过")
                match=re.match(pattern2,line)
                if match:
                    b=float(match.group(1))
                else:
                    print(f"警告：行 '{line}' 格式不匹配，已跳过")
                metrics.append({"a": a,"b":b})
            return metrics
            
    except FileNotFoundError:
        print(f"错误：文件 '{file_path}' 不存在")
        return []
    except Exception as e:
        print(f"读取文件时发生错误：{e}")
        return []
def avg_flu(x):
    avg=np.mean(x)
    # flu=max(np.max(x)-avg,avg-np.min(x))
    flu=np.std(x)
    return avg,flu
# 使用示例
label='regression'
task='IQ'
if label=='classification':
    file_path = "./result_classification.txt"  # 替换为你的文件路径
# elif task=='age':
#     file_path="./result_age.txt"
else: file_path="./result_regression.txt"
result = read_last_five_metrics(file_path,label)
print("最后五行的a和b数值：")
a=[]
b=[]
for item in result:
    a.append(item['a'])
    b.append(item['b'])
a=np.array(a)
b=np.array(b)
a_avg,a_flu=avg_flu(a)
b_avg,b_flu=avg_flu(b)
print(f'a:{a_avg:.4f}±{a_flu:.4f}; b:{b_avg:.4f}±{b_flu:.4f}')