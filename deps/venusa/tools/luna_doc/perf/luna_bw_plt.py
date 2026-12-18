import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
import re 
import sys 

# 设置美观的样式
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def plot_bandwidth_comparison(copy_sizes, bandwidth_data, figsize=(14, 8)):
    """绘制带宽比较图"""
    fig, ax = plt.subplots(figsize=figsize)
    
    # 定义颜色方案
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3F7CAC']
    markers = ['o', 's', '^', 'D', 'v']
    colors = []
    for i in range(len(bandwidth_data)):
        colors.append(plt.cm.tab10(i))
    
    # 绘制每种拷贝方式的折线
    for i, (method, bandwidths) in enumerate(bandwidth_data.items()):
        marker = markers[i%len(markers)]
        if method.startswith("luna_gpdma"):
            marker = markers[0]
        if method.startswith("luna_memcpy"):
            marker = markers[1]
        if method.startswith("cpu_memcpy"):
            marker = markers[2] 
        line = ax.plot(copy_sizes, bandwidths, 
                      color=colors[i%len(colors)], 
                      marker=marker,
                      markersize=4,
                      linewidth=1,
                      alpha=0.8,
                      label=method)[0]
        
        # 在折线上标注带宽值
        # for j, (size, bw) in enumerate(zip(copy_sizes, bandwidths)):
        #     # 只标注部分关键点，避免太拥挤
        #     if j % 2 == 0 or j == len(copy_sizes)-1:
        #         ax.annotate(f'{bw}', 
        #                    xy=(size, bw), 
        #                    xytext=(5, 5 if i % 2 == 0 else -15),  # 交替上下显示
        #                    textcoords='offset points',
        #                    fontsize=4,
        #                    bbox=dict(boxstyle='round,pad=0.3', facecolor=colors[i%len(colors)], alpha=0.2),
        #                    arrowprops=dict(arrowstyle='->', color=colors[i%len(colors)], alpha=0.6))
        
    # 设置横轴为对数尺度（因为字节数跨度大）
    #ax.set_xscale('log')
    
    def format_bytes(x, pos):
        """格式化字节显示"""
        if x >= 1048576:  # 1MB
            return f'{x/1048576:.0f}MB'
        elif x >= 1024:   # 1KB
            return f'{x/1024:.0f}KB'
        else:
            return f'{x:.0f}B'

    def format_bandwidth(x, pos):
        """格式化带宽显示"""
        return f'{x:.0f}Mb/s'

    # 格式化坐标轴
    ax.xaxis.set_major_formatter(FuncFormatter(format_bytes))
    ax.yaxis.set_major_formatter(FuncFormatter(format_bandwidth))
    
    # 设置标题和标签
    ax.set_title('芯片不同拷贝方式的带宽对比', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('拷贝字节数', fontsize=12, labelpad=10)
    ax.set_ylabel('拷贝带宽 (Mb/s)', fontsize=12, labelpad=10)

    # 设置图例
    ax.legend(loc='upper right', fancybox=True, shadow=True, fontsize=11)
    
    # 美化网格和边框
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # 设置背景色
    ax.set_facecolor('#f8f9fa')
    
    # 添加性能分析注释
    # ax.text(0.02, 0.98, '性能分析:\n• 零拷贝效率最高\n• DMA适合大数据量\n• 小数据量差异明显', 
    #         transform=ax.transAxes, fontsize=10, verticalalignment='top',
    #         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    return fig, ax


def create_bandwidth_table(copy_sizes, bandwidth_data, title='芯片拷贝带宽数据详情'):
    """创建带宽数据表格"""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')
    
    def format_bytes(x, pos):
        """格式化字节显示"""
        if x >= 1048576:  # 1MB
            return f'{x/1048576:.0f}MB'
        elif x >= 1024:   # 1KB
            return f'{x/1024:.0f}KB'
        else:
            return f'{x:.0f}B'
        
    # 准备表格数据
    table_data = [['拷贝大小/拷贝带宽(Mb/s)'] + [format_bytes(size, None) for size in copy_sizes]]
    
    for method, bandwidths in bandwidth_data.items():
        row = [method] + [f'{bw}' for bw in bandwidths]
        table_data.append(row)
    
    # 创建表格
    table = ax.table(cellText=table_data,
                    loc='center',
                    cellLoc='center',
                    colWidths=[0.15] + [0.85/len(copy_sizes)] * len(copy_sizes))
    
    # 设置表格样式
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    
    # 设置标题行样式
    for i in range(len(table_data[0])):
        table[(0, i)].set_facecolor('#4C72B0')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # 设置方法列样式
    for i in range(1, len(table_data)):
        table[(i, 0)].set_facecolor('#F5F5F5')
        table[(i, 0)].set_text_props(weight='bold')
    
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig, ax

def load_bw_data(log_path):
    results = {}
    with open(log_path, 'r', encoding='utf-8') as file:
        lines = file.readlines()
        type = ''
        for line in lines:
            line = line.strip()
            line = line.strip('DBG:')
            if line.startswith('#') or line == '':
                continue
            #********************************luna_gpdma_ch0_psram2share*********************************** 
            if line.startswith('****'):
                type = line.strip('*')
            # if type == 'cpu_memcpy_share2psram':
            #     print(type, line)
            if type != '':
                #DBG:flag:0, single_test_size:327680 Byte, speed:91 MB/100MClk || 273 MB/300MClk
                pattern1 = r"flag:(-*\d+), single_test_size:(\d+) Byte, speed:(\d+) MB/100MClk \|\| (\d+) MB/300MClk"
                match1 = re.search(pattern1, line)       
                if match1 != None:
                    flag = int(match1.group(1))
                    single_test_size = int(match1.group(2))
                    speed_100 = int(match1.group(3))
                    speed_300 = int(match1.group(4))
                    #print(type, flag, single_test_size, speed_100, speed_300)
                    if type not in results:
                        results[type] = []
                    results[type].append({
                        'type': type,
                        #'flag': flag,
                        'single_test_size': single_test_size,
                        'speed_100': speed_100,
                        'speed_300': speed_300
                    })
    return results

def save_csv_data(data, path, cpu_freq=400):
    with open(path, 'w', encoding='utf-8') as file:
        file.write('type, size, bw(M/s)\n')
        for type in data:
            for item in data[type]:
                single_test_size = item['single_test_size']
                speed_100 = item['speed_100'] * cpu_freq / 100
                file.write(f'{type},{single_test_size},{speed_100}\n')
            file.write('\n')

def create_bandwidth_data(data, cpu_freq=400):
    """收集数据"""
    copy_sizes = None
    bandwidth_data = {}
    for idx, type in enumerate(data):
        if type.find("ch0") > 0:
            continue
        tdata = data[type]
        d_single_test_size = [x['single_test_size'] for x in tdata]
        d_speed_100 = [x['speed_100'] for x in tdata]
        d_single_test_size = np.array(d_single_test_size)
        d_speed_100 = np.array(d_speed_100)
        d_speed_100 = d_speed_100[::-1]
        d_single_test_size = d_single_test_size[::-1]
        if copy_sizes == None:
            print(type, d_single_test_size.tolist())
            copy_sizes = d_single_test_size.tolist()
        else:
            assert np.array_equal(copy_sizes, d_single_test_size.tolist()), f"不同类型数据的single_test_size不一致, type:{type}, copy_sizes:{str(copy_sizes)}, d_single_test_size:{str(d_single_test_size.tolist())}"
        bandwidth_data[type] =  (d_speed_100*cpu_freq/100.0).tolist()

    return copy_sizes, bandwidth_data

def main():
    """主函数"""
    log_path = sys.argv[1]
    for cpu_freq in [300, 400]:
        """加载数据"""
        data = load_bw_data(log_path)
        save_csv_data(data, f'bandwidth_data_{cpu_freq}Mhz.csv', cpu_freq=cpu_freq)
        """创建带宽数据"""
        copy_sizes, bandwidth_data = create_bandwidth_data(data, cpu_freq=cpu_freq)
        """绘制图标"""
        fig1, ax1 = plot_bandwidth_comparison(copy_sizes, bandwidth_data)
        #plt.show()
        fig3, ax3 = create_bandwidth_table(copy_sizes, bandwidth_data)
        #plt.show()
        """保存图表"""
        fig1.savefig(f'bandwidth_comparison_{cpu_freq}Mhz.png', dpi=300, bbox_inches='tight')
        fig3.savefig(f'bandwidth_table_{cpu_freq}Mhz.png', dpi=300, bbox_inches='tight')
        
    
if __name__ == '__main__':
    main()
