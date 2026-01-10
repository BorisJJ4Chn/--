import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import soundfile as sf
import os  # 用于获取文件大小，辅助内存判断

# ===================== VS Code 环境配置 =====================
plt.switch_backend('TkAgg')  # 确保plt.show()弹出窗口
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 核心配置（用户自定义） =====================
# 音频文件路径（替换为你的MuseScore导出WAV）
AUDIO_PATH = "audio.wav"
# 自定义分析时间段（秒）：只处理该区间的音频，避免加载全部
START_TIME = 1*60+34   # 分析起始时间（比如从第5秒开始）
END_TIME = 1*60+42     # 分析结束时间（比如到第15秒结束）
# STFT参数（保持高效，避免大窗口占用内存）
FS = 44100         # 采样率（MuseScore默认44100Hz）
NPERSEG = 1024     # 缩小窗口大小（对比2048，内存占用减半，时间精度更高）
NOVERLAP = 768     # 75%重叠率（NPERSEG*3/4）
WINDOW = "hann"

# ===================== 2. 读取音频元数据（不加载全部数据） =====================
# 第一步：获取音频基本信息（时长、采样率、通道数），不加载数据
with sf.SoundFile(AUDIO_PATH) as f:
    total_samples = len(f)       # 音频总采样点数
    sample_rate = f.samplerate  # 采样率
    duration = total_samples / sample_rate  # 音频总时长（秒）
    channels = f.channels       # 通道数
    file_size = os.path.getsize(AUDIO_PATH) / 1024 / 1024  # 文件大小（MB）

# 打印音频信息，辅助判断时间段是否合理
print(f"📄 音频信息：")
print(f"   - 总时长：{duration:.2f} 秒 | 文件大小：{file_size:.2f} MB")
print(f"   - 采样率：{sample_rate} Hz | 通道数：{channels}")

# 校验自定义时间段是否合法
if START_TIME < 0 or END_TIME > duration or START_TIME >= END_TIME:
    raise ValueError(f"❌ 时间段不合法！音频总时长{duration:.2f}秒，请调整START/END_TIME")
print(f"✅ 分析时间段：{START_TIME} ~ {END_TIME} 秒（共{END_TIME-START_TIME:.2f}秒）")

# ===================== 3. 只读取指定时间段的音频数据（核心内存优化） =====================
# 计算时间段对应的采样点范围
start_sample = int(START_TIME * sample_rate)  # 起始采样点
end_sample = int(END_TIME * sample_rate)      # 结束采样点
read_samples = end_sample - start_sample     # 需读取的采样点数

# 第二步：只读取指定采样点范围的数据，而非整个文件
data, _ = sf.read(
    AUDIO_PATH,
    start=start_sample,  # 从指定采样点开始读取
    stop=end_sample,     # 到指定采样点停止
    dtype='float32'      # 用float32（占4字节）替代默认float64（8字节），内存减半
)

# 立体声转单声道（进一步减少内存）
if channels > 1:
    data = data[:, 0]
# 校验采样率一致
assert sample_rate == FS, f"❌ 采样率不一致！音频{sample_rate}Hz vs 设置{FS}Hz"

# 打印读取的数据量，确认内存占用
data_size = data.nbytes / 1024 / 1024  # 读取的数据大小（MB）
print(f"✅ 已读取数据：{read_samples} 采样点 | 内存占用：{data_size:.2f} MB")

# ===================== 4. 对截取的片段做STFT分析（内存友好） =====================
# 计算STFT（仅针对截取的小片段，内存占用大幅降低）
freqs, times, Zxx = signal.stft(
    x=data,
    fs=FS,
    window=WINDOW,
    nperseg=NPERSEG,
    noverlap=NOVERLAP,
    return_onesided=True
)

# 转换为分贝值（避免冗余计算，直接操作数组）
amplitude = np.abs(Zxx)
amplitude[amplitude == 0] = np.finfo(np.float32).eps  # 用float32的极小值，匹配数据类型
Zxx_db = 20 * np.log10(amplitude / np.max(amplitude))

# 释放无用变量，回收内存
del amplitude, data  # 不再需要原始音频数据，立即释放

# ===================== 5. 绘制STFT图谱（时间轴对齐实际音频） =====================
# 修正时间轴：让图谱的时间从START_TIME开始，而非0
times += START_TIME

plt.figure(figsize=(12, 6))  # 缩小画布，减少内存
mesh = plt.pcolormesh(
    times,
    freqs,
    Zxx_db,
    shading='gouraud',
    cmap='viridis',
    vmin=-40,  #  dB范围，避免过暗
    vmax=0     #  dB范围，避免过亮
)

# 标注关键音高（聚焦分析区间）
pitch_freq = {
    "C4 (中央C)": 261.63,
    "A4 (标准音)": 440.00,
    "C5": 523.25
}
for pitch, freq in pitch_freq.items():
    plt.axhline(y=freq, color='red', linestyle='--', alpha=0.5, label=pitch)

# 图表标注（显示实际分析时间段）
plt.colorbar(mesh, label='幅度 (dB)')
plt.title(f'STFT频谱图（分析区间：{START_TIME}~{END_TIME}秒）', fontsize=14)
plt.xlabel('时间 (s)', fontsize=12)
plt.ylabel('频率 (Hz)', fontsize=12)
plt.legend(loc='upper right', fontsize=8)
plt.ylim(0, 2000)  # 聚焦常用音高范围，减少绘图内存
plt.xlim(START_TIME, END_TIME)  # 限定时间轴范围
plt.tight_layout()

# ===================== 6. 输出结果（保存+弹窗） =====================
# 保存图片（按需）
save_path = f"d:\\JJ\\Songs\\喜欢\\stft_analysis_{START_TIME}_{END_TIME}s.png"
plt.savefig(save_path, dpi=200, bbox_inches='tight')  # 降低dpi，减少保存内存
print(f"✅ 频谱图已保存：{save_path}")

# 弹出交互式窗口（VS Code中正常显示）
plt.show()

# 最终释放所有大数组，彻底回收内存
del Zxx, Zxx_db, freqs, times
print("✅ 分析完成，已释放所有内存")