import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import soundfile as sf
import os  # 用于获取文件大小，辅助内存判断
from scipy.signal import find_peaks
import sounddevice as sd  # 用于音频播放
import librosa  # 用于CQT变换

# ===================== VS Code 环境配置 =====================
plt.switch_backend('TkAgg')  # 确保plt.show()弹出窗口
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 核心配置（用户自定义） =====================
# 音频文件路径（替换为你的MuseScore导出WAV）
AUDIO_PATH = "audio.wav"
# 自定义分析时间段（秒）：只处理该区间的音频，避免加载全部
START_TIME = 1*60+27   # 分析起始时间（比如从第5秒开始）
END_TIME = 1*60+35     # 分析结束时间（比如到第15秒结束）
# STFT参数（保持高效，避免大窗口占用内存）
FS = 44100         # 采样率（MuseScore默认44100Hz）
NPERSEG = 1024     # 窗口大小
NOVERLAP = NPERSEG * 3 // 4  # 75%重叠率（NPERSEG*3/4）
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

# 保存原始音频数据，用于播放
original_data = data.copy()

# 立体声转单声道（进一步减少内存）
if channels > 1:
    data = data[:, 0]
# 校验采样率一致
assert sample_rate == FS, f"❌ 采样率不一致！音频{sample_rate}Hz vs 设置{FS}Hz"

# 打印读取的数据量，确认内存占用
data_size = data.nbytes / 1024 / 1024  # 读取的数据大小（MB）
print(f"✅ 已读取数据：{read_samples} 采样点 | 内存占用：{data_size:.2f} MB")

# 音频播放控制变量
current_playback = None
playback_start = 0
playback_end = 0

# ===================== 4. 对截取的片段做CQT分析（音乐分析更友好） =====================
# 计算CQT（Constant-Q Transform，精度更高）
print("🔄 计算CQT变换...")
# 计算合适的参数
fmin = librosa.note_to_hz('C2')  # 最低频率从C2开始
bins_per_octave = 24  # 每个八度24个bin，提高频率分辨率
max_bins = 5 * bins_per_octave
print(f"   - 计算得到的最大bin数量: {max_bins}")

# 使用CQT变换
C = librosa.cqt(
    y=data,
    sr=FS,
    hop_length=NPERSEG - NOVERLAP,  # 与原STFT保持一致的 hop length
    n_bins=max_bins,  # 根据Nyquist频率计算的最大bin数量
    bins_per_octave=bins_per_octave,  # 每个八度24个bin，提高频率分辨率
    fmin=fmin  # 最低频率从C2开始
)

# 获取CQT的频率轴和时间轴
freqs = librosa.cqt_frequencies(
    n_bins=max_bins,
    fmin=fmin,
    bins_per_octave=bins_per_octave
)
times = librosa.times_like(C, sr=FS, hop_length=NPERSEG - NOVERLAP)

# 转换为分贝值
amplitude = np.abs(C)
amplitude[amplitude == 0] = np.finfo(np.float32).eps
Zxx_db = 20 * np.log10(amplitude / np.max(amplitude))

# 释放无用变量，回收内存
del amplitude, data, C  # 不再需要原始数据和CQT结果，立即释放
print(f"✅ CQT变换完成：")
print(f"   - 频率bin数量: {len(freqs)}")
print(f"   - 时间点数量: {len(times)}")

# ===================== 5. 音高识别功能 =====================
# 创建完整的音高频率映射表（基于十二平均律）
def create_pitch_map():
    # 十二平均律：A4 = 440Hz
    pitch_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    pitch_map = {}
    
    # 生成从C2到B6的音高
    for octave in range(2, 7):
        for i, name in enumerate(pitch_names):
            # 计算与A4的半音差
            pitch_map[librosa.note_to_hz(f"{name}{octave}")] = f"{name}{octave}"
    
    return pitch_map

# 谐波分析函数
def analyze_harmonics(freq, spectrum, freqs, max_harmonics=5, threshold=0.1):
    """分析给定频率的谐波"""
    harmonics = []
    for i in range(2, max_harmonics + 1):
        harmonic_freq = freq * i
        # 找到谐波频率对应的索引
        if harmonic_freq > freqs[-1]:
            break
        idx = np.argmin(np.abs(freqs - harmonic_freq))
        # 检查谐波的幅度
        amp = spectrum[idx]
        if amp > threshold:
            harmonics.append((harmonic_freq, amp))
    return harmonics

# 峰值检测函数
def detect_peaks(spectrum, freqs, threshold=0.2, distance=10, prominence=0.1):
    # 将分贝值转换回线性幅度
    linear_amp = 10 ** (spectrum / 20)
    # 归一化
    linear_amp /= np.max(linear_amp)
    # 检测峰值（添加prominence参数，检测更显著的峰值）
    peaks, properties = find_peaks(
        linear_amp, 
        height=threshold, 
        distance=distance,
        prominence=prominence
    )
    # 获取峰值频率、幅度和显著度
    peak_freqs = freqs[peaks]
    peak_amps = properties['peak_heights']
    peak_prominences = properties['prominences']
    
    # 结合谐波信息，增强峰值的可信度
    peak_scores = []
    for i, (freq, amp, prominence) in enumerate(zip(peak_freqs, peak_amps, peak_prominences)):
        # 分析谐波
        harmonics = analyze_harmonics(freq, linear_amp, freqs)
        # 计算峰值得分（基础得分 + 谐波得分）
        base_score = amp * prominence
        harmonic_score = sum(h[1] for h in harmonics) * 0.3  # 谐波得分权重为30%
        total_score = base_score + harmonic_score
        peak_scores.append(total_score)
    
    # 按得分排序，返回前6个最强的峰值
    sorted_indices = np.argsort(peak_scores)[::-1]
    top_peaks = [(peak_freqs[i], peak_amps[i]) for i in sorted_indices[:6]]
    return top_peaks

# 创建音高映射表
pitch_map = create_pitch_map()

# ===================== 5.2 窗口向量生成函数 =====================
def create_window_vector(window_half_length, distribution='exponential'):
    """创建窗口向量，用于与概率向量作卷积
    
    参数:
        window_half_length: 窗口半长度，总窗口长度为 2*window_half_length + 1
        distribution: 窗口分布类型，支持 'exponential' (指数递减) 等
    
    返回:
        window: 归一化后的窗口向量
    """
    # 计算窗口总长度
    window_length = 2 * window_half_length + 1
    window = np.zeros(window_length)
    
    if distribution == 'exponential':
        # 指数递减分布
        for i in range(window_length):
            # 计算与中心的距离
            distance = abs(i - window_half_length)
            # 指数递减，衰减因子设为0.5
            window[i] = np.exp(-0.5 * distance)
    elif distribution == 'gaussian':
        # 高斯分布
        for i in range(window_length):
            distance = abs(i - window_half_length)
            window[i] = np.exp(-0.5 * (distance / (window_half_length/2))**2)
    elif distribution == 'linear':
        # 线性递减
        for i in range(window_length):
            distance = abs(i - window_half_length)
            window[i] = 1 - distance / window_half_length
    else:
        # 默认均匀分布
        window = np.ones(window_length)
    
    # 归一化窗口向量
    window /= np.sum(window)
    return window

# 配置窗口参数
window_half_length = 15  # 窗口半长度，总窗口长度为31
window_vector = create_window_vector(window_half_length, distribution='exponential')
print(f"🔄 创建窗口向量：长度={len(window_vector)}, 分布=指数递减")
print(f"   - 窗口向量: {window_vector}")

# ===================== 5.1 预计算峰值信息（性能优化） =====================
# 预计算所有时间点的峰值音高，避免鼠标移动时实时计算
print("🔄 预计算峰值信息...")

# 第一步：收集所有时间点的峰值音高信息
all_pitch_info: list[list[tuple[str, float, float]]] = []
all_peak_freqs = []

for i in range(len(times)):
    # 获取该时间点的频谱数据
    spectrum_at_time = Zxx_db[:, i]
    # 检测峰值
    top_peaks = detect_peaks(spectrum_at_time, freqs)
    # 转换峰值频率为音高
    pitch_info: list[tuple[str, float, float]] = []
    peak_freqs = []
    for freq, amp in top_peaks:
        if librosa.note_to_hz(f"C2") <= freq <= librosa.note_to_hz(f"B6"):
            pitch_name = librosa.hz_to_note(freq, unicode=False)
            pitch_info.append((pitch_name, freq, amp))
            peak_freqs.append(freq)
    all_pitch_info.append(pitch_info[:6])
    all_peak_freqs.append(peak_freqs[:6])

# 第二步：为每个时间点生成音高概率序列并应用卷积
print("🔄 应用窗口卷积...")
precomputed_peaks = []

for i in range(len(times)):
    # 获取当前时间点的音高信息
    current_pitch_info = all_pitch_info[i]
    
    # 为每个音高计算卷积后的概率
    convolved_pitch_info = []
    for j, (pitch_name, freq, amp) in enumerate(current_pitch_info):
        # 收集该音高在附近时间点的概率
        local_amps = []
        for k in range(max(0, i - window_half_length), min(len(times), i + window_half_length + 1)):
            # 找到该时间点对应音高的概率
            found = False
            for (p_name, p_freq, p_amp) in all_pitch_info[k]:
                # 检查是否是相同的音高（基于音高名称）
                if p_name == pitch_name:
                    local_amps.append(p_amp)
                    found = True
                    break
            if not found:
                local_amps.append(0)  # 如果该时间点没有此音高，概率为0
        # 填充窗口边界的0值，确保卷积操作正常
        local_amps = (0,) * (max(0, window_half_length - i)) + tuple(local_amps) + (0,) * (max(0, window_half_length + i - len(times) + 1))
        
        # 应用窗口卷积
        if len(local_amps) == len(window_vector):
            # 如果局部概率序列长度与窗口向量相同，直接卷积
            convolved_amp = np.sum(np.array(local_amps) * window_vector)
        else:
            raise ValueError(f"局部概率序列长度 {len(local_amps)} 与窗口向量长度 {len(window_vector)} 不匹配")
        
        convolved_pitch_info.append((pitch_name, freq, convolved_amp))
    
    # 按卷积后的概率排序，保留前6个
    convolved_pitch_info.sort(key=lambda x: x[2], reverse=True)
    precomputed_peaks.append(convolved_pitch_info[:6])

print(f"✅ 预计算完成，共处理 {len(times)} 个时间点")

# ===================== 6. 绘制CQT图谱（时间轴对齐实际音频） =====================
# 修正时间轴：让图谱的时间从START_TIME开始，而非0
times += START_TIME

# ===================== 6.1 创建包含两个子图的图形 =====================
# 创建一个包含两个子图的图形：左侧显示频谱图，右侧显示峰值音高信息
fig, (ax_spec, ax_info) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [3, 1]})
plt.subplots_adjust(wspace=0.3)  # 调整子图间距

# 在左侧子图中绘制频谱图
mesh = ax_spec.pcolormesh(
    times,
    freqs,
    Zxx_db,
    shading='auto',  # 使用auto模式，自动处理维度
    cmap='viridis',
    vmin=-40,  #  dB范围，避免过暗
    vmax=0     #  dB范围，避免过亮
)

print(f"🔄 绘制完成：")
print(f"   - 时间点数量: {len(times)}")
print(f"   - 频率点数量: {len(freqs)}")
print(f"   - 数据大小: {Zxx_db.nbytes/1024/1024:.2f} MB")

# 标注所有的C音（从C2到C6）
c_notes = []
for octave in range(2, 7):
    # 计算C音的频率（基于十二平均律，A4=440Hz）
    # C4的频率约为261.63Hz
    freq = 261.63 * (2 ** (octave - 4))
    c_notes.append((f"C{octave}", freq))

# 绘制所有C音的参考线（使用ax_spec子图）
for pitch, freq in c_notes:
    # 只显示在当前频率范围内的C音
    if librosa.note_to_hz(f"C2") <= freq <= librosa.note_to_hz(f"C6"):
        ax_spec.axhline(y=freq, color='red', linestyle='--', alpha=0.5)  # 移除label参数，不需要图例

# 图表标注（显示实际分析时间段）
# 在频谱图子图上添加颜色条
cbar = fig.colorbar(mesh, ax=ax_spec, label='幅度 (dB)')
# 在频谱图子图上添加标题和坐标轴标签
ax_spec.set_title(f'CQT频谱图（分析区间：{START_TIME}~{END_TIME}秒）', fontsize=14)
ax_spec.set_xlabel('时间 (s)', fontsize=12)
ax_spec.set_ylabel('频率 (Hz)', fontsize=12)

# 将频率轴改为对数轴
ax_spec.set_yscale('log')
ax_spec.set_ylim(librosa.note_to_hz(f"C2"), librosa.note_to_hz(f"B6"))  # 对数轴下的频率范围
ax_spec.set_xlim(START_TIME, END_TIME)  # 限定时间轴范围

# 配置右侧子图（用于显示峰值音高信息）
ax_info.set_axis_off()  # 关闭坐标轴显示
ax_info.set_title('峰值音高信息', fontsize=12)

plt.tight_layout()

# ===================== 7. 鼠标交互功能 =====================
# 创建文本框用于显示峰值音高（放在右侧子图中）
text_box = ax_info.text(0.02, 0.9, '', transform=ax_info.transAxes, 
                        verticalalignment='top', bbox=dict(boxstyle='round', alpha=0.8, facecolor='white'))

# 选区变量
selection_start = None
selection_end = None
selection_rect = None
# 鼠标位置音高参考线
mouse_pitch_line = None
# 鼠标时间变量，用于判断单击和拖动
mouse_press_time = None
mouse_press_position = None

# 鼠标按下事件处理函数
def on_mouse_press(event):
    global selection_start, selection_end, selection_rect, mouse_press_time, mouse_press_position
    # 只有当鼠标在左侧频谱图（ax_spec）时才处理
    if not event.inaxes or event.inaxes != ax_spec:
        return
    # 记录选区起始时间
    selection_start = event.xdata
    selection_end = None
    # 记录鼠标按下的时间和位置
    import time
    mouse_press_time = time.time()
    mouse_press_position = (event.xdata, event.ydata)
    # 清除之前的选区
    if selection_rect:
        selection_rect.remove()
        selection_rect = None
    fig.canvas.draw()

# 鼠标移动事件处理函数（更新选区）
def on_mouse_move(event):
    global selection_start, selection_end, selection_rect, mouse_pitch_line
    
    # 只有当鼠标在左侧频谱图（ax_spec）时才处理
    if not event.inaxes or event.inaxes != ax_spec:
        return
    
    # 获取鼠标位置对应的时间
    mouse_time = event.xdata
    if mouse_time is None:
        return
    
    # 如果正在拖动选区
    if selection_start is not None:
        selection_end = mouse_time
        # 清除之前的选区
        if selection_rect:
            selection_rect.remove()
        # 绘制新选区（使用频谱图子图）
        if selection_start < selection_end:
            selection_rect = ax_spec.axvspan(selection_start, selection_end, alpha=0.3, color='blue')
        else:
            selection_rect = ax_spec.axvspan(selection_end, selection_start, alpha=0.3, color='blue')
        fig.canvas.draw()
    # 显示峰值音高信息
    # 找到最接近的时间点索引
    time_idx = np.argmin(np.abs(times - mouse_time))
    
    # 使用预计算的峰值信息
    pitch_info = precomputed_peaks[time_idx]
    
    # 获取鼠标位置对应的频率
    mouse_freq = event.ydata
    
    # 格式化显示信息（显示前6个峰值音高）
    display_info = []
    for i, (pitch_name, freq, amp) in enumerate(pitch_info[:6]):
        # 计算概率（基于幅度归一化）
        prob = amp * 100  # 转换为百分比
        display_info.append(f"{i+1}. {pitch_name}: {freq:.1f}Hz (概率: {prob:.1f}%)")
    
    # 显示鼠标位置对应的最接近音高
    if mouse_freq is not None:
        # 找到最接近的十二平均律音高
        closest_pitch = librosa.hz_to_note(mouse_freq, unicode=False)
        closest_freq = librosa.note_to_hz(closest_pitch)
        display_info.append(f"\n鼠标位置音高: {closest_pitch} ({closest_freq:.1f}Hz)")
        
        # 绘制红色实线显示该音高对应的频率（使用频谱图子图）
        if mouse_pitch_line:
            mouse_pitch_line.remove()
        mouse_pitch_line = ax_spec.axhline(y=closest_freq, color='red', linestyle='-', alpha=0.7)
        fig.canvas.draw()
        
        # 更新文本框内容
        if display_info:
            info_text = f"时间: {mouse_time:.2f}s\n峰值音高（按概率排序）:\n" + "\n".join(display_info)
        else:
            info_text = f"时间: {mouse_time:.2f}s\n无显著峰值"
        
        text_box.set_text(info_text)
        plt.draw()

# 鼠标释放事件处理函数（播放选区音频或单击位置音高）
def on_mouse_release(event):
    global selection_start, selection_end, selection_rect, current_playback, playback_start, playback_end, mouse_press_time, mouse_press_position
    # 只有当鼠标在左侧频谱图（ax_spec）时才处理
    if not event.inaxes or event.inaxes != ax_spec:
        return
    
    # 记录选区结束时间
    selection_end = event.xdata
    if selection_start is None or selection_end is None:
        return
    
    # 计算鼠标按下到释放的时间间隔
    import time
    time_interval = time.time() - mouse_press_time
    
    # 计算鼠标沿时间轴的移动距离
    time_movement = abs(event.xdata - mouse_press_position[0])
    
    # 判断操作类型
    if time_movement < 0.2:  # 不是拖动操作
        if time_interval < 0.2:  # 单击操作
            # 播放当前鼠标位置的音高
            current_time = event.xdata
            # 找到最接近的时间点索引
            time_idx = np.argmin(np.abs(times - current_time))
            # 获取该时间点的峰值音高
            pitch_info = precomputed_peaks[time_idx]
            
            # 播放鼠标位置音高对应的频率
            mouse_freq = event.ydata
            
            # 显示鼠标位置对应的最接近音高
            if mouse_freq is not None:
                # 找到最接近的十二平均律音高
                closest_pitch = librosa.hz_to_note(mouse_freq, unicode=False)
                closest_freq = librosa.note_to_hz(closest_pitch)
                print(f"🔊 播放单击位置音高：{closest_pitch} ({closest_freq:.1f}Hz)")
                
                # 生成该音高的正弦波
                duration = 1.0  # 播放1秒
                t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)
                sine_wave = 0.5 * np.sin(2 * np.pi * closest_freq * t)
            
                # 停止之前的播放
                if current_playback:
                    sd.stop()
                
                # 播放生成的正弦波
                sd.play(sine_wave, sample_rate)
    else:  # 拖动操作，播放选区
        # 确保选区顺序正确
        start_time = min(selection_start, selection_end)
        end_time = max(selection_start, selection_end)
        
        # 计算选区对应的采样点
        start_sample = int((start_time - START_TIME) * sample_rate)
        end_sample = int((end_time - START_TIME) * sample_rate)
        
        # 确保采样点在有效范围内
        start_sample = max(0, start_sample)
        end_sample = min(len(original_data), end_sample)
        
        # 提取选区音频数据
        selected_audio = original_data[start_sample:end_sample]
        
        # 停止之前的播放
        if current_playback:
            sd.stop()
        
        # 播放选区音频
        print(f"🔊 播放选区：{start_time:.2f}s - {end_time:.2f}s")
        sd.play(selected_audio, sample_rate)
    
    # 重置变量
    selection_start = None
    selection_end = None
    mouse_press_time = None
    mouse_press_position = None
    if selection_rect:
        selection_rect.remove()
        selection_rect = None
    fig.canvas.draw()

# 添加鼠标事件连接
fig.canvas.mpl_connect('button_press_event', on_mouse_press)
fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)
fig.canvas.mpl_connect('button_release_event', on_mouse_release)

# ===================== 8. 输出结果（弹窗） =====================

# 弹出交互式窗口（VS Code中正常显示）
plt.show()

# 最终释放所有大数组，彻底回收内存
del Zxx_db, freqs, times, precomputed_peaks, pitch_map, original_data
print("✅ 分析完成，已释放所有内存")