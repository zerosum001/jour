import pyvisa
import csv
import re
import os
import time


def control_spectrum_analyzer():
    # 初始化 VISA 资源管理器
    rm = pyvisa.ResourceManager()

    # 通过以太网连接 MS9740A 光谱仪，请根据实际情况修改 IP 地址
    instrument = rm.open_resource('TCPIP0::192.168.0.10::INSTR')
    # 设置超时时间为 30 秒，确保操作有足够时间完成
    instrument.timeout = 30000

    try:
        # 设置基本测量参数
        # 设置分辨率（根据手册，RES 可选值：0.03, 0.05, 0.07, 0.1, 0.2, 0.5, 1.0）
        instrument.write('RES 0.03')

        # 设置波长范围（通过 WSS 命令同时设置起始和终止波长，手册 4-169）
        start_wavelength = 1546.5  # 起始波长(nm)
        stop_wavelength = 1576.5  # 终止波长(nm)
        instrument.write(f'WSS {start_wavelength},{stop_wavelength}')

        # 准备 CSV 文件
        save_dir = r'E:\claude\jour\26 06 10\26 06 10'
        os.makedirs(save_dir, exist_ok=True)

        # 采集参数输入
        print("=" * 50)
        print("  采集参数设置")
        print("=" * 50)
        disp_input = input("位移 (mm) [默认 0.00]: ").strip()
        disp = disp_input if disp_input else "0.00"

        scan_input = input("扫描次数 [默认 100]: ").strip()
        num_scans = int(scan_input) if scan_input else 100

        filename = f"spectrum_data({disp}mm)"
        csv_filename = os.path.join(save_dir, filename + '.csv')
        headers = ['Wavelength (nm)', 'Intensity (dBm)']

        with open(csv_filename, 'w', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(headers)

            start_time = time.time()

            for scan_idx in range(num_scans):
                # 进度条
                progress = (scan_idx + 1) / num_scans * 100
                bar_len = 30
                filled = int(bar_len * (scan_idx + 1) // num_scans)
                bar = '█' * filled + '░' * (bar_len - filled)

                # 执行单次扫描
                instrument.write('SSI')
                instrument.query('*OPC?')

                # 计时
                scan_time = time.time() - start_time
                avg_time = scan_time / (scan_idx + 1)
                eta = avg_time * (num_scans - scan_idx - 1)

                print(f"\r  进度: |{bar}| {scan_idx+1:3d}/{num_scans}"
                      f"  {progress:5.1f}%  "
                      f"已用: {scan_time:5.1f}s  "
                      f"剩余: {eta:5.1f}s  ", end='', flush=True)

                # 获取波长信息（通过 DCA? 命令，手册 4-116 页）
                # DCA? 返回起始波长、终止波长、采样点
                dca_data = instrument.query('DCA?')
                start_wl, stop_wl, points = dca_data.strip().split(',')
                start_wl = float(start_wl)
                stop_wl = float(stop_wl)
                points = int(points)

                # 计算波长步长（假设等间隔扫描）
                if points > 1:
                    wavelength_step = (stop_wl - start_wl) / (points - 1)
                else:
                    wavelength_step = 0

                # 获取强度数据（处理 \r\n 换行问题）
                intensity_data = instrument.query('DMA?')
                # 去除多余的 \r 并按换行分割，过滤空行
                intensity_data_clean = re.sub(r'\r\n', '\n', intensity_data)
                intensity_values = [line for line in intensity_data_clean.split('\n') if line.strip()]
                intensity_values = [float(v) for v in intensity_values]

                # 生成波长列表
                wavelengths = [start_wl + i * wavelength_step for i in range(points)]

                # 确保波长和强度数据长度一致
                min_length = min(len(wavelengths), len(intensity_values))
                for wl, intensity in zip(wavelengths[:min_length], intensity_values[:min_length]):
                    writer.writerow([wl, intensity])

            total_time = time.time() - start_time
            print(f"\n  采集完成! 共 {num_scans} 次, 用时 {total_time:.1f}s")

        print(f"数据已保存至 {csv_filename}")

    except Exception as e:
        print(f"操作过程中出现错误: {e}")
    finally:
        # 关闭仪器连接，释放资源
        instrument.close()


if __name__ == "__main__":
    control_spectrum_analyzer()