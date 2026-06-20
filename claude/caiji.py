import pyvisa
import csv
import re


def control_spectrum_analyzer():
    # 初始化 VISA 资源管理器
    rm = pyvisa.ResourceManager()
    # 通过以太网连接 MS9740A 光谱仪，需根据实际情况修改 IP 地址
    instrument = rm.open_resource('TCPIP0::192.168.0.10::INSTR')
    # 设置超时时间为 30 秒，确保操作有足够时间完成
    instrument.timeout = 30000

    try:
        # 设置基本测量参数
        instrument.write('RES 0.03')  # 设置分辨率
        start_wavelength = 1545.0  # 起始波长(nm)
        stop_wavelength = 1565.0  # 终止波长(nm)
        instrument.write(f'WSS {start_wavelength},{stop_wavelength}')

        # 准备 CSV 文件（注意：使用 'w' 模式只打开一次文件）
        csv_filename = 'D:/temperture//spectrum_data30.0.csv'
        headers = ['Wavelength (nm)', 'Intensity (dBm)']

        # 打开文件并写入表头（只执行一次）
        with open(csv_filename, 'w', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(headers)  # 写入标题行

            # 多次扫描获取数据
            for scan_count in range(100):  # 示例扫描5次
                # 执行单次扫描
                instrument.write('SSI')
                instrument.query('*OPC?')  # 等待扫描完成

                # 获取扫描参数
                dca_data = instrument.query('DCA?').strip()
                start_wl, stop_wl, points = map(float, dca_data.split(','))
                points = int(points)
                wavelength_step = (stop_wl - start_wl) / (points - 1) if points > 1 else 0

                # 获取强度数据
                intensity_data = instrument.query('DMA?')
                # 清洗并分割强度数据
                intensity_values = [val.strip() for val in re.split(r'[\r\n]+', intensity_data) if val.strip()]

                # 生成波长列表
                wavelengths = [start_wl + i * wavelength_step for i in range(points)]

                # 确保数据长度一致
                min_length = min(len(wavelengths), len(intensity_values))
                # 一次性写入所有数据点（避免频繁I/O）
                data_to_write = [[wavelengths[i], intensity_values[i]] for i in range(min_length)]
                writer.writerows(data_to_write)  # 注意这里是 writerows（复数形式）

                print(f"第{scan_count + 1}次扫描数据已保存")

        print(f"所有数据已保存至 {csv_filename}")

    except Exception as e:
        print(f"操作过程中出现错误: {e}")
    finally:
        # 关闭仪器连接
        instrument.close()


if __name__ == "__main__":
    control_spectrum_analyzer()