import serial
import time
import csv
import os
import sys
from datetime import datetime

class SpectrumAcquisition:
    def __init__(self, port='COM5', baudrate=115200, timeout=1):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None

    def connect(self):
        """连接串口"""
        try:
            print(f"正在连接串口 {self.port}...")
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self.timeout
            )
            print(f"串口连接成功: {self.port}")
            return True
        except serial.SerialException as e:
            print(f"串口连接失败: {e}")
            return False

    def send_command(self, cmd, wait=0.1):
        """发送命令"""
        if not self.ser or not self.ser.is_open:
            print("错误: 串口未连接")
            return False

        try:
            self.ser.write(cmd.encode())
            print(f"  发送: {cmd.strip()}")
            time.sleep(wait)
            return True
        except serial.SerialException as e:
            print(f"发送失败: {e}")
            return False

    def read_response(self, timeout=5):
        """读取响应"""
        if not self.ser or not self.ser.is_open:
            return []

        response = []
        start_time = time.time()

        while time.time() - start_time < timeout:
            if self.ser.in_waiting:
                try:
                    line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                    if line:
                        response.append(line)
                        print(f"  收到: {line}")
                except:
                    pass
            time.sleep(0.1)

        return response

    def query_spectrum(self):
        """查询光谱数据"""
        print("\n查询光谱数据...")

        # 发送查询命令
        self.send_command("SENS:DATA?\n")

        # 读取响应
        response = self.read_response(timeout=10)

        if not response:
            print("警告: 没有收到响应")
            return None

        # 解析数据
        data = []
        for line in response:
            try:
                # 尝试解析为 波长,强度 格式
                parts = line.split(',')
                if len(parts) == 2:
                    wavelength = float(parts[0])
                    intensity = float(parts[1])
                    data.append((wavelength, intensity))
            except:
                continue

        if data:
            print(f"成功解析 {len(data)} 个数据点")
        else:
            print("警告: 无法解析数据")

        return data

    def save_to_csv(self, data, filename):
        """保存到CSV"""
        if not data:
            print("错误: 没有数据可保存")
            return False

        try:
            with open(filename, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Wavelength (nm)', 'Intensity (dBm)'])
                writer.writerows(data)
            print(f"数据已保存: {filename}")
            return True
        except Exception as e:
            print(f"保存失败: {e}")
            return False

    def close(self):
        """关闭串口"""
        if self.ser and self.ser.is_open:
            self.ser.close()
            print("串口已关闭")

def main():
    print("=" * 60)
    print("光谱数据采集程序 (修复版)")
    print("=" * 60)

    # 配置
    SERIAL_PORT = 'COM5'
    BAUD_RATE = 115200
    OUTPUT_DIR = 'e:/claude/jour/26 06 06'

    # 创建采集器
    acquirer = SpectrumAcquisition(
        port=SERIAL_PORT,
        baudrate=BAUD_RATE
    )

    # 连接串口
    if not acquirer.connect():
        print("无法连接串口，请检查:")
        print("1. 串口是否正确 (当前尝试: COM5)")
        print("2. 设备是否已连接")
        print("3. 是否有其他程序占用串口")
        return

    try:
        # 发送一些测试命令
        print("\n发送测试命令...")
        acquirer.send_command("*IDN?\n")
        response = acquirer.read_response(timeout=3)
        print(f"设备响应: {response}")

        # 查询光谱
        data = acquirer.query_spectrum()

        if data:
            # 保存数据
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(OUTPUT_DIR, f'spectrum_{timestamp}.csv')
            acquirer.save_to_csv(data, filename)
        else:
            print("\n未获取到数据，请检查:")
            print("1. 设备是否处于就绪状态")
            print("2. 查询命令是否正确")
            print("3. 串口通信是否正常")

    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"\n发生错误: {e}")
    finally:
        acquirer.close()

if __name__ == '__main__':
    main()
