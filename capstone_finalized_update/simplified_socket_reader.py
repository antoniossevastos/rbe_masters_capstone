'''
This script reads data from the IMU via UDP sockets, then prints the raw data on a ros2 topic, then save the
data to csv when interrupted.

NOTES:
--------------------------------------

- The time data in the message is the time in milliseconds from the UPD sender.
- Not sure if there are any bottle necks here but be aware of the 10 message que

'''


import math
import socket
import csv

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from builtin_interfaces.msg import Time as TimeMsg
import socket

raw_time_hist = []
raw_accel_hist = []
raw_gyro_hist = []


class UdpImuRos(Node):
    def __init__(self) -> None:
        super().__init__('udp_imu_listener_min')

        # Hardcoded settings (no arguments / no params)
        self.port = 5005
        self.frame_id = 'imu_link'
        self.topic_base = '/imu'

        # Histories (make them instance attributes)
        self.raw_time_hist = []
        self.raw_accel_hist = []
        self.raw_gyro_hist = []

        # Single publisher
        self.pub_imu = self.create_publisher(Imu, f'{self.topic_base}/imu', 50)

        # UDP socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # make recvfrom non-blocking for clean shutdown checks
        self.sock.settimeout(0.005)  # 5 ms

        # comment out the following line if you want to use sensor time
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1<<20)

        self.sock.bind(('0.0.0.0', self.port))
        self.get_logger().info(f'Listening on UDP 0.0.0.0:{self.port}')


    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


    def run(self) -> None:
        try:
            while rclpy.ok():
                try:
                    data, addr = self.sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except OSError:
                    # socket closed from elsewhere
                    break

                line = data.decode('utf-8', 'ignore').strip()
                if not line:
                    continue
                if line.startswith('t_ms,'):
                    # header line from sender; ignore
                    continue

                parts = line.split(',')
                if len(parts) != 8:
                    # not the expected format; ignore quietly
                    continue

                Time_s, Ax_s, Ay_s, Az_s, Gx_deg_s, Gy_deg_s, Gz_deg_s, Tc_s = parts
                
                try:
                    ax = float(Ax_s)
                    # print(f"ax: {ax}")
                    ay = float(Ay_s)
                    az = float(Az_s)
                    gx_deg = float(Gx_deg_s)
                    gy_deg = float(Gy_deg_s)
                    gz_deg = float(Gz_deg_s)
                    tc_s = float(Tc_s)
                    time_f = float(Time_s)  # milliseconds from sender

                    # Save raw data to history
                    self.raw_time_hist.append([time_f])
                    self.raw_accel_hist.append([ax, ay, az])
                    self.raw_gyro_hist.append([gx_deg, gy_deg, gz_deg])

                except ValueError:
                    # bad numeric conversion; skip this sample
                    continue

                # Build and publish Imu
                imu = Imu()

                # below: use sender time
                # convert milliseconds -> builtin_interfaces.msg.Time
                # sec = int(time_f // 1000)
                # nanosec = int((time_f % 1000) * 1_000_000)
                # imu.header.stamp = TimeMsg(sec=sec, nanosec=nanosec)

                # this uses ros time instead
                imu.header.stamp = self.get_clock().now().to_msg()
                imu.header.frame_id = self.frame_id

                # Linear acceleration (assumed m/s^2 in input)
                imu.linear_acceleration.x = ax
                imu.linear_acceleration.y = ay
                imu.linear_acceleration.z = az
                imu.linear_acceleration_covariance[0] = -1.0  # unknown

                # Angular velocity (convert deg/s → rad/s)
                deg2rad = math.pi / 180.0
                imu.angular_velocity.x = gx_deg * deg2rad
                imu.angular_velocity.y = gy_deg * deg2rad
                imu.angular_velocity.z = gz_deg * deg2rad
                imu.angular_velocity_covariance[0] = -1.0  # unknown

                # Orientation unknown
                imu.orientation_covariance[0] = -1.0

                self.pub_imu.publish(imu)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()


    def save_to_csv(self) -> None:
        """Save accel and gyro histories to a CSV file."""
        filename = "where_am_i_saving.csv"
        try:

            with open(filename, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time_ms","Ax", "Ay", "Az", "Gx", "Gy", "Gz"])
                for t, a, g in zip(self.raw_time_hist, self.raw_accel_hist, self.raw_gyro_hist):
                    writer.writerow(t + a + g)
            self.get_logger().info(f"Saved {len(self.raw_accel_hist)} samples to {filename}")

        except Exception as e:
            self.get_logger().error(f"Failed to save CSV: {e}")


def main() -> None:
    rclpy.init()
    node = UdpImuRos()
    try:
        node.run()
    finally:
        # ensure data saved and resources cleaned up
        try:
            node.save_to_csv()
            print("Data saved to CSV.")
        except Exception:
            pass
        try:
            node.close()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()