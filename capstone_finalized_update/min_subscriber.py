'''
This node is a subscriber to the socket reader, this node should: 
1. Store the raw acceleration and gyro data AFTER it is interupted (ctr + C)

NOTES:
------------------------------
 
- the time we use is from the socket publisher
'''

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
import numpy as np

from fire_cap.csv_math import combine_history
from fire_cap.csv_math import convert_time_data_to_seconds
from fire_cap.csv_math import deadband_low
from fire_cap.csv_math import moving_average
from fire_cap.csv_math import remove_gravity
from fire_cap.csv_math import initalize_position_velocity
from fire_cap.csv_math import calculate_XYZ_to_NED_rotation_matrix
from fire_cap.csv_math import average_every_n_rows
from fire_cap.csv_math import update_pose_and_velocity
from fire_cap.csv_math import graph_orientation
from fire_cap.csv_math import graph_x_vs_y_realtime
from fire_cap.csv_math import graph_kinematics_realtime




class ImuSubscriber(Node):
    def __init__(self):
        super().__init__('imu_subscriber_min')
        # Subscribe to the topic published by your UDP node
        self.subscription = self.create_subscription(
            Imu,
            '/imu/imu',
            self.imu_callback,
            10  # queue size
        )
        self.get_logger().info('Subscribed to /imu/imu')
        self.data_array = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.all_p_history = np.empty((0, 6))
        self.FIRSTPOSE = True
        self.p = None
        self.v = None
        
        
    data_array = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    FIRSTPOSE = True

    def imu_callback(self, msg, data_array=data_array, FIRSTPOSE=FIRSTPOSE):
        self.get_logger().info('Received IMU message')
        # Convert ROS time (sec + nanosec) → seconds
        t_ms = (msg.header.stamp.sec * 1000 + int(round(msg.header.stamp.nanosec / 1e6)))
        t_s = t_ms / 1000.0

        ax = msg.linear_acceleration.x
        ay = msg.linear_acceleration.y
        az = msg.linear_acceleration.z
        gx = msg.angular_velocity.x
        gy = msg.angular_velocity.y
        gz = msg.angular_velocity.z

        # self.get_logger().info(
        #     f"t={t_ms:.1f} ms | "
        #     f"Accel=({ax:.2f}, {ay:.2f}, {az:.2f}) m/s² | "
        #     f"Gyro=({gx:.2f}, {gy:.2f}, {gz:.2f}) rad/s"
        # )
        
        
        # build np array of last 20 readings
        new_readings = np.array([t_s, ax, ay, az, gx, gy, gz])
        data_array = np.vstack((self.data_array, new_readings))
        
        self.get_logger().info(f'Data array shape: {data_array.shape}')
        
        if data_array.shape[0] > 20:
            data_array = data_array[1:,:]  # keep only last 20 readings
        
        self.data_array = data_array  # Save updated buffer back to instance variable
        
        if data_array.shape[0] > 10:
            self.get_logger().info(f'Processing data array of shape: {data_array.shape}')
            self.get_logger().info(f'Raw accel z (before gravity removal): {data_to_process[:, 3]}')
            
            # Initialize position and velocity only once
            if self.FIRSTPOSE:
                self.p, self.v = initalize_position_velocity()
                self.FIRSTPOSE = False
            
            # Process only the last 10 data points
            data_to_process = data_array[-10:, :]
            
            data_to_process = remove_gravity(data_to_process)
            self.get_logger().info(f'After gravity removal: {data_to_process[:, 3]}')
            data_to_process = moving_average(data_to_process, window_size=5)
            data_to_process[:, 1:4] = deadband_low(data_to_process[:, 1:4], eps=0)
            data_to_process[:, 4:7] = deadband_low(data_to_process[:, 4:7], eps=0.0) # angular deadband in degrees

            self.p, self.v, t_history, a_history, v_history, p_history = update_pose_and_velocity(self.p, self.v, data_to_process, zero_velocity_update=False)
            
            # Accumulate position history
            self.all_p_history = np.vstack((self.all_p_history, p_history[-1, :]))
            
            # Graph entire accumulated history
            graph_x_vs_y_realtime(self.all_p_history)
            
        
        



def main():
    rclpy.init()
    node = ImuSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()