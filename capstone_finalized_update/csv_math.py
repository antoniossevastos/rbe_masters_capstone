import numpy as np
import csv
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("TkAgg") 

def load_data(csv_path):
    """
    Reads a CSV file containing pose and orientation data and
    returns the numeric values as a NumPy array.

    Args:
    csv_path (str): Path to the CSV file.

    Returns:
    np.ndarray: Array of shape (N, M) where N = number of samples
    and M = number of columns (pose/orientation values).
    """
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader) # Skip the header line
        data = []
        for row in reader:
            if row: # skip empty lines
                data.append([float(x) for x in row])
                
    return np.array(data)


def save_to_csv(data_array, csv_path):
    """
    Saves a NumPy array to a CSV file.

    Args:
    data_array (np.ndarray): Array of shape (N, M) to save.
    csv_path (str): Path to the output CSV file.
    """
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        for row in data_array:
            writer.writerow(row)


def combine_history(a_history, v_history, p_history):
    """
    Combines acceleration, velocity, and position history arrays into a single array.

    Args:
    a_history (np.ndarray): Acceleration history of shape (N, 3).
    v_history (np.ndarray): Velocity history of shape (N, 3).
    p_history (np.ndarray): Position history of shape (N, 3).

    Returns:
    np.ndarray: Combined array of shape (N, 9) with columns:
    [accel_x, accel_y, accel_z, vel_x, vel_y, vel_z, pos_x, pos_y, pos_z].
    """
    combined = np.hstack((a_history, v_history, p_history))
    return combined


def convert_time_data_to_seconds(data_array):
    """
    Converts the first column of the data array from milliseconds to seconds.

    Args:
    data_array (np.ndarray): Input data array with time in milliseconds.

    Returns:
    np.ndarray: Data array with time converted to seconds.
    """
    data_array[:, 0] = data_array[:, 0] / 1000.0
    return data_array


def deadband_low(data, eps):
    """
    Applies a deadband filter to the input data.

    Args:
    data (np.ndarray): Input data array.
    eps (float): Deadband threshold.

    Returns:
    np.ndarray: Filtered data array.
    """
    filtered_data = np.copy(data)
    filtered_data[np.abs(filtered_data) < eps] = 0.0
    return filtered_data


def moving_average(data, window_size):
    """
    Computes the moving average of the input data.

    Args:
    data (np.ndarray): Input data array of shape (N, M).
    window_size (int): Size of the moving average window.

    Returns:
    np.ndarray: Smoothed data array of the same shape as input.
    """
    if window_size < 1:
        raise ValueError("Window size must be at least 1.")
    smoothed_data = np.zeros_like(data)
    half_window = window_size // 2

    for i in range(data.shape[1]): # For each column
        for j in range(data.shape[0]): # For each row
            start_idx = max(0, j - half_window)
            end_idx = min(data.shape[0], j + half_window + 1)
            smoothed_data[j, i] = np.mean(data[start_idx:end_idx, i])
            
    return smoothed_data


def remove_gravity(data_array):
    """
    Removes the gravity component from the Z-axis acceleration data.

    Args:
    data_array (np.ndarray): Input data array with acceleration data.
    Returns:
    np.ndarray: Data array with gravity removed from Z-axis acceleration.
    """
    g = 9.81 # m/s^2
    data_array[:, 3] -= g # Assuming Z-axis acceleration is in column index 3
    return data_array


def initalize_position_velocity():
    """
    Initializes position and velocity vectors.

    Returns:
    tuple: Two numpy arrays representing position and velocity.
    """
    p = np.array([[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]]) # position (m)
    v = np.array([[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]]) # velocity (m/s)
    return p, v


def calculate_XYZ_to_NED_rotation_matrix(omega_x, omega_y, omega_z):
    """
    Calculates the rotation matrix from sensor frame to world frame.

    Args:
    roll (float): Roll angle in radians.
    pitch (float): Pitch angle in radians.
    yaw (float): Yaw angle in radians.

    Returns:
    np.ndarray: 3x3 rotation matrix.
    """
    R_x = np.array([[1, 0, 0],
    [0, np.cos(omega_x), np.sin(omega_x)],
    [0, -np.sin(omega_x), np.cos(omega_x)]])
    R_y = np.array([[np.cos(omega_y), 0, -np.sin(omega_y)],
    [0, 1, 0],
    [np.sin(omega_y), 0, np.cos(omega_y)]])
    R_z = np.array([[np.cos(omega_z), np.sin(omega_z), 0],
    [-np.sin(omega_z), np.cos(omega_z), 0],
    [0, 0, 1]])
    R = R_z @ R_y @ R_x
    return R


def average_every_n_rows(data_array, n):
    """
    Averages every n rows of the input data array.

    Args:
    data_array (np.ndarray): Input data array of shape (N, M).
    n (int): Number of rows to average.

    Returns:
    np.ndarray: Averaged data array of shape (N/n, M).
    """
    num_rows = data_array.shape[0]
    num_cols = data_array.shape[1]
    averaged_rows = num_rows // n
    averaged_data = np.zeros((averaged_rows, num_cols))

    for i in range(averaged_rows):
        start_idx = i * n
        end_idx = start_idx + n
        averaged_data[i, :] = np.mean(data_array[start_idx:end_idx, :], axis=0)

    return averaged_data


def update_pose_and_velocity(p, v, data_array, zero_velocity_update):
    """
    Updates position and velocity based on acceleration data and angular velocity.

    Args:
    p (np.ndarray): Current position vector of shape (6, 1) [x, y, z, roll, pitch, yaw].
    v (np.ndarray): Current velocity vector of shape (6, 1) [vx, vy, vz, wx, wy, wz].
    data_array (np.ndarray): Array of shape (N, 7), where each row contains
    [timestamp, accel_x, accel_y, accel_z, ang_vel_x, ang_vel_y, ang_vel_z].
    zero_velocity_update (bool): Whether to apply zero velocity updates.

    Returns:
    tuple: Updated position (np.ndarray of shape (6, 1)), velocity (np.ndarray of shape (6, 1)),
    t_history (np.ndarray of shape (N-1,)), a_history (np.ndarray of shape (N-1, 3)),
    v_history (np.ndarray of shape (N-1, 6)), p_history (np.ndarray of shape (N-1, 6)).
    """
    t_history = []
    a_history = []
    v_history = []
    p_history = []

    for i in range(1, data_array.shape[0]):
        dt = data_array[i, 0] - data_array[i - 1, 0]
        # time = data_array[i, 0]
        # print(f"Time delta (dt): {dt}: {time} seconds")
        # Extract linear acceleration (columns 1-3)
        a_raw_sensor = data_array[i, 1:4].reshape((3, 1))
        # Extract angular velocity (columns 4-6)
        angular_vel_raw = data_array[i, 4:7].reshape((3, 1))
        angular_vel_raw = np.deg2rad(angular_vel_raw)

        # Get current orientation
        omega_x, omega_y, omega_z = p[3, 0], p[4, 0], p[5, 0]

        # Rotate acceleration to world frame
        R = calculate_XYZ_to_NED_rotation_matrix(omega_x, omega_y, omega_z)
        a_raw = R @ a_raw_sensor
        #a_raw = a_raw_sensor

        # print("||a_sensor||:", np.linalg.norm(a_raw_sensor))
        # print("||a_world||: ", np.linalg.norm(a_raw))
        # print("R^T R:\n", R.T @ R)
        # print("det(R):", np.linalg.det(R))

        # Store previous values
        v_prev = v.copy()
        p_prev = p.copy()
        # Update linear velocity and position
        # v[0:3] += a_raw * dt
        # this is linear velocity update based on linear acceleration[1x3] and time delta
        v[0:3] += a_raw * dt
        p[0:3] += v_prev[0:3] * dt + 0.5 * a_raw * dt**2
        # Update angular velocity and orientation
        v[3:6] = angular_vel_raw
        p[3:6] += angular_vel_raw * dt
        # Apply zero velocity update if enabled
        if zero_velocity_update:
            zero_threshold = 0.01
            for j in range(3):
                if abs(v[j, 0]) < zero_threshold:
                    v[j, 0] = 0.0
                    p[j, 0] = p_prev[j, 0]
        # Store history
        t_history.append(data_array[i, 0])
        a_history.append(a_raw.flatten())
        v_history.append(v.flatten())
        p_history.append(p.flatten())
    return p, v, np.array(t_history), np.array(a_history), np.array(v_history), np.array(p_history)


def graph_orientation(p_history, v_history, t_history):
    """
    Placeholder function for graphing pose data.

    Args:
    all_data (np.ndarray): Combined array of shape (N,
    """
    time = t_history

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 1, 1)
    # plt.plot(time, p_history)
    plt.plot(time, p_history[:,3], label='omega_x')
    plt.plot(time, p_history[:,4], label='omega_y')
    # plt.plot(time, p_history[:,5], label='Yaw')
    plt.title('Orientation History')
    plt.xlabel('Time (s)')
    plt.ylabel('Orientation (rads)')
    plt.legend(['omega_x', 'omega_y'])
    plt.grid()
    plt.tight_layout()
    plt.subplot(2, 1, 2)
    plt.plot(time, v_history[:,3], label='omega_vel_x')
    plt.plot(time, v_history[:,4], label='omega_vel_y')
    plt.title('Angular Velocity History')
    plt.xlabel('Time (s)')
    plt.ylabel('Angular Velocity (rads/s)')
    plt.legend(['omega_vel_x', 'omega_vel_y'])
    plt.grid()
    plt.tight_layout()


def graph_x_vs_y(p_history):
    """
    Graphs the X vs Y position from the position history.

    Args:
    p_history (np.ndarray): Position history of shape (N, 6).
    """
    plt.figure(figsize=(8, 8))
    plt.plot(p_history[:, 0], p_history[:, 1], marker='o')
    plt.title('X vs Y Position')
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.axis('equal')
    plt.grid()
    plt.show()
    
    
def graph_x_vs_y_realtime(p_history):
    """
    Graphs the X vs Y position from the position history in real-time.

    Args:
    p_history (np.ndarray): Position history of shape (N, 6).
    """
    plt.ion()
    if not hasattr(graph_x_vs_y_realtime, "fig"):
        graph_x_vs_y_realtime.fig, graph_x_vs_y_realtime.ax = plt.subplots(figsize=(8, 8))
    fig = graph_x_vs_y_realtime.fig
    ax = graph_x_vs_y_realtime.ax

    ax.cla()
    ax.plot(p_history[:, 0], p_history[:, 1], marker='o')
    ax.set_title('X vs Y Position')
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.axis('equal')
    ax.grid()
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.001)


def graph_kinematics(p_history, v_history, a_history, t_history):
    """
    Placeholder function for graphing pose data.

    Args:
    all_data (np.ndarray): Combined array of shape (N,
    """
    time = t_history

    plt.figure(figsize=(12, 8))

    plt.subplot(3, 1, 1)
    # plt.plot(time, p_history)
    plt.plot(time, p_history[:,0], label='X')
    plt.plot(time, p_history[:,1], label='Y')
    # plt.plot(time, p_history[:,2], label='Z')
    plt.title('Position History')
    plt.xlabel('Time (s)')
    plt.ylabel('Position (m)')
    plt.legend(['X', 'Y'])
    plt.grid()

    plt.subplot(3, 1, 2)
    # plt.plot(time, v_history)
    plt.plot(time, v_history[:,0], label='X')
    plt.plot(time, v_history[:,1], label='Y')
    # plt.plot(time, v_history[:,2], label='Z')
    plt.title('Velocity History')
    plt.xlabel('Time (s)')
    plt.ylabel('Velocity (m/s)')
    plt.legend(['Vx', 'Vy'])
    plt.grid()

    plt.subplot(3, 1, 3)
    # plt.plot(time, a_history)
    plt.plot(time, a_history[:,0], label='X')
    plt.plot(time, a_history[:,1], label='Y', marker='o')
    # plt.plot(time, a_history[:,2], label='Z')
    plt.title('Acceleration History')
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration (m/s²)')
    plt.legend(['Ax', 'Ay'])

    plt.tight_layout()
    plt.grid()


def graph_kinematics_realtime(p_history, v_history, a_history, t_history):
    """
    Plots kinematics data on the same figure without opening a new window each time.

    Args:
    p_history (np.ndarray): Position history of shape (N, 6).
    v_history (np.ndarray): Velocity history of shape (N, 6).
    a_history (np.ndarray): Acceleration history of shape (N, 3).
    t_history (np.ndarray): Time history of shape (N,).
    """
    plt.ion()  # Turn on interactive mode
    if not hasattr(graph_kinematics_realtime, "fig"):
        graph_kinematics_realtime.fig, graph_kinematics_realtime.axes = plt.subplots(3, 1, figsize=(12, 8))
    fig = graph_kinematics_realtime.fig
    axes = graph_kinematics_realtime.axes

    axes[0].cla()
    axes[0].plot(t_history, p_history[:, 0], label='X')
    axes[0].plot(t_history, p_history[:, 1], label='Y')
    axes[0].set_title('Position History')
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Position (m)')
    axes[0].legend(['X', 'Y'])
    axes[0].grid()

    axes[1].cla()
    axes[1].plot(t_history, v_history[:, 0], label='Vx')
    axes[1].plot(t_history, v_history[:, 1], label='Vy')
    axes[1].set_title('Velocity History')
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Velocity (m/s)')
    axes[1].legend(['Vx', 'Vy'])
    axes[1].grid()

    axes[2].cla()
    axes[2].plot(t_history, a_history[:, 0], label='Ax')
    axes[2].plot(t_history, a_history[:, 1], label='Ay')
    axes[2].set_title('Acceleration History')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Acceleration (m/s²)')
    axes[2].legend(['Ax', 'Ay'])
    axes[2].grid()

    fig.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()
    plt.pause(0.001)
    


# Example usage:
if __name__ == "__main__":

    # deaband_test_data = np.array([[9.5, 0.01, 0.2, -0.01, 0.3, -0.3, 0],
    # [9.7, 0.04, -0.03, 0.2, -0.01, 0.06, 0]])
    # moving_average_test_data = np.array([[1, 0.0, 2, 0, 0, 0, 0],
    # [3, 2, 4, 0, 0, 0, 0]])
    # kinematic_test_data = np.array([[0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0],
    # [1, 1 , 0.0, 0.0, 0.0, 0.0, 0.0],
    # [2, 1 , 0.0, 0.0, 0.0, 0.0, 0.0]])
    # # At t=1s should be at pose (0.5, 0.0, 0.0) with vel (1.0, 0.0, 0.0)
    # # At t=2s should be at pose (2, 0.0, 0.0) with vel (2.0, 0.0, 0.0)

    # convert_time_test_data = np.array([[1000, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    # [1500, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    i = 0
    
    while True:
        if i == 10:
            break
        i += 1
        if i == 1:
            csv_file = "imu_trial1.csv"
        if i == 2:
            csv_file = "imu_trial2.csv"
        if i == 3:
            csv_file = "imu_trial3.csv"
        if i == 4:
            csv_file = "imu_trial4.csv"
        if i == 5:
            csv_file = "imu_trial5.csv"
        if i == 6:
            csv_file = "imu_trial6.csv"
        if i == 7:
            csv_file = "imu_trial7.csv"
        if i == 8:
            csv_file = "imu_trial8.csv"
        if i == 9:
            csv_file = "imu_trial9.csv"
        if i == 10:
            csv_file = "imu_trial10.csv"
            
        data_array = load_data(csv_file)
        data_array = convert_time_data_to_seconds(data_array)
        data_array = remove_gravity(data_array)
        # dead_data = deadband_low(data_array, eps=0.01)

        #print("Data shape:", data_array.shape)
        #print(data_array[0,:])

        # dead_data = deadband_low(deaband_test_data, eps=0.1)
        # print(dead_data[:2])
        # smooth_data = moving_average(moving_average_test_data, 1)
        # print(smooth_data[:2])

        p, v = initalize_position_velocity()

        # data_array = moving_average(data_array, window_size=5)
        # data_array = average_every_n_rows(data_array, n=5)
        data_array = moving_average(data_array, window_size=5)

        data_array[:, 1:4] = deadband_low(data_array[:, 1:4], eps=0)
        data_array[:, 4:7] = deadband_low(data_array[:, 4:7], eps=0.0) # angular deadband in degrees

        p, v, t_history, a_history, v_history, p_history = update_pose_and_velocity(p, v, data_array, zero_velocity_update=False)


        graph_kinematics(p_history, v_history, a_history, t_history)
        graph_orientation(p_history, v_history, t_history)
        graph_x_vs_y(p_history)

        final_data = combine_history(a_history, v_history, p_history)
        save_to_csv(final_data, "output_"+csv_file)
        # print("Final position:\n", p)
        # print("Final velocity:\n", v)
        # print("Position history:\n", p_history)
        # print("Velocity history:\n", v_history)
        # print("Acceleration history:\n", a_history)
        # final_combined = combine_history(a_history, v_history, p_history)
        # print("Combined history:\n", final_combined)
        # converted_data = convert_time_data_to_seconds(convert_time_test_data)
        # print(converted_data[:2])
