import numpy as np
import csv
import matplotlib.pyplot as plt


def load_data(csv_file):
    data = []
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip the header line
        for row in reader:
            data.append([float(x) for x in row])
    return np.array(data)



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

def graph_data(list_of_csv_files, labels):
    plt.figure()
    for i, csv_file in enumerate(list_of_csv_files):
        data_array = load_data(csv_file)
        plt.plot(data_array[:, 9], label=labels[i])

    plt.figure()
    for i, csv_file in enumerate(list_of_csv_files):
        data_array = load_data(csv_file)
        plt.plot(data_array[:, 10], label=labels[i])

    plt.figure()
    for i, csv_file in enumerate(list_of_csv_files):
        data_array = load_data(csv_file)
        plt.plot(data_array[:, 0], label=labels[i])
        plt.title('Linear Acceleration x over Time')

    plt.figure()
    for i, csv_file in enumerate(list_of_csv_files):
        data_array = load_data(csv_file)
        plt.plot(data_array[:, 1], label=labels[i])
        plt.title('Linear Acceleration y over Time')


    plt.legend()
    plt.show()

if __name__ == "__main__":
    # Example usage
    list_of_csv_files = ["output_imu_trial1.csv", "output_imu_trial2.csv", "output_imu_trial3.csv", "output_imu_trial4.csv", "output_imu_trial5.csv",
                         "output_imu_trial6.csv", "output_imu_trial7.csv", "output_imu_trial8.csv", "output_imu_trial9.csv", "output_imu_trial10.csv"]
    list_of_csv_files = ["output_imu_trial6.csv", "output_imu_trial7.csv", "output_imu_trial8.csv", "output_imu_trial9.csv", "output_imu_trial10.csv"]
    labels = ["Dataset 1", "Dataset 2", "Dataset 3", "Dataset 4", "Dataset 5", "Dataset 6", "Dataset 7", "Dataset 8", "Dataset 9", "Dataset 10"]
    graph_data(list_of_csv_files, labels)
