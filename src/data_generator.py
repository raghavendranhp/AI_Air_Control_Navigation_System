import os
import numpy as np
import pandas as pd

def generate_flight_data(num_samples: int = 5000) -> pd.DataFrame:
    """
    generates synthetic flight data based on mathematical correlations rather than pure noise.

    parameters:
        num_samples (int): the number of synthetic flight records to generate. default is 5000.

    returns:
        pd.DataFrame: a pandas dataframe containing the generated flight metrics.
    """
    #define fixed waypoints for routes
    waypoints = [
        (0.0, 0.0),
        (100.0, 0.0),
        (100.0, 100.0),
        (0.0, 100.0)
    ]
    num_waypoints = len(waypoints)

    data = []

    for i in range(num_samples):
        #select a starting and ending waypoint deterministically based on index
        start_idx = i % num_waypoints
        end_idx = (i + 1) % num_waypoints
        
        start_wp = waypoints[start_idx]
        end_wp = waypoints[end_idx]

        #calculate basic euclidean distance
        distance_nm = np.sqrt((end_wp[0] - start_wp[0])**2 + (end_wp[1] - start_wp[1])**2)

        #weather severity influences operational factors
        #we use modulo operations to create structured variance instead of random noise
        weather_severity = (i % 100) / 100.0
        
        #air traffic density follows a sine wave pattern over time
        traffic_density = np.abs(np.sin(i / 10.0))

        #base operational metrics
        base_altitude = 35000.0
        base_speed = 500.0

        #weather impact calculations
        #severe weather causes altitude drops and route deviations
        if weather_severity > 0.5:
            altitude = base_altitude - (weather_severity * 5000.0)
            route_deviation_nm = weather_severity * 20.0
            delay_minutes = (weather_severity * 30.0) + (traffic_density * 15.0)
            speed = base_speed - (weather_severity * 50.0)
        else:
            altitude = base_altitude
            route_deviation_nm = 0.0
            delay_minutes = traffic_density * 10.0
            speed = base_speed

        #calculate conflict probability based on traffic and deviations
        conflict_risk = traffic_density * 0.5 + (route_deviation_nm / 20.0) * 0.5
        conflict_detected = 1 if conflict_risk > 0.75 else 0

        #target path efficiency calculation (1.0 is optimal)
        efficiency = 1.0 - (route_deviation_nm / distance_nm) if distance_nm > 0 else 1.0

        record = {
            "flight_id": f"flt_{i:04d}",
            "start_x": start_wp[0],
            "start_y": start_wp[1],
            "end_x": end_wp[0],
            "end_y": end_wp[1],
            "distance_nm": round(distance_nm, 2),
            "weather_severity": round(weather_severity, 2),
            "traffic_density": round(traffic_density, 2),
            "altitude_ft": round(altitude, 2),
            "speed_kts": round(speed, 2),
            "route_deviation_nm": round(route_deviation_nm, 2),
            "delay_minutes": round(delay_minutes, 2),
            "conflict_detected": conflict_detected,
            "path_efficiency": round(efficiency, 4)
        }
        data.append(record)

    df = pd.DataFrame(data)
    return df

def save_data(df: pd.DataFrame, output_dir: str = "data", filename: str = "flight_data.csv") -> None:
    """
    saves the generated dataframe to a specified csv file.

    parameters:
        df (pd.DataFrame): the dataframe to save.
        output_dir (str): the directory to save the file in.
        filename (str): the name of the output csv file.
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    df.to_csv(filepath, index=False)

if __name__ == "__main__":
    #generate and save the synthetic dataset
    dataset = generate_flight_data(5000)
    save_data(dataset)
