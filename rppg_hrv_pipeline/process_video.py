import cv2
import numpy as np
import scipy.signal
import pyhrv.time_domain as td
import pyhrv.frequency_domain as fd
import argparse
import os
import json

def extract_ppg_signal(video_path):
    """
    Extracts a raw PPG signal from a video file.

    Args:
        video_path (str): The path to the video file.

    Returns:
        tuple: A tuple containing the PPG signal (list of floats) and the video's FPS.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    ppg_signal = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Define a region of interest (ROI) in the center of the frame
        height, width, _ = frame.shape
        roi_x = int(width * 0.4)
        roi_y = int(height * 0.2)
        roi_w = int(width * 0.2)
        roi_h = int(height * 0.2)
        roi = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]

        # Use the green channel for PPG signal extraction
        green_channel = roi[:, :, 1]
        avg_green = np.mean(green_channel)
        ppg_signal.append(avg_green)

    cap.release()
    return ppg_signal, fps

def process_ppg_signal(ppg_signal, fps, output_path=None):
    """
    Processes the raw PPG signal to find RR-intervals (NNI).

    Args:
        ppg_signal (list): The raw PPG signal.
        fps (float): The frames per second of the video.
        output_path (str, optional): Path to save the signal and peaks. Defaults to None.

    Returns:
        list: A list of NN-intervals in milliseconds.
    """
    # Detrend the signal
    detrended_signal = scipy.signal.detrend(ppg_signal)

    # Filter the signal to isolate heart rate frequencies
    low_cutoff = 0.5  # Hz
    high_cutoff = 3.0  # Hz
    b, a = scipy.signal.butter(4, [low_cutoff, high_cutoff], btype='band', fs=fps)
    filtered_signal = scipy.signal.filtfilt(b, a, detrended_signal)

    # Find peaks in the signal
    peaks, _ = scipy.signal.find_peaks(filtered_signal, distance=int(fps * 0.3))

    # Save signal and peaks if an output path is provided
    if output_path:
        with open(output_path, 'w') as f:
            json.dump({
                'signal': filtered_signal.tolist(),
                'peaks': peaks.tolist(),
                'fps': fps
            }, f)

    # Calculate NN-intervals in milliseconds for pyhrv
    nni = np.diff(peaks) / fps * 1000

    return nni

def main():
    parser = argparse.ArgumentParser(description="Process a video file to extract HRV metrics.")
    parser.add_argument('video_path', type=str, help="The path to the video file.")
    parser.add_argument('--out_signal', type=str, help="Path to save the processed signal and peaks.", default=None)
    args = parser.parse_args()

    video_path = args.video_path

    if not os.path.exists(video_path):
        print(f"Error: Video file not found at {video_path}")
        return

    try:
        print(f"Processing video: {video_path}")
        ppg_signal, fps = extract_ppg_signal(video_path)

        print(f"Extracted raw PPG signal with {len(ppg_signal)} data points. FPS: {fps}")

        nni = process_ppg_signal(ppg_signal, fps, args.out_signal)

        if len(nni) < 5: # pyhrv may require more data points for some calculations
            print("Not enough NN-intervals found to perform robust HRV analysis.")
            return

        print(f"Found {len(nni)} NN-intervals.")

        # Perform HRV analysis using pyhrv
        time_domain_features = td.time_domain(nni=nni)
        freq_domain_features = fd.welch_psd(nni=nni, show=False)

        print("\n--- HRV Analysis Results (using pyhrv) ---")
        print("\nTime Domain Features:")
        for key in time_domain_features.keys():
            print(f"  {key}: {time_domain_features[key]}")

        print("\nFrequency Domain Features (Welch's Method):")
        print(f"  VLF Power: {freq_domain_features['fft_abs'][0]} ms^2")
        print(f"  LF Power: {freq_domain_features['fft_abs'][1]} ms^2")
        print(f"  HF Power: {freq_domain_features['fft_abs'][2]} ms^2")
        print(f"  LF/HF Ratio: {freq_domain_features['fft_ratio']}")
        print(f"  Total Power: {freq_domain_features['fft_total']} ms^2")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
