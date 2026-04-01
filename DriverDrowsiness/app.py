import argparse

from src.detect import run_detection


def main():
    parser = argparse.ArgumentParser(description="Driver Drowsiness Detection - Real-time app")
    parser.add_argument("--model_path", type=str, default="models/eye_state_cnn.keras", help="Trained model path")
    parser.add_argument("--alarm_sound_path", type=str, default="assets/alarm.wav", help="Alarm sound file path")
    parser.add_argument(
        "--close_duration_threshold",
        type=float,
        default=2.0,
        help="Seconds eyes must stay closed before alarm",
    )
    parser.add_argument("--ear_threshold", type=float, default=0.21, help="EAR threshold for closed eye")
    parser.add_argument(
        "--eye_open_prob_threshold",
        type=float,
        default=0.5,
        help="CNN open-eye probability threshold",
    )
    parser.add_argument("--camera_index", type=int, default=0, help="Webcam index")
    args = parser.parse_args()

    run_detection(
        model_path=args.model_path,
        alarm_sound_path=args.alarm_sound_path,
        close_duration_threshold=args.close_duration_threshold,
        ear_threshold=args.ear_threshold,
        eye_open_prob_threshold=args.eye_open_prob_threshold,
        camera_index=args.camera_index,
    )


if __name__ == "__main__":
    main()
