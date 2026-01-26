# -- coding: UTF-8
import argparse
import collections
import os
import shutil
import time
from collections import deque
from pathlib import Path

import cv2
import dm_env
import numpy as np
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, JointState

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import combine_feature_dicts, hw_to_dataset_features


def ros_image_to_numpy(msg):
    encoding = msg.encoding.lower()
    if encoding in ("rgb8", "bgr8"):
        dtype = np.uint8
        channels = 3
    elif encoding in ("mono8",):
        dtype = np.uint8
        channels = 1
    elif encoding in ("mono16", "16uc1"):
        dtype = np.uint16
        channels = 1
    else:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")
    data = np.frombuffer(msg.data, dtype=dtype)
    bytes_per_pixel = np.dtype(dtype).itemsize * channels
    row_stride = msg.step // bytes_per_pixel
    if channels == 1:
        image = data.reshape((msg.height, row_stride))[:, : msg.width]
    else:
        image = data.reshape((msg.height, row_stride, channels))[:, : msg.width, :]
    if encoding == "bgr8":
        image = image[..., ::-1]
    return np.ascontiguousarray(image)


def build_state_vector(observation):
    parts = [
        ("qpos", observation["qpos"]),
        ("qvel", observation["qvel"]),
        ("effort", observation["effort"]),
        ("base_vel", observation["base_vel"]),
    ]
    state_chunks = []
    state_names = []
    for prefix, values in parts:
        values = np.asarray(values)
        state_chunks.append(values)
        for idx in range(values.shape[0]):
            state_names.append(f"{prefix}_{idx}")
    return np.concatenate(state_chunks, axis=0), state_names


def build_action_names(action):
    action = np.asarray(action)
    return [f"action_{idx}" for idx in range(action.shape[0])]


def build_lerobot_features(action_sample, observation_sample, use_videos):
    state_vector, state_names = build_state_vector(observation_sample)
    action_names = build_action_names(action_sample)
    obs_features = {name: float for name in state_names}
    for cam_name, image in observation_sample["images"].items():
        obs_features[cam_name] = image.shape
    action_features = {name: float for name in action_names}
    return (
        combine_feature_dicts(
            hw_to_dataset_features(obs_features, "observation", use_video=use_videos),
            hw_to_dataset_features(action_features, "action", use_video=use_videos),
        ),
        state_names,
        action_names,
    )


def prepare_dataset_root(dataset_root, overwrite):
    if dataset_root.exists() and overwrite:
        shutil.rmtree(dataset_root)


def get_or_create_dataset(args, dataset_root, features):
    if dataset_root.exists() and not args.overwrite:
        dataset = LeRobotDataset(
            repo_id=args.repo_id,
            root=dataset_root,
            download_videos=False,
        )
        dataset_has_videos = dataset.meta.video_path is not None
        if dataset_has_videos != args.use_videos:
            raise ValueError(
                "Existing dataset video setting does not match --use_videos. "
                f"Existing has videos={dataset_has_videos}, requested={args.use_videos}."
            )
        return dataset, False
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.frame_rate,
        features=features,
        root=dataset_root,
        robot_type=args.robot_type,
        use_videos=args.use_videos,
        image_writer_threads=args.image_writer_threads,
    )
    return dataset, True


def save_data(args, timesteps, actions, dataset_root):
    if not actions or not timesteps:
        raise ValueError("No data collected, skip saving.")

    sample_ts = timesteps[0]
    sample_action = actions[0]
    features, _, _ = build_lerobot_features(
        sample_action, sample_ts.observation, args.use_videos
    )

    dataset, is_new = get_or_create_dataset(args, dataset_root, features)
    if args.use_videos and dataset.meta.video_path is None:
        raise ValueError(
            "Dataset was created without video support. "
            "Re-run with --overwrite or set --no-use-videos."
        )
    if args.episode_idx is None:
        episode_index = dataset.meta.total_episodes
    else:
        episode_index = args.episode_idx
        if episode_index < dataset.meta.total_episodes:
            raise ValueError(
                f"episode_idx {episode_index} already exists in dataset with {dataset.meta.total_episodes} episodes."
            )
    dataset.episode_buffer = dataset.create_episode_buffer(episode_index=episode_index)

    while actions:
        action = actions.pop(0)
        ts = timesteps.pop(0)
        state_vector, _ = build_state_vector(ts.observation)
        frame = {
            "observation.state": state_vector.astype(np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "task": args.task_name,
        }
        for cam_name, image in ts.observation["images"].items():
            frame[f"observation.images.{cam_name}"] = image
        dataset.add_frame(frame)

    dataset.save_episode()
    dataset.finalize()
    if args.use_videos:
        images_root = dataset_root / "images"
        if images_root.exists():
            shutil.rmtree(images_root)
        print(f"\033[32m\nSaved LeRobot episode videos under: {dataset_root / 'videos'}\033[0m\n")
    else:
        print(f"\033[32m\nSaved LeRobot episode images under: {dataset_root / 'images'}\033[0m\n")


class RosOperator:
    def __init__(self, args):
        self.robot_base_deque = None
        self.puppet_arm_right_deque = None
        self.puppet_arm_left_deque = None
        self.master_arm_right_deque = None
        self.master_arm_left_deque = None
        self.img_front_deque = None
        self.img_right_deque = None
        self.img_left_deque = None
        self.img_front_depth_deque = None
        self.img_right_depth_deque = None
        self.img_left_depth_deque = None
        self.args = args
        self.init()
        self.init_ros()

    def init(self):
        self.img_left_deque = deque()
        self.img_right_deque = deque()
        self.img_front_deque = deque()
        self.img_left_depth_deque = deque()
        self.img_right_depth_deque = deque()
        self.img_front_depth_deque = deque()
        self.master_arm_left_deque = deque()
        self.master_arm_right_deque = deque()
        self.puppet_arm_left_deque = deque()
        self.puppet_arm_right_deque = deque()
        self.robot_base_deque = deque()

    def get_frame(self):
        if len(self.img_left_deque) == 0 or len(self.img_right_deque) == 0 or len(self.img_front_deque) == 0 or (
            self.args.use_depth_image
            and (
                len(self.img_left_depth_deque) == 0
                or len(self.img_right_depth_deque) == 0
                or len(self.img_front_depth_deque) == 0
            )
        ):
            return False
        if self.args.use_depth_image:
            frame_time = min(
                [
                    self.img_left_deque[-1].header.stamp.to_sec(),
                    self.img_right_deque[-1].header.stamp.to_sec(),
                    self.img_front_deque[-1].header.stamp.to_sec(),
                    self.img_left_depth_deque[-1].header.stamp.to_sec(),
                    self.img_right_depth_deque[-1].header.stamp.to_sec(),
                    self.img_front_depth_deque[-1].header.stamp.to_sec(),
                ]
            )
        else:
            frame_time = min(
                [
                    self.img_left_deque[-1].header.stamp.to_sec(),
                    self.img_right_deque[-1].header.stamp.to_sec(),
                    self.img_front_deque[-1].header.stamp.to_sec(),
                ]
            )

        if len(self.img_left_deque) == 0 or self.img_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.img_right_deque) == 0 or self.img_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.img_front_deque) == 0 or self.img_front_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if len(self.master_arm_left_deque) == 0 or self.master_arm_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if (
            len(self.master_arm_right_deque) == 0
            or self.master_arm_right_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.puppet_arm_left_deque) == 0
            or self.puppet_arm_left_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if (
            len(self.puppet_arm_right_deque) == 0
            or self.puppet_arm_right_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if self.args.use_depth_image and (
            len(self.img_left_depth_deque) == 0
            or self.img_left_depth_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if self.args.use_depth_image and (
            len(self.img_right_depth_deque) == 0
            or self.img_right_depth_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if self.args.use_depth_image and (
            len(self.img_front_depth_deque) == 0
            or self.img_front_depth_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False
        if self.args.use_robot_base and (
            len(self.robot_base_deque) == 0 or self.robot_base_deque[-1].header.stamp.to_sec() < frame_time
        ):
            return False

        while self.img_left_deque[0].header.stamp.to_sec() < frame_time:
            self.img_left_deque.popleft()
        img_left = ros_image_to_numpy(self.img_left_deque.popleft())

        while self.img_right_deque[0].header.stamp.to_sec() < frame_time:
            self.img_right_deque.popleft()
        img_right = ros_image_to_numpy(self.img_right_deque.popleft())

        while self.img_front_deque[0].header.stamp.to_sec() < frame_time:
            self.img_front_deque.popleft()
        img_front = ros_image_to_numpy(self.img_front_deque.popleft())

        while self.master_arm_left_deque[0].header.stamp.to_sec() < frame_time:
            self.master_arm_left_deque.popleft()
        master_arm_left = self.master_arm_left_deque.popleft()

        while self.master_arm_right_deque[0].header.stamp.to_sec() < frame_time:
            self.master_arm_right_deque.popleft()
        master_arm_right = self.master_arm_right_deque.popleft()

        while self.puppet_arm_left_deque[0].header.stamp.to_sec() < frame_time:
            self.puppet_arm_left_deque.popleft()
        puppet_arm_left = self.puppet_arm_left_deque.popleft()

        while self.puppet_arm_right_deque[0].header.stamp.to_sec() < frame_time:
            self.puppet_arm_right_deque.popleft()
        puppet_arm_right = self.puppet_arm_right_deque.popleft()

        img_left_depth = None
        if self.args.use_depth_image:
            while self.img_left_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_left_depth_deque.popleft()
            img_left_depth = ros_image_to_numpy(self.img_left_depth_deque.popleft())
            top, bottom, left, right = 40, 40, 0, 0
            img_left_depth = cv2.copyMakeBorder(img_left_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        img_right_depth = None
        if self.args.use_depth_image:
            while self.img_right_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_right_depth_deque.popleft()
            img_right_depth = ros_image_to_numpy(self.img_right_depth_deque.popleft())
        top, bottom, left, right = 40, 40, 0, 0
        img_right_depth = cv2.copyMakeBorder(img_right_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        img_front_depth = None
        if self.args.use_depth_image:
            while self.img_front_depth_deque[0].header.stamp.to_sec() < frame_time:
                self.img_front_depth_deque.popleft()
            img_front_depth = ros_image_to_numpy(self.img_front_depth_deque.popleft())
        top, bottom, left, right = 40, 40, 0, 0
        img_front_depth = cv2.copyMakeBorder(img_front_depth, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0)

        robot_base = None
        if self.args.use_robot_base:
            while self.robot_base_deque[0].header.stamp.to_sec() < frame_time:
                self.robot_base_deque.popleft()
            robot_base = self.robot_base_deque.popleft()

        return (
            frame_time,
            img_front,
            img_left,
            img_right,
            img_front_depth,
            img_left_depth,
            img_right_depth,
            puppet_arm_left,
            puppet_arm_right,
            master_arm_left,
            master_arm_right,
            robot_base,
        )

    def img_left_callback(self, msg):
        if len(self.img_left_deque) >= 2000:
            self.img_left_deque.popleft()
        self.img_left_deque.append(msg)

    def img_right_callback(self, msg):
        if len(self.img_right_deque) >= 2000:
            self.img_right_deque.popleft()
        self.img_right_deque.append(msg)

    def img_front_callback(self, msg):
        if len(self.img_front_deque) >= 2000:
            self.img_front_deque.popleft()
        self.img_front_deque.append(msg)

    def img_left_depth_callback(self, msg):
        if len(self.img_left_depth_deque) >= 2000:
            self.img_left_depth_deque.popleft()
        self.img_left_depth_deque.append(msg)

    def img_right_depth_callback(self, msg):
        if len(self.img_right_depth_deque) >= 2000:
            self.img_right_depth_deque.popleft()
        self.img_right_depth_deque.append(msg)

    def img_front_depth_callback(self, msg):
        if len(self.img_front_depth_deque) >= 2000:
            self.img_front_depth_deque.popleft()
        self.img_front_depth_deque.append(msg)

    def master_arm_left_callback(self, msg):
        if len(self.master_arm_left_deque) >= 2000:
            self.master_arm_left_deque.popleft()
        self.master_arm_left_deque.append(msg)

    def master_arm_right_callback(self, msg):
        if len(self.master_arm_right_deque) >= 2000:
            self.master_arm_right_deque.popleft()
        self.master_arm_right_deque.append(msg)

    def puppet_arm_left_callback(self, msg):
        if len(self.puppet_arm_left_deque) >= 2000:
            self.puppet_arm_left_deque.popleft()
        self.puppet_arm_left_deque.append(msg)

    def puppet_arm_right_callback(self, msg):
        if len(self.puppet_arm_right_deque) >= 2000:
            self.puppet_arm_right_deque.popleft()
        self.puppet_arm_right_deque.append(msg)

    def robot_base_callback(self, msg):
        if len(self.robot_base_deque) >= 2000:
            self.robot_base_deque.popleft()
        self.robot_base_deque.append(msg)

    def init_ros(self):
        rospy.init_node("record_episodes", anonymous=True)
        rospy.Subscriber(self.args.img_left_topic, Image, self.img_left_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_right_topic, Image, self.img_right_callback, queue_size=1000, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_front_topic, Image, self.img_front_callback, queue_size=1000, tcp_nodelay=True)
        if self.args.use_depth_image:
            rospy.Subscriber(
                self.args.img_left_depth_topic, Image, self.img_left_depth_callback, queue_size=1000, tcp_nodelay=True
            )
            rospy.Subscriber(
                self.args.img_right_depth_topic,
                Image,
                self.img_right_depth_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )
            rospy.Subscriber(
                self.args.img_front_depth_topic,
                Image,
                self.img_front_depth_callback,
                queue_size=1000,
                tcp_nodelay=True,
            )

        rospy.Subscriber(
            self.args.master_arm_left_topic, JointState, self.master_arm_left_callback, queue_size=1000, tcp_nodelay=True
        )
        rospy.Subscriber(
            self.args.master_arm_right_topic,
            JointState,
            self.master_arm_right_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            self.args.puppet_arm_left_topic, JointState, self.puppet_arm_left_callback, queue_size=1000, tcp_nodelay=True
        )
        rospy.Subscriber(
            self.args.puppet_arm_right_topic,
            JointState,
            self.puppet_arm_right_callback,
            queue_size=1000,
            tcp_nodelay=True,
        )
        rospy.Subscriber(self.args.robot_base_topic, Odometry, self.robot_base_callback, queue_size=1000, tcp_nodelay=True)

    def process(self):
        timesteps = []
        actions = []
        count = 0
        rate = rospy.Rate(self.args.frame_rate)
        print_flag = True

        while (count < self.args.max_timesteps + 1) and not rospy.is_shutdown():
            result = self.get_frame()
            if not result:
                if print_flag:
                    print("syn fail")
                    print_flag = False
                rate.sleep()
                continue
            print_flag = True
            count += 1
            (
                frame_time,
                img_front,
                img_left,
                img_right,
                img_front_depth,
                img_left_depth,
                img_right_depth,
                puppet_arm_left,
                puppet_arm_right,
                master_arm_left,
                master_arm_right,
                robot_base,
            ) = result
            image_dict = {
                self.args.camera_names[0]: img_front,
                self.args.camera_names[1]: img_left,
                self.args.camera_names[2]: img_right,
            }

            obs = collections.OrderedDict()
            obs["images"] = image_dict
            if self.args.use_depth_image:
                image_dict_depth = {
                    self.args.camera_names[0]: img_front_depth,
                    self.args.camera_names[1]: img_left_depth,
                    self.args.camera_names[2]: img_right_depth,
                }
                obs["images_depth"] = image_dict_depth
            obs["qpos"] = np.concatenate(
                (np.array(puppet_arm_left.position), np.array(puppet_arm_right.position)), axis=0
            )
            obs["qvel"] = np.concatenate(
                (np.array(puppet_arm_left.velocity), np.array(puppet_arm_right.velocity)), axis=0
            )
            obs["effort"] = np.concatenate(
                (np.array(puppet_arm_left.effort), np.array(puppet_arm_right.effort)), axis=0
            )
            if self.args.use_robot_base:
                obs["base_vel"] = [robot_base.twist.twist.linear.x, robot_base.twist.twist.angular.z]
            else:
                obs["base_vel"] = [0.0, 0.0]
            if count == 1:
                ts = dm_env.TimeStep(
                    step_type=dm_env.StepType.FIRST,
                    reward=None,
                    discount=None,
                    observation=obs,
                )
                timesteps.append(ts)
                continue

            ts = dm_env.TimeStep(
                step_type=dm_env.StepType.MID,
                reward=None,
                discount=None,
                observation=obs,
            )

            action = np.concatenate((np.array(master_arm_left.position), np.array(master_arm_right.position)), axis=0)
            actions.append(action)
            timesteps.append(ts)
            print("Frame data: ", count)
            if rospy.is_shutdown():
                exit(-1)
            rate.sleep()

        print("len(timesteps): ", len(timesteps))
        print("len(actions)  : ", len(actions))
        return timesteps, actions


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", action="store", type=str, help="Dataset_dir.", default="./data")
    parser.add_argument("--repo_id", action="store", type=str, help="LeRobot repo_id.", default="lerobot/agilex_cobot_magic")
    parser.add_argument(
        "--task_name", action="store", type=str, help="Task name.", default="aloha_mobile_dummy"
    )
    parser.add_argument("--episode_idx", action="store", type=int, help="Episode index.", default=None)
    parser.add_argument("--max_timesteps", action="store", type=int, help="Max_timesteps.", default=500)
    parser.add_argument(
        "--camera_names",
        action="store",
        type=str,
        help="camera_names",
        default=["cam_high", "cam_left_wrist", "cam_right_wrist"],
    )
    parser.add_argument("--img_front_topic", action="store", type=str, help="img_front_topic", default="/camera_f/color/image_raw")
    parser.add_argument("--img_left_topic", action="store", type=str, help="img_left_topic", default="/camera_l/color/image_raw")
    parser.add_argument("--img_right_topic", action="store", type=str, help="img_right_topic", default="/camera_r/color/image_raw")
    parser.add_argument("--img_front_depth_topic", action="store", type=str, help="img_front_depth_topic", default="/camera_f/depth/image_raw")
    parser.add_argument("--img_left_depth_topic", action="store", type=str, help="img_left_depth_topic", default="/camera_l/depth/image_raw")
    parser.add_argument("--img_right_depth_topic", action="store", type=str, help="img_right_depth_topic", default="/camera_r/depth/image_raw")
    parser.add_argument("--master_arm_left_topic", action="store", type=str, help="master_arm_left_topic", default="/master/joint_left")
    parser.add_argument("--master_arm_right_topic", action="store", type=str, help="master_arm_right_topic", default="/master/joint_right")
    parser.add_argument("--puppet_arm_left_topic", action="store", type=str, help="puppet_arm_left_topic", default="/puppet/joint_left")
    parser.add_argument("--puppet_arm_right_topic", action="store", type=str, help="puppet_arm_right_topic", default="/puppet/joint_right")
    parser.add_argument("--robot_base_topic", action="store", type=str, help="robot_base_topic", default="/odom")
    parser.add_argument(
        "--use_robot_base",
        action=argparse.BooleanOptionalAction,
        help="use_robot_base",
        default=False,
    )
    parser.add_argument(
        "--use_depth_image",
        action=argparse.BooleanOptionalAction,
        help="use_depth_image",
        default=False,
    )
    parser.add_argument(
        "--use_videos",
        action=argparse.BooleanOptionalAction,
        help="use_videos (mp4 encoding)",
        default=True,
    )
    parser.add_argument(
        "--image_writer_threads", action="store", type=int, help="image_writer_threads", default=0
    )
    parser.add_argument("--frame_rate", action="store", type=int, help="frame_rate", default=30)
    parser.add_argument("--robot_type", action="store", type=str, help="robot_type", default=None)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing dataset directory if it already exists.",
    )
    args = parser.parse_args()
    return args


def main():
    args = get_arguments()
    ros_operator = RosOperator(args)
    timesteps, actions = ros_operator.process()
    dataset_root = Path(args.dataset_dir) / args.repo_id

    if len(actions) < args.max_timesteps:
        print(
            "\033[31m\nSave failure, please record %s timesteps of data.\033[0m\n" % args.max_timesteps
        )
        exit(-1)

    prepare_dataset_root(dataset_root, args.overwrite)
    #os.makedirs(dataset_root, exist_ok=True)
    save_data(args, timesteps, actions, dataset_root)


if __name__ == "__main__":
    main()

# python scripts/collect_data_lzc.py --dataset_dir ~/data --max_timesteps 100 --episode_idx 0
