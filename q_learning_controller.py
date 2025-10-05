import os
import random
import pickle
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np


class QLearningController:
    """
    A Q-learning based controller that follows a small colored object in the image.

    Discrete state design (default, 6 states):
      0: target far-left
      1: target left
      2: target centered
      3: target right
      4: target far-right
      5: target lost (not visible)

    Discrete actions (default, 3 actions):
      0: turn left
      1: go straight
      2: turn right

    The controller extracts a state from a camera frame by locating the target object
    using HSV color thresholding, computing its horizontal offset from the image center,
    and discretizing that offset into one of the position bins above. If the object is
    not detected, the state becomes "lost".

    Use `choose_action(state)`, then map it to motor speeds using `perform_action(action)`.
    After observing the next state and reward, call `update_q_table(state, action, reward, next_state)`.
    """

    def __init__(
        self,
        n_states: int = 0,
        n_actions: int = 0,
        filename: str = "q_table.pkl",
        # Learning hyperparameters
        lr: float = 0.2,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        # Image processing defaults (HSV color for the small target object)
        default_hsv_lower: Tuple[int, int, int] = (40, 40, 40),   # green-ish lower bound
        default_hsv_upper: Tuple[int, int, int] = (80, 255, 255), # green-ish upper bound
        # State binning thresholds for normalized horizontal offset in [-1, 1]
        offset_bins: Tuple[float, float, float, float] = (-0.6, -0.2, 0.2, 0.6),
    ) -> None:
        # Core dimensions
        self.n_states: int = n_states if n_states > 0 else 6  # five position bins + lost
        self.n_actions: int = n_actions if n_actions > 0 else 3

        # Learning configuration
        self.lr: float = lr
        self.gamma: float = gamma
        self.epsilon: float = epsilon
        self.epsilon_min: float = epsilon_min
        self.epsilon_decay: float = epsilon_decay

        # Persistence
        self.filename: str = filename

        # Q-table
        self.q_table: np.ndarray = np.zeros((self.n_states, self.n_actions), dtype=np.float32)

        # Actions: 0 = left, 1 = forward, 2 = right
        self.action_list = [0, 1, 2]

        # Optional explicit action mapping (can be motor speed tuples or commands)
        self.actions: Dict[int, str] = {0: "LEFT", 1: "FORWARD", 2: "RIGHT"}

        # Image processing parameters
        self.default_hsv_lower = np.array(default_hsv_lower, dtype=np.uint8)
        self.default_hsv_upper = np.array(default_hsv_upper, dtype=np.uint8)

        # Discretization thresholds for normalized offset
        # Bins: (-inf, b0], (b0, b1], (b1, b2], (b2, b3], (b3, +inf)
        self.offset_bins = offset_bins

        # By convention, the last state is the "lost" state
        self.lost_state_index: int = self.n_states - 1

    # ===================== State Extraction =====================
    def Get_state(
        self,
        sensor_data: Union[np.ndarray, Dict[str, np.ndarray]],
        hsv_lower: Optional[Tuple[int, int, int]] = None,
        hsv_upper: Optional[Tuple[int, int, int]] = None,
    ) -> int:
        """
        Convert image/frame to a discrete state index based on the target object's
        horizontal position relative to the image center.

        Parameters:
        - sensor_data: Either a BGR image (numpy array) or a dict with key 'frame'.
        - hsv_lower/hsv_upper: Optional HSV bounds for the object's color.

        Returns:
        - state (int): Discrete state in [0, n_states-1], with n_states-1 reserved for "lost".
        """
        frame: Optional[np.ndarray]
        if isinstance(sensor_data, dict):
            frame = sensor_data.get("frame")
        else:
            frame = sensor_data

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return self.lost_state_index

        lower = np.array(hsv_lower, dtype=np.uint8) if hsv_lower is not None else self.default_hsv_lower
        upper = np.array(hsv_upper, dtype=np.uint8) if hsv_upper is not None else self.default_hsv_upper

        center_x = self._find_object_center_x(frame, lower, upper)
        if center_x is None:
            return self.lost_state_index

        frame_center_x = frame.shape[1] / 2.0
        normalized_offset = float((center_x - frame_center_x) / frame_center_x)  # [-1, 1]
        return self._discretize_offset(normalized_offset)

    def _find_object_center_x(
        self, frame_bgr: np.ndarray, hsv_lower: np.ndarray, hsv_upper: np.ndarray
    ) -> Optional[float]:
        """
        Find the x-coordinate of the largest detected object's centroid using HSV masking.
        Returns None if no object is found.
        """
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, hsv_lower, hsv_upper)

        # Morphological cleanup
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area < 50:  # ignore tiny noise
            return None

        moments = cv2.moments(largest)
        if moments["m00"] == 0:
            return None
        cx = moments["m10"] / moments["m00"]
        return float(cx)

    def _discretize_offset(self, offset: float) -> int:
        """
        Map a normalized horizontal offset in [-1, 1] to one of five bins 0..4.
        """
        b0, b1, b2, b3 = self.offset_bins
        if offset <= b0:
            return 0  # far-left
        if offset <= b1:
            return 1  # left
        if offset <= b2:
            return 2  # center
        if offset <= b3:
            return 3  # right
        return 4  # far-right

    # ===================== Reward Function =====================
    def Calculate_reward(self, state: int) -> float:
        """
        Reward shaping to encourage keeping the object centered.
        """
        if state == self.lost_state_index:
            return -3.0
        if state == 2:  # centered
            return +2.0
        if state in (1, 3):  # near center
            return +1.0
        return 0.0  # far-left or far-right

    # ===================== Q-learning Core =====================
    def update_q_table(self, state: int, action: int, reward: float, next_state: Optional[int]) -> None:
        """
        Standard Q-learning update:
          Q(s, a) <- Q(s, a) + lr * (reward + gamma * max_a' Q(s', a') - Q(s, a))
        """
        try:
            action_index = self.action_list.index(action)
        except ValueError:
            raise ValueError(f"Action {action} not in action_list {self.action_list}")

        current_q = self.q_table[state, action_index]
        if next_state is None:
            max_next_q = 0.0
        else:
            max_next_q = float(np.max(self.q_table[next_state]))

        td_target = reward + self.gamma * max_next_q
        td_error = td_target - current_q
        self.q_table[state, action_index] = current_q + self.lr * td_error

    def choose_action(self, state: int) -> int:
        """
        Epsilon-greedy action selection.
        """
        if random.random() < self.epsilon:
            return random.choice(self.action_list)

        q_values = self.q_table[state]
        max_q = np.max(q_values)
        best_indices = np.flatnonzero(q_values == max_q)
        chosen_index = int(random.choice(best_indices))
        return self.action_list[chosen_index]

    def decay_epsilon(self) -> None:
        """Decay exploration rate toward epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ===================== Action to Motor Mapping =====================
    def perform_action(self, action: int) -> Tuple[float, float]:
        """
        Translate a discrete action into differential drive motor speeds.

        Returns:
        - (left_speed, right_speed): both in [0.0, 1.0]
        """
        if action == 0:  # turn left
            return 0.35, 0.75
        if action == 1:  # forward
            return 0.65, 0.65
        if action == 2:  # turn right
            return 0.75, 0.35
        # Unknown action: stop
        return 0.0, 0.0

    # ===================== Persistence =====================
    def save_q_table(self) -> None:
        """
        Save the current Q-table and parameters to a file.

        Do not remove the required parameters: 'q_table', 'epsilon', 'n_action', 'n_states'.
        """
        payload = {
            "q_table": self.q_table,
            "epsilon": self.epsilon,
            "n_action": self.n_actions,
            "n_states": self.n_states,
            # Additional useful parameters
            "lr": self.lr,
            "gamma": self.gamma,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "offset_bins": self.offset_bins,
        }
        with open(self.filename, "wb") as f:
            pickle.dump(payload, f)

    def load_q_table(self) -> bool:
        """
        Load the Q-table and parameters from file, if it exists.
        """
        if not os.path.exists(self.filename):
            return False
        with open(self.filename, "rb") as f:
            data = pickle.load(f)

        self.q_table = data.get("q_table", self.q_table)
        self.epsilon = float(data.get("epsilon", self.epsilon))
        self.n_actions = int(data.get("n_action", self.n_actions))
        self.n_states = int(data.get("n_states", self.n_states))

        # Optional parameters
        self.lr = float(data.get("lr", self.lr))
        self.gamma = float(data.get("gamma", self.gamma))
        self.epsilon_min = float(data.get("epsilon_min", self.epsilon_min))
        self.epsilon_decay = float(data.get("epsilon_decay", self.epsilon_decay))
        self.offset_bins = tuple(data.get("offset_bins", self.offset_bins))

        # Re-derive attributes if dimensions changed
        self.lost_state_index = self.n_states - 1
        if self.q_table.shape != (self.n_states, self.n_actions):
            # Resize or reinitialize safely
            new_q = np.zeros((self.n_states, self.n_actions), dtype=np.float32)
            h = min(self.q_table.shape[0], new_q.shape[0])
            w = min(self.q_table.shape[1], new_q.shape[1])
            if h > 0 and w > 0:
                new_q[:h, :w] = self.q_table[:h, :w]
            self.q_table = new_q
        return True

    # ===================== Convenience Loop Helpers =====================
    def step(
        self,
        frame: np.ndarray,
        next_frame: Optional[np.ndarray] = None,
        hsv_lower: Optional[Tuple[int, int, int]] = None,
        hsv_upper: Optional[Tuple[int, int, int]] = None,
        auto_decay_epsilon: bool = True,
    ) -> Tuple[int, int, float, Tuple[float, float]]:
        """
        Single control step helper:
        - Compute current state from `frame`
        - Choose action
        - Optionally compute next_state from `next_frame` (if provided), else reuse current
        - Compute reward
        - Update Q-table
        - Return action and motor speeds

        Returns:
        - (state, action, reward, (left_speed, right_speed))
        """
        state = self.Get_state(frame, hsv_lower=hsv_lower, hsv_upper=hsv_upper)
        action = self.choose_action(state)

        # If next_frame is provided, estimate next_state; otherwise assume next_state==state
        if next_frame is not None:
            next_state = self.Get_state(next_frame, hsv_lower=hsv_lower, hsv_upper=hsv_upper)
        else:
            next_state = state

        reward = self.Calculate_reward(next_state)
        self.update_q_table(state, action, reward, next_state)

        if auto_decay_epsilon:
            self.decay_epsilon()

        motor_speeds = self.perform_action(action)
        return state, action, reward, motor_speeds
