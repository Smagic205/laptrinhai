from enum import Enum
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class State(Enum):
    """
    Khai báo các trạng thái hữu hạn của NPC
    Màu sắc tương ứng: PATROL (Blue), CHASE (Orange), ATTACK (Red), FLEE (Green)
    """
    PATROL = 1      # Tuần tra
    CHASE = 2       # Rượt đuổi/Truy đuổi
    ATTACK = 3      # Tấn công
    FLEE = 4        # Bỏ chạy


class NPC:
    def __init__(self, start_pos=(10, 10), player_pos=(40, 40)):
        # Vị trí và thuộc tính
        self.pos = np.array(start_pos, dtype=float)
        self.player_pos = np.array(player_pos, dtype=float)
        self.current_state = State.PATROL

        # Tham số FSM và Game logic
        self.max_health = 100.0
        self.health = self.max_health
        self.attack_range = 10.0  # Tầm tấn công lớn (10m)
        self.visible_range = 15.0  # Tầm nhìn
        self.critical_health = 40.0  # Ngưỡng máu nguy hiểm (40 HP)
        self.safe_distance = 35.0  # Khoảng cách an toàn để ngừng chạy

        # Tốc độ
        self.speed = 1.0
        self.chase_speed_multiplier = 1.5
        self.flee_speed_multiplier = 1.8  # Tăng tốc độ chạy trốn

        # Patrol logic (4 điểm mốc)
        self.waypoints = [np.array([5, 5]), np.array([5, 45]), np.array([45, 45]), np.array([45, 5])]
        self.current_waypoint_index = 0
        self.waypoint_threshold = 2.0

        print(f"[NPC] Khởi tạo. Trạng thái ban đầu: {self.current_state.name} | Máu: {self.health}")

    def distance_to_player(self):
        """ Tính khoảng cách Euclidean giữa NPC và Người chơi """
        return np.linalg.norm(self.player_pos - self.pos)

    def set_state(self, new_state):
        """ Logic chuyển trạng thái (Transition) """
        if self.current_state != new_state:
            print(f"--- Chuyển đổi: {self.current_state.name} -> {new_state.name} (HP: {self.health:.0f}) ---")
            self.current_state = new_state

    # Các hàm Hành động (Action)
    def patrol(self):
        target = self.waypoints[self.current_waypoint_index]
        direction = target - self.pos
        if np.linalg.norm(direction) > 0:
            self.pos += (direction / np.linalg.norm(direction)) * self.speed
        if np.linalg.norm(target - self.pos) < self.waypoint_threshold:
            self.current_waypoint_index = (self.current_waypoint_index + 1) % len(self.waypoints)

    def chase(self):
        direction = self.player_pos - self.pos
        if np.linalg.norm(direction) > 0:
            self.pos += (direction / np.linalg.norm(direction)) * (self.speed * self.chase_speed_multiplier)

    def attack(self):
        # NPC mất máu do phản công của người chơi
        self.health -= 2.0

    def flee(self):
        # NPC Hồi máu khi bỏ chạy
        self.health = min(self.max_health, self.health + 1.5)
        # Di chuyển ra xa player (chạy trốn)
        direction = self.pos - self.player_pos
        if np.linalg.norm(direction) > 0:
            self.pos += (direction / np.linalg.norm(direction)) * (self.speed * self.flee_speed_multiplier)

    # 4.4. Hàm cập nhật FSM (Chạy mỗi bước mô phỏng)
    def update(self):
        dist = self.distance_to_player()

        # --- Nguyên lý 2: Kiểm tra chuyển đổi trạng thái ---

        # 1. Ưu tiên: Flee (Khi máu dưới mức nguy hiểm)
        if self.health < self.critical_health and self.current_state != State.FLEE:
            self.set_state(State.FLEE)

        # 2. Transition from Flee (Máu đầy và phát hiện mục tiêu -> Quay lại tấn công)
        elif self.current_state == State.FLEE:
            if self.health >= self.max_health and dist <= self.visible_range:
                self.set_state(State.CHASE)
            elif self.health >= self.max_health and dist > self.visible_range:
                self.set_state(State.PATROL)

        # 3. Transition from Attack (Mục tiêu rời tầm đánh -> Truy đuổi)
        elif self.current_state == State.ATTACK:
            if dist > self.attack_range:
                self.set_state(State.CHASE)

        # 4. Transition from Chase (Vào tầm đánh -> Tấn công / Mất dấu -> Tuần tra)
        elif self.current_state == State.CHASE:
            if dist <= self.attack_range:
                self.set_state(State.ATTACK)
            elif dist > self.visible_range * 1.5:
                self.set_state(State.PATROL)

        # 5. Transition from Patrol (Phát hiện mục tiêu -> Truy đuổi)
        elif self.current_state == State.PATROL:
            if dist < self.visible_range:
                self.set_state(State.CHASE)

        # --- Nguyên lý 1: Thực thi hành động tương ứng với trạng thái hiện tại ---
        if self.current_state == State.PATROL:
            self.patrol()
        elif self.current_state == State.CHASE:
            self.chase()
        elif self.current_state == State.ATTACK:
            self.attack()
        elif self.current_state == State.FLEE:
            self.flee()

        self.pos = np.clip(self.pos, 0, 50)


# --- PHẦN VISUALIZATION VÀ ANIMATION (4.5) ---

# Khởi tạo NPC
npc_enemy = NPC(start_pos=(10, 10), player_pos=(40, 40))

# Thiết lập Visualization
fig, ax = plt.subplots(figsize=(7, 7))
ax.set_xlim(0, 50)
ax.set_ylim(0, 50)
ax.set_title("Mô Phỏng AI NPC bằng Finite State Machine (FSM) - V2")
ax.set_xlabel("Vị trí X")
ax.set_ylabel("Vị trí Y")

# Scatter cho NPC và Player
npc_scatter = ax.scatter([], [], s=200, label='NPC (Trạng thái)', edgecolors='black', linewidth=1.5)
player_scatter = ax.scatter(npc_enemy.player_pos[0], npc_enemy.player_pos[1], s=100, color='black', label='Người chơi',
                            marker='*')

# Thêm chú thích cho các vùng (Range)
attack_circle = plt.Circle(npc_enemy.pos, npc_enemy.attack_range, color='red', alpha=0.1, linestyle='--',
                           label='Tầm đánh')
visible_circle = plt.Circle(npc_enemy.pos, npc_enemy.visible_range, color='orange', alpha=0.1, linestyle='--',
                            label='Tầm nhìn')
ax.add_patch(attack_circle)
ax.add_patch(visible_circle)

# Ánh xạ trạng thái sang màu sắc
state_colors = {
    State.PATROL: 'blue',
    State.CHASE: 'orange',
    State.ATTACK: 'red',
    State.FLEE: 'green'
}

# Text hiển thị trạng thái và máu
state_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, verticalalignment='top', fontsize=10,
                     bbox=dict(facecolor='white', alpha=0.8))


def update_visualization(frame):
    # Cập nhật logic FSM
    npc_enemy.update()

    # Cập nhật vị trí và màu sắc NPC
    color = state_colors[npc_enemy.current_state]
    npc_scatter.set_offsets(npc_enemy.pos)
    npc_scatter.set_color(color)

    # Cập nhật Vùng (Range)
    attack_circle.center = npc_enemy.pos
    visible_circle.center = npc_enemy.pos

    # Cập nhật Text
    info_text = (f"BƯỚC: {frame + 1}\n"
                 f"TRẠNG THÁI: {npc_enemy.current_state.name}\n"
                 f"MÁU NPC: {npc_enemy.health:.0f} / {npc_enemy.max_health:.0f}\n"
                 f"KHOẢNG CÁCH: {npc_enemy.distance_to_player():.1f}m")
    state_text.set_text(info_text)

    # Cập nhật chú giải màu sắc
    ax.legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label=f'Patrol (Tuần tra)', markerfacecolor='blue', markersize=8),
        plt.Line2D([0], [0], marker='o', color='w', label=f'Chase (Truy đuổi)', markerfacecolor='orange', markersize=8),
        plt.Line2D([0], [0], marker='o', color='w', label=f'Attack (Tấn công)', markerfacecolor='red', markersize=8),
        plt.Line2D([0], [0], marker='o', color='w', label=f'Flee (Bỏ chạy)', markerfacecolor='green', markersize=8),
        player_scatter,
        plt.Line2D([0], [0], linestyle='--', color='red', alpha=0.5, label='Tầm đánh (10m)'),
        plt.Line2D([0], [0], linestyle='--', color='orange', alpha=0.5, label='Tầm nhìn (15m)')
    ], loc='lower left', fontsize=8)

    return npc_scatter, player_scatter, attack_circle, visible_circle, state_text,


# Tạo Animation
# Số frame: 100 đủ để thấy chu trình Attack -> Flee -> Chase
ani = FuncAnimation(fig, update_visualization, frames=100, interval=100, blit=False)

# HIỂN THỊ CỬA SỔ ĐỒ HỌA TRÊN MÀN HÌNH
plt.show()