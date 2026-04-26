import os
import time
import json
import zmq
import numpy as np
from PIL import Image
from collections import deque


class CVAlgorithmicNavigator:
    def __init__(self):
        self.context = zmq.Context()
        self.publisher = self.context.socket(zmq.PUB)
        self.publisher.bind("tcp://127.0.0.1:5556")
        print("🛸 [上帝之眼] CV机器视觉 + A*寻路引擎 (抗撕裂版) 已上线！")

    def send_global_cmd(self, direction):
        self.publisher.send_json({"global_direction": direction})

    def run_inference(self, img_path):
        img = Image.open(img_path).convert('RGB')
        img_np = np.array(img)
        grid = np.zeros((10, 10))

        start_cell = None
        end_cell = None
        max_blue = 0
        max_red = 0

        # 1. 提取迷宫墙壁
        for i in range(10):
            for j in range(10):
                y_start, y_end = j * 80, (j + 1) * 80
                x_start, x_end = i * 80, (i + 1) * 80
                patch = img_np[y_start:y_end, x_start:x_end]
                r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]

                if np.sum((r < 50) & (g < 50) & (b < 50)) > 1000:
                    grid[i][j] = 1  # 墙
                else:
                    grid[i][j] = 0  # 路

        # 2. 精准定位目标和机器人，严格防止重叠误判
        for i in range(10):
            for j in range(10):
                y_start, y_end = j * 80, (j + 1) * 80
                x_start, x_end = i * 80, (i + 1) * 80
                patch = img_np[y_start:y_end, x_start:x_end]
                r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]

                # 找最亮的青色机器人 (必须在空地上)
                blue_pixels = np.sum((r < 50) & (g > 200) & (b > 200))
                if blue_pixels > max_blue and grid[i][j] == 0:
                    max_blue = blue_pixels
                    start_cell = (i, j)

                # 找最亮的红色目标点
                red_pixels = np.sum((r > 200) & (g < 50) & (b < 50))
                if red_pixels > max_red and grid[i][j] == 0:
                    max_red = red_pixels
                    end_cell = (i, j)

        if not start_cell or not end_cell:
            print("⚠️ 图像异常或遮挡，无法定位目标，保持当前指令")
            return "forward"

        # 3. A* BFS 最优寻路
        queue = deque([(start_cell[0], start_cell[1], [])])
        visited = set([start_cell])
        moves = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

        while queue:
            curr_i, curr_j, path = queue.popleft()
            if curr_i == end_cell[0] and curr_j == end_cell[1]:
                if len(path) > 0:
                    return path[0]
                return "forward"

            for dir_name, (di, dj) in moves.items():
                ni, nj = curr_i + di, curr_j + dj
                if 0 <= ni < 10 and 0 <= nj < 10:
                    if grid[ni][nj] == 0 and (ni, nj) not in visited:
                        visited.add((ni, nj))
                        queue.append((ni, nj, path + [dir_name]))

        return "forward"


def main():
    navigator = CVAlgorithmicNavigator()
    if os.path.exists("uav_frame.jpg"): os.remove("uav_frame.jpg")

    while True:
        if os.path.exists("uav_frame.jpg"):
            time.sleep(0.05)  # 极短的容错等待
            try:
                start_time = time.time()
                direction = navigator.run_inference("uav_frame.jpg")
                os.remove("uav_frame.jpg")

                print(f"🧭 [CV 推理耗时 {time.time() - start_time:.3f}s]: 绝对导航指令 -> [{direction.upper()}]！")

                for _ in range(3):
                    navigator.send_global_cmd(direction)
                    time.sleep(0.05)
            except Exception as e:
                print(f"❌ 大脑异常 (可能是图片损坏): {e}")
                if os.path.exists("uav_frame.jpg"):
                    os.remove("uav_frame.jpg")
        time.sleep(0.1)


if __name__ == "__main__":
    main()