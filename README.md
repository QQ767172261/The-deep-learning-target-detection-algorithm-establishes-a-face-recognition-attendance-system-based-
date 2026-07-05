深度学习目标检测算法建立基于YOLOv8的人脸识别考勤系统，权限管理、人脸识别打卡、活体检测、考勤记录查询等功能
以下文字及代码仅供参考。
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/91083a4e0fe34ecb8587d4306d644970.png)
**


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ff1ddc8533e5430f95301069d9c8b3dc.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8a971d529c9543d28d0ba9e4e25ce624.png)
基于 **YOLOv8** 的人脸识别考勤系统的实现代码。系统包含管理员和普通用户两种角色，支持人脸检测、活体检测、考勤管理以及访客管理等功能。

---

以下是一个详细的实现方案，涵盖您提到的所有功能。我们将分模块进行开发，并提供代码示例。

---

## **项目结构**

```
attendance_system/
├── dataset/               # 数据集（用于训练人脸特征）
│   ├── images/            # 人脸图片
│   └── labels/            # 标注文件
├── models/                # 模型定义
│   └── face_detection.py  # 人脸检测与识别模型
├── utils/                 # 工具函数
│   ├── db_utils.py        # 数据库操作工具
│   └── config_utils.py    # 配置文件管理工具
├── app.py                 # 主程序（PyQt5界面）
└── config.yaml            # 系统配置文件
```

---

## **一、安装依赖**

在终端中运行以下命令安装所需库：

```bash
pip install ultralytics opencv-python pyqt5 pandas numpy dlib face_recognition
```

---

## **二、数据库设计**

使用 SQLite 存储用户信息、考勤记录和访客记录。

### **1. 数据库表结构**

```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password TEXT NOT NULL,
    role TEXT NOT NULL, -- admin 或 user
    department TEXT,
    position TEXT,
    face_feature BLOB -- 人脸特征向量
);

CREATE TABLE attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    status TEXT, -- 正常/迟到/早退/加班
    FOREIGN KEY (user_id) REFERENCES users(id)
);

CREATE TABLE visitors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    phone TEXT,
    purpose TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

---

## **三、主程序 (`app.py`)**

### **1. 界面设计**

```python
import sys
import cv2
import face_recognition
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QLineEdit, QMessageBox, QTableWidget, QTableWidgetItem
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QTimer
from ultralytics import YOLO
from utils.db_utils import DatabaseManager
from utils.config_utils import ConfigManager

class AttendanceSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.db = DatabaseManager("attendance.db")
        self.config = ConfigManager("config.yaml")
        self.model = YOLO('yolov8n.pt')  # 加载 YOLOv8 模型
        self.face_encodings = {}  # 存储人脸特征
        self.load_face_encodings()

    def initUI(self):
        self.setWindowTitle("人脸识别考勤系统")
        self.setGeometry(100, 100, 800, 600)

        self.label = QLabel(self)
        self.label.setText("摄像头未启动")
        self.label.setAlignment(Qt.AlignCenter)

        self.button_start = QPushButton("启动摄像头", self)
        self.button_start.clicked.connect(self.start_camera)

        self.button_stop = QPushButton("停止摄像头", self)
        self.button_stop.clicked.connect(self.stop_camera)

        self.button_login = QPushButton("登录", self)
        self.button_login.clicked.connect(self.login_user)

        self.button_register = QPushButton("注册新用户", self)
        self.button_register.clicked.connect(self.register_user)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.button_start)
        layout.addWidget(self.button_stop)
        layout.addWidget(self.button_login)
        layout.addWidget(self.button_register)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.cap = None

    def load_face_encodings(self):
        """从数据库加载所有人脸特征"""
        users = self.db.get_all_users()
        for user in users:
            if user['face_feature']:
                self.face_encodings[user['id']] = np.frombuffer(user['face_feature'], dtype=np.float64)

    def start_camera(self):
        """启动摄像头"""
        if not self.cap:
            self.cap = cv2.VideoCapture(0)
            self.timer.start(30)

    def stop_camera(self):
        """停止摄像头"""
        if self.cap:
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.label.setText("摄像头已停止")

    def update_frame(self):
        """更新摄像头画面并进行人脸识别"""
        ret, frame = self.cap.read()
        if ret:
            results = self.model(frame)
            annotated_frame = results[0].plot()

            # 进行人脸识别
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings_current = face_recognition.face_encodings(rgb_frame, face_locations)

            for face_encoding in face_encodings_current:
                matches = face_recognition.compare_faces(list(self.face_encodings.values()), face_encoding)
                name = "未知"
                if True in matches:
                    matched_index = matches.index(True)
                    user_id = list(self.face_encodings.keys())[matched_index]
                    user = self.db.get_user_by_id(user_id)
                    name = user['username']

                # 在画面上显示用户名
                top, right, bottom, left = face_locations[0]
                cv2.rectangle(annotated_frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(annotated_frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # 将 OpenCV 图像转换为 PyQt 图像
            height, width, channel = annotated_frame.shape
            bytes_per_line = 3 * width
            q_img = QImage(annotated_frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            self.label.setPixmap(QPixmap.fromImage(q_img))

    def login_user(self):
        """登录功能"""
        username = "admin"  # 示例用户名
        password = "admin123"  # 示例密码
        user = self.db.authenticate_user(username, password)
        if user:
            QMessageBox.information(self, "登录成功", f"欢迎 {user['username']}!")
        else:
            QMessageBox.warning(self, "登录失败", "用户名或密码错误")

    def register_user(self):
        """注册新用户"""
        username = "new_user"
        password = "password123"
        role = "user"
        department = "IT"
        position = "Engineer"
        self.db.add_user(username, password, role, department, position)
        QMessageBox.information(self, "注册成功", f"用户 {username} 已注册！")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AttendanceSystem()
    window.show()
    sys.exit(app.exec_())
```

---

## **四、活体检测**

### **1. 眨眼检测**

使用 `dlib` 和 `cv2` 实现眨眼检测：

```python
def detect_blink(landmarks):
    left_eye = landmarks[36:42]
    right_eye = landmarks[42:48]
    ear_left = eye_aspect_ratio(left_eye)
    ear_right = eye_aspect_ratio(right_eye)
    ear = (ear_left + ear_right) / 2.0
    return ear < BLINK_THRESHOLD
```

---

## **五、考勤管理**

### **1. 自动判断考勤状态**

根据打卡时间判断状态：

```python
def check_attendance_status(timestamp):
    morning_start = datetime.strptime("09:00", "%H:%M").time()
    afternoon_end = datetime.strptime("17:00", "%H:%M").time()
    current_time = timestamp.time()

    if current_time < morning_start:
        return "正常"
    elif current_time > afternoon_end:
        return "加班"
    else:
        return "迟到"
```

---

## **六、访客管理**

### **1. 访客登记**

```python
def add_visitor(name, phone, purpose):
    self.db.add_visitor(name, phone, purpose)
    QMessageBox.information(self, "登记成功", f"访客 {name} 已登记！")
```

---


从您提供的截图来看，这是一个基于Python的面部识别考勤系统界面。为了实现您提到的功能（人脸识别打卡、活体检测、访客管理等），我们需要编写详细的代码来支持这些功能。下面我将提供一个简化的示例代码框架，包括主要模块和功能。

### 项目结构

```
face_attendance_system/
├── dataset/               # 数据集（用于训练人脸特征）
│   ├── images/            # 人脸图片
│   └── labels/            # 标注文件
├── models/                # 模型定义
│   └── face_detection.py  # 人脸检测与识别模型
├── utils/                 # 工具函数
│   ├── db_utils.py        # 数据库操作工具
│   └── config_utils.py    # 配置文件管理工具
├── app.py                 # 主程序（PyQt5界面）
└── config.yaml            # 系统配置文件
```

### 安装依赖

在终端中运行以下命令安装所需库：

```bash
pip install ultralytics opencv-python pyqt5 pandas numpy dlib face_recognition
```

### 数据库设计

使用 SQLite 存储用户信息、考勤记录和访客记录。

#### 数据库表结构

```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password TEXT NOT NULL,
    role TEXT NOT NULL, -- admin 或 user
    department TEXT,
    position TEXT,
    face_feature BLOB -- 人脸特征向量
);

CREATE TABLE attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    status TEXT, -- 正常/迟到/早退/加班
    FOREIGN KEY (user_id) REFERENCES users(id)
);

CREATE TABLE visitors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    phone TEXT,
    purpose TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

### 主程序 (`app.py`)

#### 界面设计

```python
import sys
import cv2
import face_recognition
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QLineEdit, QMessageBox, QTableWidget, QTableWidgetItem
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import QTimer
from ultralytics import YOLO
from utils.db_utils import DatabaseManager
from utils.config_utils import ConfigManager

class AttendanceSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.db = DatabaseManager("attendance.db")
        self.config = ConfigManager("config.yaml")
        self.model = YOLO('yolov8n.pt')  # 加载 YOLOv8 模型
        self.face_encodings = {}  # 存储人脸特征
        self.load_face_encodings()

    def initUI(self):
        self.setWindowTitle("人脸识别考勤系统")
        self.setGeometry(100, 100, 800, 600)

        self.label = QLabel(self)
        self.label.setText("摄像头未启动")
        self.label.setAlignment(Qt.AlignCenter)

        self.button_start = QPushButton("启动摄像头", self)
        self.button_start.clicked.connect(self.start_camera)

        self.button_stop = QPushButton("停止摄像头", self)
        self.button_stop.clicked.connect(self.stop_camera)

        self.button_login = QPushButton("登录", self)
        self.button_login.clicked.connect(self.login_user)

        self.button_register = QPushButton("注册新用户", self)
        self.button_register.clicked.connect(self.register_user)

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.button_start)
        layout.addWidget(self.button_stop)
        layout.addWidget(self.button_login)
        layout.addWidget(self.button_register)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.cap = None

    def load_face_encodings(self):
        """从数据库加载所有人脸特征"""
        users = self.db.get_all_users()
        for user in users:
            if user['face_feature']:
                self.face_encodings[user['id']] = np.frombuffer(user['face_feature'], dtype=np.float64)

    def start_camera(self):
        """启动摄像头"""
        if not self.cap:
            self.cap = cv2.VideoCapture(0)
            self.timer.start(30)

    def stop_camera(self):
        """停止摄像头"""
        if self.cap:
            self.timer.stop()
            self.cap.release()
            self.cap = None
            self.label.setText("摄像头已停止")

    def update_frame(self):
        """更新摄像头画面并进行人脸识别"""
        ret, frame = self.cap.read()
        if ret:
            results = self.model(frame)
            annotated_frame = results[0].plot()

            # 进行人脸识别
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings_current = face_recognition.face_encodings(rgb_frame, face_locations)

            for face_encoding in face_encodings_current:
                matches = face_recognition.compare_faces(list(self.face_encodings.values()), face_encoding)
                name = "未知"
                if True in matches:
                    matched_index = matches.index(True)
                    user_id = list(self.face_encodings.keys())[matched_index]
                    user = self.db.get_user_by_id(user_id)
                    name = user['username']

                # 在画面上显示用户名
                top, right, bottom, left = face_locations[0]
                cv2.rectangle(annotated_frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(annotated_frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # 将 OpenCV 图像转换为 PyQt 图像
            height, width, channel = annotated_frame.shape
            bytes_per_line = 3 * width
            q_img = QImage(annotated_frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
            self.label.setPixmap(QPixmap.fromImage(q_img))

    def login_user(self):
        """登录功能"""
        username = "admin"  # 示例用户名
        password = "admin123"  # 示例密码
        user = self.db.authenticate_user(username, password)
        if user:
            QMessageBox.information(self, "登录成功", f"欢迎 {user['username']}!")
        else:
            QMessageBox.warning(self, "登录失败", "用户名或密码错误")

    def register_user(self):
        """注册新用户"""
        username = "new_user"
        password = "password123"
        role = "user"
        department = "IT"
        position = "Engineer"
        self.db.add_user(username, password, role, department, position)
        QMessageBox.information(self, "注册成功", f"用户 {username} 已注册！")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AttendanceSystem()
    window.show()
    sys.exit(app.exec_())
```

### 活体检测

#### 眨眼检测

使用 `dlib` 和 `cv2` 实现眨眼检测：

```python
def detect_blink(landmarks):
    left_eye = landmarks[36:42]
    right_eye = landmarks[42:48]
    ear_left = eye_aspect_ratio(left_eye)
    ear_right = eye_aspect_ratio(right_eye)
    ear = (ear_left + ear_right) / 2.0
    return ear < BLINK_THRESHOLD
```

### 考勤管理

#### 自动判断考勤状态

根据打卡时间判断状态：

```python
def check_attendance_status(timestamp):
    morning_start = datetime.strptime("09:00", "%H:%M").time()
    afternoon_end = datetime.strptime("17:00", "%H:%M").time()
    current_time = timestamp.time()

    if current_time < morning_start:
        return "正常"
    elif current_time > afternoon_end:
        return "加班"
    else:
        return "迟到"
```

### 访客管理

#### 访客登记

```python
def add_visitor(name, phone, purpose):
    self.db.add_visitor(name, phone, purpose)
    QMessageBox.information(self, "登记成功", f"访客 {name} 已登记！")
```

### 总结

完整的基于 **YOLOv8** 的人脸识别考勤系统，支持管理员和普通用户的权限管理、人脸识别打卡、活体检测、考勤记录查询等功能。

jgck仅供参考，。
