
from controller import Robot, Keyboard

class Mikale_line_folloer(Robot):
    def __init__(self,speed=5):
        super().__init__()
        self.speed = speed
        self.time_step = int(self.getBasicTimeStep())

        # initlaze the wheels
        self.left_wheel = self.getDevice('left wheel motor')
        self.right_wheel = self.getDevice('right wheel motor')
        self.keyboard = self.getKeyboard()
        self.keyboard.enable(self.time_step)

        # velocity limit
        self.left_wheel.setPosition(float('inf'))
        self.right_wheel.setPosition(float('inf'))


    def move_forward(self): 
        self.left_wheel.setVelocity(self.speed)
        self.right_wheel.setVelocity(self.speed)

    def turn_left(self):
        self.left_wheel.setVelocity(0)
        self.right_wheel.setVelocity(self.speed)    
    
    def turn_right(self):
        self.left_wheel.setVelocity(self.speed)
        self.right_wheel.setVelocity(0)





car = Mikale_line_folloer()
while car.step(car.time_step) != -1:
    key = car.keyboard.getKey()
    if key == Keyboard.UP:
        car.move_forward()
    elif key == Keyboard.LEFT:
        car.turn_left()
    elif key == Keyboard.RIGHT:
        car.turn_right()