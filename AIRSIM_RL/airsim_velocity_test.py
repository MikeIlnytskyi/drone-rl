import airsim
import time

# Підключення
client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(True)
client.armDisarm(True)

print("Taking off...")
client.takeoffAsync().join()

# Піднімаємося до 3 метрів
client.moveToZAsync(-3, 1).join()

print("Hovering at 3 meters...")

# Рух вперед 3 сек
print("Moving forward...")
client.moveByVelocityAsync(2, 0, 0, 3).join()

# Рух вправо 3 сек
print("Moving right...")
client.moveByVelocityAsync(0, 2, 0, 3).join()

# Рух назад 3 сек
print("Moving back...")
client.moveByVelocityAsync(-2, 0, 0, 3).join()

# Рух вліво 3 сек
print("Moving left...")
client.moveByVelocityAsync(0, -2, 0, 3).join()

# Зависання
print("Hovering...")
client.hoverAsync().join()

print("Landing...")
client.landAsync().join()

client.armDisarm(False)
client.enableApiControl(False)

print("Done.")
