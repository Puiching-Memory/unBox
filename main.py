from ursina import *
from ursina.shaders import lit_with_shadows_shader

app = Ursina(
    development_mode=True, # 开发者模式
)

Entity.default_shader = lit_with_shadows_shader # 使用带阴影的着色器

player = Entity(
    model='cube',
    color=color.white,
    scale=(1, 1, 1),
    position=(0, 0.5, 0),
)

ground = Entity(model='plane', collider='box', scale=64, texture='grass', texture_scale=(4,4))

ui = Text("Use WASD to move", world_scale=20)
camera.rotation = (45, 0, 0)
camera.fov = 90
camera.position = (0, 10, -20)

def update():
    camera.x += held_keys['d'] * .1
    camera.x -= held_keys['a'] * .1
    camera.z += held_keys['w'] * .1
    camera.z -= held_keys['s'] * .1


app.run()